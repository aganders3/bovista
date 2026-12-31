//! Pull-based OME-Zarr tile loader worker pool, shared by the native examples.
//!
//! Workers poll the visual's `TileLoader` for the tiles it wants right now, claim
//! the most urgent unclaimed key (coarser LOD first so the volume blocks in
//! low-res before refining), decode it via `read_tile`, and push it — but only
//! if the key is STILL wanted at the end (otherwise the view moved on during
//! the fetch). There is no internal scheduler queue: bovista's `wanted` IS the
//! queue, and cancellation is implicit (keys that vanish are simply never
//! picked again).
//!
//! `#[path]`-included into each example binary; self-contained (no `super::`).

#![allow(dead_code)]

use std::collections::HashSet;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use bovista::visuals::gpu_structs::TileKey;
use bovista::visuals::LodLevelConfig;
use bovista::TileLoader;

use crate::ome_zarr::{read_tile, Level, TileHook};

/// Everything the worker threads need. Built by `ome_zarr::open()`.
pub struct LoaderHandles {
    pub levels: Arc<Vec<Level>>,
    pub lods: Vec<LodLevelConfig>,
    /// Set by the example after its visual is constructed.
    pub loader: Arc<OnceLock<TileLoader>>,
    /// Per-tile diagnostics callback.
    pub tile_hook: TileHook,
}

/// Backstop on `pending` size. bovista's publish_wanted already subtracts
/// pending size from its budget, so wanted shrinks as pending fills; this only
/// catches the residual race where a worker claimed against a stale snapshot.
const PENDING_BACKSTOP: usize = 512;

/// Spawn `n_workers` pull-loader threads. Each loops forever.
pub fn spawn_workers(handles: LoaderHandles, n_workers: usize) {
    // Shared "claimed" set so two workers never decode the same key.
    let claimed: Arc<Mutex<HashSet<TileKey>>> = Arc::new(Mutex::new(HashSet::new()));
    // Origin for the per-tile diagnostics timestamp.
    let origin = Instant::now();
    println!("[loader] pool: {} worker(s) (pull-based)", n_workers);

    let LoaderHandles {
        levels,
        lods,
        loader,
        tile_hook,
    } = handles;

    for _ in 0..n_workers {
        let loader = loader.clone();
        let claimed = claimed.clone();
        let levels = levels.clone();
        let lods = lods.clone();
        let tile_hook = tile_hook.clone();

        thread::spawn(move || loop {
            let loader = loader.wait();

            // Pick the most urgent key that nobody else has.
            let key = {
                let mut claimed = claimed.lock().unwrap();
                let key = loader.wanted().into_iter().map(|(key, _)| key).find(|key| !claimed.contains(key));
                claimed.extend(key);
                key
            };
            let Some(key) = key else {
                thread::sleep(Duration::from_millis(20));
                continue;
            };
            if key.lod_level >= levels.len() {
                claimed.lock().unwrap().remove(&key);
                continue;
            }

            let lod_cfg = &lods[key.lod_level];
            let decode_start = Instant::now();
            let result = read_tile(&levels[key.lod_level], lod_cfg, key, key.t);
            let decode_ns = decode_start.elapsed().as_nanos() as u64;

            // Re-check membership: if bovista dropped this key since we claimed
            // it, don't waste a pending-slot.
            let still_wanted = loader.is_wanted(&key);
            match result {
                Ok(data) if still_wanted => {
                    if loader.pending_count() < PENDING_BACKSTOP {
                        loader.push_tile(key, data);
                        let now_ns = origin.elapsed().as_nanos() as u64;
                        (tile_hook)(now_ns, decode_ns);
                    }
                }
                Ok(_) => { /* dropped by bovista; throw bytes away */ }
                Err(e) => {
                    eprintln!(
                        "[loader] tile load failed (lod={} t={} z={} y={} x={}): {}",
                        key.lod_level, key.t, key.z, key.y, key.x, e
                    );
                }
            }
            claimed.lock().unwrap().remove(&key);
        });
    }
}

/// Cap the global rayon pool (zarrs dispatches chunk reads through it) to a
/// fixed thread count so spawned in-flight workers don't thrash a huge shared
/// pool on many-core machines. Idempotent-ish: only the first call wins.
pub fn cap_rayon_pool() {
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(crate::cli::rayon_threads())
        .build_global();
}
