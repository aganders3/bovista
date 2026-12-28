//! Volume renderer — native interactive Rust example.
//!
//! Streams an OME-Zarr multiscale pyramid and renders it with one of bovista's
//! volume render modes (direct / MIP / minIP / average / isosurface) via the
//! virtual-texture volume visuals. Tiles are pulled from S3/HTTP (or a local
//! filesystem path) on a background worker pool.
//!
//! Usage:
//!   cargo run --release --example volume_renderer
//!   cargo run --release --example volume_renderer -- --zarr <path-or-url> --mode mip
//!
//! Controls:
//! ```text
//!   Left-drag    orbit camera          Scroll       zoom
//!   Right/Middle-drag  window / level (horizontal = level, vertical = width)
//!   M            cycle render mode
//!   [ / ]        LOD bias coarser / finer
//!   - / =        density (Direct mode)
//!   , / .        step size (finer / coarser)
//!   F / G        contrast floor down / up
//!   C / V        contrast ceiling down / up
//!   A            reset contrast (to the default floor)
//!   9 / 0        attenuation (MIP) / iso threshold (Iso)
//!   D            toggle debug tint
//! ```
//!
//! Flags: --zarr, --mode, --cache-tiles, --atlas-count, --max-inflight,
//!        --lod-bias, --contrast-min, --contrast-max, --density-mult,
//!        --attenuation, --iso-threshold, --step.
//!
//! Note: the `zarrs_http` HTTP store pulls in openssl; see the example README
//! for the build dependency.

use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};

use bovista::{SurfaceColor, Volume, VolumeDebug, VolumeRendering};
use winit::keyboard::Key;

#[path = "../../common/app.rs"]
mod app;
#[path = "../../common/camera_setup.rs"]
mod camera_setup;
#[path = "../../common/cli.rs"]
mod cli;
#[path = "../../common/loader.rs"]
mod loader;
#[path = "../../common/ome_zarr.rs"]
mod ome_zarr;

use app::{BuildCtx, ExampleApp, FrameCtx, SecondaryButton};

const DEFAULT_ZARR: &str =
    "https://ome-zarr-scivis.s3.us-east-1.amazonaws.com/v0.5/96x2/beechnut.ome.zarr";

/// Default contrast floor for the volume renderer. DVR over the full [0, 1]
/// range washes out in low-intensity haze; clipping the bottom of the window
/// gives a far more legible default. Override with `--contrast-min`, or widen
/// interactively (right/middle-drag = window/level, `F`/`G` = floor).
const DEFAULT_CONTRAST_FLOOR: f32 = 0.15;

// ── Mode dispatch ───────────────────────────────────────────────────────────

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum VolumeMode {
    Direct,
    Mip,
    Minip,
    Average,
    Iso,
}

impl VolumeMode {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "direct" => Some(Self::Direct),
            "mip" => Some(Self::Mip),
            "minip" => Some(Self::Minip),
            "average" => Some(Self::Average),
            "iso" | "isosurface" => Some(Self::Iso),
            _ => None,
        }
    }
    fn next(self) -> Self {
        match self {
            Self::Direct => Self::Mip,
            Self::Mip => Self::Minip,
            Self::Minip => Self::Average,
            Self::Average => Self::Iso,
            Self::Iso => Self::Direct,
        }
    }
}

// ── App ──────────────────────────────────────────────────────────────────────

struct VolumeRenderer {
    setup: ome_zarr::SceneSetup,
    args: ResolvedArgs,

    volume: Option<Arc<Mutex<Volume>>>,
    base_density: f32,

    mode: VolumeMode,
    lod_bias: f32,
    contrast_min: f32,
    contrast_max: f32,
    density_mult: f32,
    step: f32,
    attenuation: f32,
    iso_threshold: f32,
    debug: bool,
}

struct ResolvedArgs {
    cache: usize,
    atlas_count: usize,
}

impl VolumeRenderer {
    /// The current mode with its settings.
    fn rendering(&self) -> VolumeRendering {
        match self.mode {
            VolumeMode::Direct => VolumeRendering::Translucent {
                density_scale: self.base_density * self.density_mult,
                early_exit_alpha: VolumeRendering::DEFAULT_EARLY_EXIT_ALPHA,
                debug: self.debug.then_some(VolumeDebug::LodTint),
            },
            VolumeMode::Mip => VolumeRendering::Mip { attenuation: self.attenuation, colormap_alpha: false },
            VolumeMode::Minip => VolumeRendering::Minip { colormap_alpha: false },
            VolumeMode::Average => VolumeRendering::Average { colormap_alpha: false },
            VolumeMode::Iso => VolumeRendering::Iso { threshold: self.iso_threshold, color: SurfaceColor::WHITE },
        }
    }

    /// Apply all current settings to the live volume.
    fn apply_all(&mut self) {
        let Some(vol) = &self.volume else { return };
        let mut v = vol.lock().unwrap();
        v.set_rendering(self.rendering());
        v.set_contrast_limits(self.contrast_min, self.contrast_max);
        v.set_lod_bias(self.lod_bias);
        v.set_relative_step_size(self.step);
    }
}

impl ExampleApp for VolumeRenderer {
    fn build(&mut self, ctx: &mut BuildCtx) {
        // Density scales with voxel-to-world ratio so the same opacity works at
        // any voxel size. Matches the Python example's auto-density heuristic.
        let lod0 = &self.setup.lods[0];
        let voxel_min = lod0
            .voxel_size
            .0
            .min(lod0.voxel_size.1)
            .min(lod0.voxel_size.2)
            .max(1e-9);
        self.base_density = 0.5 / voxel_min;

        let r = ctx.renderer;
        let volume = Volume::new(
            r.device(),
            r.queue(),
            r.surface_format(),
            r.camera_bind_group_layout(),
            self.setup.lods.clone(),
            self.args.cache,
            self.args.atlas_count,
        );
        *self.setup.pending_slot.lock().unwrap() = volume.pending_chunks();
        *self.setup.wanted_slot.lock().unwrap() = Some(volume.wanted_handle());
        let volume = Arc::new(Mutex::new(volume));
        ctx.scene.add(volume.clone());
        self.volume = Some(volume);
        self.apply_all();

        *ctx.camera = camera_setup::camera_for_extents(
            ctx.width as f32 / ctx.height as f32,
            self.setup.world_extents,
            2.0,
        );
        println!(
            "[volume] mode={:?} base_density={:.2} contrast=[{:.3},{:.3}] lod_bias={:+.1}",
            self.mode, self.base_density, self.contrast_min, self.contrast_max, self.lod_bias,
        );
    }

    fn on_key(&mut self, key: &Key, _ctx: &mut FrameCtx) {
        let Some(ch) = app::char_key(key) else { return };
        match ch {
            'm' | 'M' => {
                self.mode = self.mode.next();
                self.apply_all();
                println!("[volume] mode → {:?}", self.mode);
            }
            '[' => {
                self.lod_bias -= 0.5;
                self.apply_all();
                println!("[volume] lod_bias = {:+.1}", self.lod_bias);
            }
            ']' => {
                self.lod_bias += 0.5;
                self.apply_all();
                println!("[volume] lod_bias = {:+.1}", self.lod_bias);
            }
            '-' | '_' => {
                self.density_mult = (self.density_mult / 1.25).max(0.01);
                self.apply_all();
                println!("[volume] density × {:.2}", self.density_mult);
            }
            '=' | '+' => {
                self.density_mult *= 1.25;
                self.apply_all();
                println!("[volume] density × {:.2}", self.density_mult);
            }
            ',' => {
                self.step = (self.step * 0.8).max(0.05);
                self.apply_all();
                println!("[volume] step = {:.3}", self.step);
            }
            '.' => {
                self.step = (self.step * 1.25).min(8.0);
                self.apply_all();
                println!("[volume] step = {:.3}", self.step);
            }
            'f' | 'F' => {
                self.contrast_min = (self.contrast_min - 0.01).max(0.0);
                self.apply_all();
                println!("[volume] contrast = [{:.3}, {:.3}]", self.contrast_min, self.contrast_max);
            }
            'g' | 'G' => {
                self.contrast_min = (self.contrast_min + 0.01).min(self.contrast_max - 0.001);
                self.apply_all();
                println!("[volume] contrast = [{:.3}, {:.3}]", self.contrast_min, self.contrast_max);
            }
            'c' | 'C' => {
                self.contrast_max = (self.contrast_max - 0.01).max(self.contrast_min + 0.001);
                self.apply_all();
                println!("[volume] contrast = [{:.3}, {:.3}]", self.contrast_min, self.contrast_max);
            }
            'v' | 'V' => {
                self.contrast_max = (self.contrast_max + 0.01).min(1.0);
                self.apply_all();
                println!("[volume] contrast = [{:.3}, {:.3}]", self.contrast_min, self.contrast_max);
            }
            'a' | 'A' => {
                self.contrast_min = DEFAULT_CONTRAST_FLOOR;
                self.contrast_max = 1.0;
                self.apply_all();
                println!(
                    "[volume] contrast reset → [{:.2}, 1.0]",
                    DEFAULT_CONTRAST_FLOOR
                );
            }
            '9' => {
                if self.mode == VolumeMode::Mip {
                    self.attenuation = (self.attenuation + 0.05).min(10.0);
                    self.apply_all();
                    println!("[volume] attenuation = {:.2}", self.attenuation);
                } else if self.mode == VolumeMode::Iso {
                    self.iso_threshold = (self.iso_threshold - 0.02).max(0.0);
                    self.apply_all();
                    println!("[volume] iso = {:.2}", self.iso_threshold);
                }
            }
            '0' => {
                if self.mode == VolumeMode::Mip {
                    self.attenuation = (self.attenuation - 0.05).max(0.0);
                    self.apply_all();
                    println!("[volume] attenuation = {:.2}", self.attenuation);
                } else if self.mode == VolumeMode::Iso {
                    self.iso_threshold = (self.iso_threshold + 0.02).min(1.0);
                    self.apply_all();
                    println!("[volume] iso = {:.2}", self.iso_threshold);
                }
            }
            'd' | 'D' => {
                self.debug = !self.debug;
                self.apply_all();
                println!("[volume] debug = {} (Direct mode only)", self.debug);
            }
            _ => {}
        }
    }

    fn on_secondary_drag(
        &mut self,
        dx: f32,
        dy: f32,
        _shift: bool,
        _btn: SecondaryButton,
        _ctx: &mut FrameCtx,
    ) {
        // Window / level on either right- or middle-drag (the volume has no
        // slice plane to rotate): horizontal = level (slide the window),
        // vertical = width (widen / narrow). Mirrors the slice renderer.
        let center = (self.contrast_min + self.contrast_max) / 2.0 + dx * 0.002;
        let width = ((self.contrast_max - self.contrast_min) + dy * 0.002).max(0.002);
        self.contrast_min = (center - width / 2.0).clamp(0.0, 1.0);
        self.contrast_max = (center + width / 2.0).clamp(0.0, 1.0);
        if self.contrast_max - self.contrast_min < 0.001 {
            self.contrast_max = (self.contrast_min + 0.001).min(1.0);
        }
        self.apply_all();
    }

    fn print_stats(&mut self) {
        let Some(vol) = &self.volume else { return };
        let v = vol.lock().unwrap();
        let (loaded, visible) = v.get_stats();
        let s = v.stats();
        println!(
            "[volume] mode={:?} tiles {}/{} | installed {} dropped {} atlas-writes {} | pending {}",
            self.mode, loaded, visible, s.tiles_installed, s.tiles_dropped, s.atlas_writes, s.pending_len,
        );
    }

    fn controls_help(&self) -> String {
        "\
[volume renderer] controls:
  Left-drag  orbit          Scroll  zoom        M   cycle mode
  R/M-drag   window / level                     A   reset contrast
  [ / ]      LOD bias       - / =   density     , / .  step size
  F/G floor  C/V ceiling
  9 / 0      attenuation (MIP) / iso (Iso)      D   debug"
            .to_string()
    }
}

fn main() {
    env_logger::init();
    let args = cli::CliArgs::parse();
    loader::cap_rayon_pool();

    let zarr = args.zarr_or(DEFAULT_ZARR);
    let mode = args
        .mode
        .as_deref()
        .and_then(VolumeMode::parse)
        .unwrap_or(VolumeMode::Direct);
    println!("[volume] OME-Zarr source: {} (mode {:?})", zarr, mode);
    let max_inflight = args.resolved_max_inflight();

    let current_t = Arc::new(AtomicU32::new(0));
    let setup = match ome_zarr::open(&zarr, current_t, ome_zarr::noop_hook(), max_inflight) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[volume] failed to open OME-Zarr at {}: {}", zarr, e);
            std::process::exit(1);
        }
    };

    let cache = args.cache_tiles.unwrap_or(setup.cache_capacity) as usize;
    let (contrast_min, contrast_max) = args.contrast_or(DEFAULT_CONTRAST_FLOOR, 1.0);
    let resolved = ResolvedArgs {
        cache,
        atlas_count: args.atlas_count,
    };
    let renderer = VolumeRenderer {
        setup,
        args: resolved,
        volume: None,
        base_density: 1.0,
        mode,
        lod_bias: args.lod_bias,
        contrast_min,
        contrast_max,
        density_mult: args.density_mult,
        step: args.step.unwrap_or(1.0),
        attenuation: args.attenuation,
        iso_threshold: args.iso_threshold,
        debug: false,
    };
    app::run(renderer, "bovista — volume renderer");
}
