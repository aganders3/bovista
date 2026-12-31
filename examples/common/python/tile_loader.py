"""Loads the tiles that a visual wants."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

WORKERS = 8
POLL_SECONDS = 0.02
FIRST_RETRY_SECONDS, LAST_RETRY_SECONDS = 1, 30


class TileLoader:
    """Loads the tiles that `visual` wants, on other threads, until `stop()`.

    bovista never calls out for data. Each frame, a visual updates the list of tiles that
    it wants, with the most important first. This looks at the list, and pushes tiles back
    once they're here. A tile that isn't wanted any more is no longer in the list, so
    there's nothing to cancel.

    `read_tile(lod, t, z, y, x)` returns a uint8 or uint16 array, or for labels, also uint32.
    """

    def __init__(self, visual, read_tile):
        self._visual = visual
        self._read_tile = read_tile
        self._pool = ThreadPoolExecutor(WORKERS)
        self._stopped = threading.Event()
        self._pending = set()
        self._failed = {}  # tile → when to try again, and how long to wait after that
        threading.Thread(target=self._poll, daemon=True).start()

    def stop(self):
        self._stopped.set()

    def _poll(self):
        while not self._stopped.wait(POLL_SECONDS):
            for *key, _priority in self._visual.wanted_keys():
                key = tuple(key)
                if len(self._pending) >= WORKERS:
                    break
                retry_at, _ = self._failed.get(key, (0, 0))
                if key not in self._pending and time.monotonic() >= retry_at:
                    self._pending.add(key)
                    self._pool.submit(self._load, key)
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _load(self, key):
        try:
            data = np.ascontiguousarray(self._read_tile(*key))
            if self._stopped.is_set():
                return
            # The whole range of the type becomes 0 to 1 on the GPU. For labels, IDs stay as they are.
            if data.dtype == np.uint8:
                self._visual.set_chunk_data_u8(*key, data)
            elif data.dtype == np.uint32:
                self._visual.set_chunk_data_u32(*key, data)
            else:
                self._visual.set_chunk_data_u16(*key, data)
            self._failed.pop(key, None)
        except Exception as error:
            _, wait = self._failed.get(key, (0, FIRST_RETRY_SECONDS))
            self._failed[key] = (time.monotonic() + wait, min(wait * 2, LAST_RETRY_SECONDS))
            print(f"Tile {key} failed, trying again in {wait} s: {error}")
        finally:
            self._pending.discard(key)
