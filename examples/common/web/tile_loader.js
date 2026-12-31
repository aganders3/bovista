// More at once doesn't load faster, and browsers refuse requests when there are too many.
const MAX_PENDING = 32;
const POLL_MS = 25;
const RETRY_MS = { first: 1000, last: 30000 };

/**
 * Loads the tiles that visuals want, until `stop()`.
 *
 * bovista never calls out for data. Each frame, a visual updates the list of tiles that it
 * wants, with the most important first. This looks at the lists, and pushes tiles back once
 * they're here. A tile that isn't wanted any more is no longer in the list, so there's
 * nothing to cancel.
 *
 * `readTile(channel, key, signal)` returns a promise of `{ data, shape }`. There's one
 * visual per channel. No more than `maxPending` are read at once.
 */
export class TileLoader {
    #visuals;
    #readTile;
    #maxPending;
    #pending = new Set();
    #failed = new Map(); // tile → when to try again, and how long to wait after that
    #abort = new AbortController();
    #timer;

    constructor(visuals, readTile, maxPending = Infinity) {
        this.#visuals = visuals;
        this.#readTile = readTile;
        this.#maxPending = Math.min(maxPending, MAX_PENDING);
        this.#timer = setInterval(() => this.#poll(), POLL_MS);
    }

    get pendingCount() {
        return this.#pending.size;
    }

    /** Nothing reaches the visuals after this, so they can be freed. */
    stop() {
        clearInterval(this.#timer);
        this.#abort.abort();
    }

    #poll() {
        // Six numbers per tile: lod, t, z, y, x, priority
        const wanted = this.#visuals.map(visual => visual.wantedKeys());
        const longest = Math.max(...wanted.map(keys => keys.length));
        for (let i = 0; i < longest; i += 6) {
            for (const [channel, keys] of wanted.entries()) {
                if (this.#pending.size >= this.#maxPending) return;
                if (i >= keys.length) continue;
                const [lod, t, z, y, x] = keys.subarray(i, i + 5);
                const id = [channel, lod, t, z, y, x].join(':');
                if (this.#pending.has(id) || this.#failed.get(id)?.retryAt > performance.now()) continue;
                this.#load(id, channel, { lod, t, z, y, x });
            }
        }
    }

    async #load(id, channel, key) {
        const { signal } = this.#abort;
        this.#pending.add(id);
        try {
            const { data, shape } = await this.#readTile(channel, key, signal);
            if (signal.aborted) return;
            // The whole range of the type becomes 0 to 1 on the GPU.
            const visual = this.#visuals[channel];
            const { lod, t, z, y, x } = key;
            if (data instanceof Uint16Array) visual.setChunkDataU16(lod, t, z, y, x, data, ...shape);
            else if (data instanceof Uint32Array) visual.setChunkDataU32(lod, t, z, y, x, data, ...shape);
            else visual.setChunkDataU8(lod, t, z, y, x, data, ...shape);
            this.#failed.delete(id);
        } catch (error) {
            if (signal.aborted) return;
            const wait = this.#failed.get(id)?.nextWait ?? RETRY_MS.first;
            this.#failed.set(id, { retryAt: performance.now() + wait, nextWait: Math.min(wait * 2, RETRY_MS.last) });
            console.warn(`Tile ${id} failed, trying again in ${wait / 1000} s:`, error);
        } finally {
            this.#pending.delete(id);
        }
    }
}
