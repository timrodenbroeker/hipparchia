// Shared GIF optimization option helpers and coalesced Web Worker client for
// the Hipparchia Web Editor.
//
// Keeps all re-encoding off the main UI thread via `./gif_worker.js` (backed
// by `hipparchia-wasm`'s `GifOptimizeSession`), with a chunked-async fallback
// when `Worker` is unavailable.
import { GifOptimizeSession, } from "../../pkg/dist/index.js";
/** Matches `hipparchia_core::default_delay_cs(fps)`. */
export function defaultGifDelayCs(fps) {
    const f = Math.max(1, Math.round(fps));
    return Math.max(1, Math.floor((100 + Math.floor(f / 2)) / f));
}
export function defaultGifOptimizeOptions(fps) {
    return {
        delayCs: defaultGifDelayCs(fps),
        frameSkip: 1,
        colors: 128,
        dither: 0,
        scale: 1,
        lossy: 0,
        frameDiff: false,
        loopCount: 0,
    };
}
export function normalizeGifOptimizeOptions(opts) {
    const skipRaw = Math.max(1, Math.min(4, Math.round(opts.frameSkip)));
    const scaleRaw = Math.max(1, Math.min(4, Math.round(opts.scale)));
    const ditherRaw = opts.dither === 1 || opts.dither === 2 || opts.dither === 3
        ? opts.dither
        : 0;
    const loopRaw = Math.round(opts.loopCount);
    return {
        delayCs: Math.max(1, Math.min(65535, Math.round(opts.delayCs))),
        frameSkip: skipRaw,
        colors: Math.max(2, Math.min(128, Math.round(opts.colors))),
        dither: ditherRaw,
        scale: scaleRaw,
        lossy: Math.max(0, Math.min(200, Math.round(opts.lossy))),
        frameDiff: Boolean(opts.frameDiff),
        loopCount: loopRaw <= 0 ? 0 : Math.min(65535, loopRaw),
    };
}
export function isDefaultGifOptimizeOptions(opts, fps) {
    const n = normalizeGifOptimizeOptions(opts);
    const d = defaultGifOptimizeOptions(fps);
    return (n.delayCs === d.delayCs &&
        n.frameSkip === d.frameSkip &&
        n.colors === d.colors &&
        n.dither === d.dither &&
        n.scale === d.scale &&
        n.lossy === d.lossy &&
        n.frameDiff === d.frameDiff &&
        n.loopCount === d.loopCount);
}
export function scaleDelayCsForFrameSkip(delayCs, oldSkip, newSkip) {
    const o = Math.max(1, Math.min(4, Math.round(oldSkip)));
    const n = Math.max(1, Math.min(4, Math.round(newSkip)));
    const num = Math.max(1, Math.round(delayCs)) * n + Math.floor(o / 2);
    return Math.max(1, Math.min(65535, Math.floor(num / o)));
}
export function effectiveSpeedMultiplier(baseFps, delayCs, frameSkip) {
    const baseCs = defaultGifDelayCs(baseFps);
    const expectedCs = baseCs * Math.max(1, Math.min(4, Math.round(frameSkip)));
    const actualCs = Math.max(1, Math.round(delayCs));
    return Math.max(0.05, Math.min(20, expectedCs / actualCs));
}
export function delayCsForSpeed(baseFps, speed, frameSkip) {
    const baseCs = defaultGifDelayCs(baseFps);
    const s = Math.max(0.1, Math.min(10, speed));
    const skip = Math.max(1, Math.min(4, Math.round(frameSkip)));
    return Math.max(1, Math.min(200, Math.round((baseCs * skip) / s)));
}
export function parseTargetSizeKb(input) {
    const trimmed = input.trim();
    if (!trimmed)
        return null;
    const kb = Number(trimmed);
    if (!Number.isFinite(kb) || kb <= 0)
        return null;
    const bytes = Math.round(kb * 1024);
    if (bytes < 1 || bytes > 0xffffffff)
        return null;
    return bytes;
}
export function computeOutputDimensions(srcWidth, srcHeight, scale) {
    const s = Math.max(1, Math.min(4, Math.round(scale)));
    return { width: srcWidth * s, height: srcHeight * s };
}
export function computeOutputFrameCount(srcFrames, frameSkip) {
    if (srcFrames <= 0)
        return 0;
    const step = Math.max(1, Math.min(4, Math.round(frameSkip)));
    return Math.ceil(srcFrames / step);
}
function yieldToEventLoop() {
    return new Promise((resolve) => {
        setTimeout(resolve, 0);
    });
}
/**
 * Off-main-thread GIF optimization runner backed by `./gif_worker.js`
 * (falling back to chunked async `setTimeout(0)` when `Worker` is unavailable).
 */
export class GifOptimizeWorkerClient {
    worker = null;
    workerFailed = false;
    fallbackSession = null;
    nextId = 1;
    pending = new Map();
    srcWidth = 0;
    srcHeight = 0;
    srcFrames = 0;
    ensureWorker() {
        if (this.workerFailed)
            return null;
        if (this.worker)
            return this.worker;
        if (typeof Worker === "undefined") {
            this.workerFailed = true;
            return null;
        }
        try {
            const worker = new Worker(new URL("./gif_worker.js", import.meta.url), {
                type: "module",
            });
            worker.addEventListener("message", (ev) => {
                const msg = ev.data;
                const entry = this.pending.get(msg.id);
                if (!entry)
                    return;
                this.pending.delete(msg.id);
                if (msg.type === "error") {
                    entry.reject(new Error(msg.error ?? "GIF optimize worker error"));
                }
                else {
                    entry.resolve(msg);
                }
            });
            worker.addEventListener("error", (ev) => {
                this.workerFailed = true;
                this.worker?.terminate();
                this.worker = null;
                const err = new Error(ev.message || "GIF optimize worker crashed");
                for (const entry of this.pending.values()) {
                    entry.reject(err);
                }
                this.pending.clear();
            });
            this.worker = worker;
            return worker;
        }
        catch {
            this.workerFailed = true;
            return null;
        }
    }
    callWorker(message, transfer) {
        const worker = this.ensureWorker();
        if (!worker) {
            return Promise.reject(new Error("Worker unavailable"));
        }
        const id = this.nextId++;
        return new Promise((resolve, reject) => {
            this.pending.set(id, {
                resolve: (val) => resolve(val),
                reject,
            });
            if (transfer && transfer.length > 0) {
                worker.postMessage({ ...message, id }, transfer);
            }
            else {
                worker.postMessage({ ...message, id });
            }
        });
    }
    async loadSession(recorded) {
        this.srcWidth = recorded.width;
        this.srcHeight = recorded.height;
        this.srcFrames = recorded.frames.length;
        const worker = this.ensureWorker();
        if (worker) {
            // Clone buffers so transferring them into the worker leaves caller data intact.
            const copies = recorded.frames.map((f) => new Uint8Array(f));
            const transfers = copies.map((f) => f.buffer);
            try {
                await this.callWorker({
                    type: "load",
                    width: recorded.width,
                    height: recorded.height,
                    fps: recorded.fps,
                    frames: copies,
                }, transfers);
                return;
            }
            catch {
                this.workerFailed = true;
            }
        }
        // Chunked-async fallback when Worker is unavailable.
        this.fallbackSession?.free();
        this.fallbackSession = new GifOptimizeSession(recorded.width, recorded.height, recorded.fps);
        for (let i = 0; i < recorded.frames.length; i++) {
            this.fallbackSession.add_frame(recorded.frames[i]);
            if ((i + 1) % 16 === 0) {
                await yieldToEventLoop();
            }
        }
    }
    async encode(options) {
        const opts = normalizeGifOptimizeOptions(options);
        if (this.worker && !this.workerFailed) {
            const resp = await this.callWorker({ type: "encode", options: opts });
            return {
                bytes: resp.bytes ?? new Uint8Array(),
                width: resp.width ?? this.srcWidth * opts.scale,
                height: resp.height ?? this.srcHeight * opts.scale,
                frames: resp.frames ?? computeOutputFrameCount(this.srcFrames, opts.frameSkip),
                options: resp.options ?? opts,
            };
        }
        if (!this.fallbackSession) {
            throw new Error("GIF optimize session not loaded");
        }
        await yieldToEventLoop();
        const bytes = this.fallbackSession.encode(opts.delayCs, opts.frameSkip, opts.colors, opts.dither, opts.scale, opts.lossy, opts.frameDiff, opts.loopCount);
        const dims = computeOutputDimensions(this.srcWidth, this.srcHeight, opts.scale);
        return {
            bytes,
            width: dims.width,
            height: dims.height,
            frames: computeOutputFrameCount(this.srcFrames, opts.frameSkip),
            options: opts,
        };
    }
    async fitTargetSize(baseOptions, targetBytes) {
        const opts = normalizeGifOptimizeOptions(baseOptions);
        if (this.worker && !this.workerFailed) {
            const resp = await this.callWorker({
                type: "fit",
                options: opts,
                targetBytes,
            });
            return {
                bytes: resp.bytes ?? new Uint8Array(),
                fileSize: resp.fileSize ?? (resp.bytes?.byteLength ?? 0),
                targetBytes: resp.targetBytes ?? targetBytes,
                fits: Boolean(resp.fits),
                summary: resp.summary ?? "",
                width: resp.width ?? this.srcWidth,
                height: resp.height ?? this.srcHeight,
                frames: resp.frames ?? this.srcFrames,
                options: resp.options ?? opts,
            };
        }
        if (!this.fallbackSession) {
            throw new Error("GIF optimize session not loaded");
        }
        await yieldToEventLoop();
        const res = this.fallbackSession.fit_target_size(targetBytes, opts.delayCs, opts.frameSkip, opts.colors, opts.dither, opts.scale, opts.lossy, opts.frameDiff, opts.loopCount);
        try {
            const bytes = res.bytes();
            return {
                bytes,
                fileSize: res.file_size,
                targetBytes: res.target_bytes,
                fits: res.fits,
                summary: res.summary,
                width: res.output_width,
                height: res.output_height,
                frames: res.output_frames,
                options: normalizeGifOptimizeOptions({
                    delayCs: res.delay_cs,
                    frameSkip: res.frame_skip,
                    colors: res.colors,
                    dither: res.dither,
                    scale: res.scale,
                    lossy: res.lossy,
                    frameDiff: res.frame_diff,
                    loopCount: res.loop_count,
                }),
            };
        }
        finally {
            res.free();
        }
    }
    dispose() {
        if (this.worker) {
            try {
                this.worker.postMessage({ type: "dispose" });
            }
            catch {
                // Ignore shutdown errors.
            }
            this.worker.terminate();
            this.worker = null;
        }
        this.fallbackSession?.free();
        this.fallbackSession = null;
        this.pending.clear();
    }
}
