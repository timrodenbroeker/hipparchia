// Shared GIF optimization option helpers and coalesced Web Worker client for
// the Hipparchia Web Editor.
//
// Keeps all re-encoding off the main UI thread via `./gif_worker.js` (backed
// by `hipparchia-wasm`'s `GifOptimizeSession`), with a chunked-async fallback
// when `Worker` is unavailable.

import {
  GifOptimizeSession,
  type RecordedGifFramesData,
} from "../../pkg/dist/index.js";

export type GifDitherMode = 0 | 1 | 2 | 3; // 0 = Off, 1 = Floyd, 2 = Bayer, 3 = BlueNoise
export type GifFrameSkip = 1 | 2 | 3 | 4;
export type GifScaleFactor = 1 | 2 | 3 | 4;

export interface GifOptimizeOptions {
  /** Frame delay in centiseconds (10 ms units, >= 1). */
  delayCs: number;
  /** Keep every Nth frame (1, 2, 3, or 4). */
  frameSkip: GifFrameSkip;
  /** Number of gray levels (2..=128). Spot highlight color stays intact. */
  colors: number;
  /** Dithering algorithm (0 = Off, 1 = Floyd, 2 = Bayer, 3 = BlueNoise). */
  dither: GifDitherMode;
  /** Whole-number nearest-neighbor scale multiplier (1, 2, 3, or 4). */
  scale: GifScaleFactor;
  /** Lossy compression level (0 = off, 1..=200). */
  lossy: number;
  /** Lossless inter-frame bounding-box + transparency differencing. */
  frameDiff: boolean;
  /** Loop count: 0 = forever, N >= 1 = play N times. */
  loopCount: number;
}

export interface GifEncodeOutput {
  bytes: Uint8Array;
  width: number;
  height: number;
  frames: number;
  options: GifOptimizeOptions;
}

export interface GifFitOutput extends GifEncodeOutput {
  fileSize: number;
  targetBytes: number;
  fits: boolean;
  summary: string;
}

/** Matches `hipparchia_core::default_delay_cs(fps)`. */
export function defaultGifDelayCs(fps: number): number {
  const f = Math.max(1, Math.round(fps));
  return Math.max(1, Math.floor((100 + Math.floor(f / 2)) / f));
}

export function defaultGifOptimizeOptions(fps: number): GifOptimizeOptions {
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

export function normalizeGifOptimizeOptions(
  opts: GifOptimizeOptions,
): GifOptimizeOptions {
  const skipRaw = Math.max(1, Math.min(4, Math.round(opts.frameSkip)));
  const scaleRaw = Math.max(1, Math.min(4, Math.round(opts.scale)));
  const ditherRaw =
    opts.dither === 1 || opts.dither === 2 || opts.dither === 3
      ? opts.dither
      : 0;
  const loopRaw = Math.round(opts.loopCount);
  return {
    delayCs: Math.max(1, Math.min(65535, Math.round(opts.delayCs))),
    frameSkip: skipRaw as GifFrameSkip,
    colors: Math.max(2, Math.min(128, Math.round(opts.colors))),
    dither: ditherRaw,
    scale: scaleRaw as GifScaleFactor,
    lossy: Math.max(0, Math.min(200, Math.round(opts.lossy))),
    frameDiff: Boolean(opts.frameDiff),
    loopCount: loopRaw <= 0 ? 0 : Math.min(65535, loopRaw),
  };
}

export function isDefaultGifOptimizeOptions(
  opts: GifOptimizeOptions,
  fps: number,
): boolean {
  const n = normalizeGifOptimizeOptions(opts);
  const d = defaultGifOptimizeOptions(fps);
  return (
    n.delayCs === d.delayCs &&
    n.frameSkip === d.frameSkip &&
    n.colors === d.colors &&
    n.dither === d.dither &&
    n.scale === d.scale &&
    n.lossy === d.lossy &&
    n.frameDiff === d.frameDiff &&
    n.loopCount === d.loopCount
  );
}

export function scaleDelayCsForFrameSkip(
  delayCs: number,
  oldSkip: number,
  newSkip: number,
): number {
  const o = Math.max(1, Math.min(4, Math.round(oldSkip)));
  const n = Math.max(1, Math.min(4, Math.round(newSkip)));
  const num = Math.max(1, Math.round(delayCs)) * n + Math.floor(o / 2);
  return Math.max(1, Math.min(65535, Math.floor(num / o)));
}

export function effectiveSpeedMultiplier(
  baseFps: number,
  delayCs: number,
  frameSkip: number,
): number {
  const baseCs = defaultGifDelayCs(baseFps);
  const expectedCs = baseCs * Math.max(1, Math.min(4, Math.round(frameSkip)));
  const actualCs = Math.max(1, Math.round(delayCs));
  return Math.max(0.05, Math.min(20, expectedCs / actualCs));
}

export function delayCsForSpeed(
  baseFps: number,
  speed: number,
  frameSkip: number,
): number {
  const baseCs = defaultGifDelayCs(baseFps);
  const s = Math.max(0.1, Math.min(10, speed));
  const skip = Math.max(1, Math.min(4, Math.round(frameSkip)));
  return Math.max(1, Math.min(200, Math.round((baseCs * skip) / s)));
}

export function parseTargetSizeKb(input: string): number | null {
  const trimmed = input.trim();
  if (!trimmed) return null;
  const kb = Number(trimmed);
  if (!Number.isFinite(kb) || kb <= 0) return null;
  const bytes = Math.round(kb * 1024);
  if (bytes < 1 || bytes > 0xffffffff) return null;
  return bytes;
}

export function computeOutputDimensions(
  srcWidth: number,
  srcHeight: number,
  scale: number,
): { width: number; height: number } {
  const s = Math.max(1, Math.min(4, Math.round(scale)));
  return { width: srcWidth * s, height: srcHeight * s };
}

export function computeOutputFrameCount(
  srcFrames: number,
  frameSkip: number,
): number {
  if (srcFrames <= 0) return 0;
  const step = Math.max(1, Math.min(4, Math.round(frameSkip)));
  return Math.ceil(srcFrames / step);
}

interface WorkerResponse {
  type: "loaded" | "encoded" | "fitted" | "error";
  id: number;
  bytes?: Uint8Array;
  width?: number;
  height?: number;
  frames?: number;
  options?: GifOptimizeOptions;
  fileSize?: number;
  targetBytes?: number;
  fits?: boolean;
  summary?: string;
  error?: string;
}

type PendingResolver = {
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
};

function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

/**
 * Off-main-thread GIF optimization runner backed by `./gif_worker.js`
 * (falling back to chunked async `setTimeout(0)` when `Worker` is unavailable).
 */
export class GifOptimizeWorkerClient {
  private worker: Worker | null = null;
  private workerFailed = false;
  private fallbackSession: GifOptimizeSession | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingResolver>();
  private srcWidth = 0;
  private srcHeight = 0;
  private srcFrames = 0;

  private ensureWorker(): Worker | null {
    if (this.workerFailed) return null;
    if (this.worker) return this.worker;
    if (typeof Worker === "undefined") {
      this.workerFailed = true;
      return null;
    }
    try {
      const worker = new Worker(new URL("./gif_worker.js", import.meta.url), {
        type: "module",
      });
      worker.addEventListener("message", (ev: MessageEvent<WorkerResponse>) => {
        const msg = ev.data;
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        if (msg.type === "error") {
          entry.reject(new Error(msg.error ?? "GIF optimize worker error"));
        } else {
          entry.resolve(msg);
        }
      });
      worker.addEventListener("error", (ev: ErrorEvent) => {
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
    } catch {
      this.workerFailed = true;
      return null;
    }
  }

  private callWorker(
    message: Record<string, unknown>,
    transfer?: Transferable[],
  ): Promise<WorkerResponse> {
    const worker = this.ensureWorker();
    if (!worker) {
      return Promise.reject(new Error("Worker unavailable"));
    }
    const id = this.nextId++;
    return new Promise<WorkerResponse>((resolve, reject) => {
      this.pending.set(id, {
        resolve: (val) => resolve(val as WorkerResponse),
        reject,
      });
      if (transfer && transfer.length > 0) {
        worker.postMessage({ ...message, id }, transfer);
      } else {
        worker.postMessage({ ...message, id });
      }
    });
  }

  async loadSession(recorded: RecordedGifFramesData): Promise<void> {
    this.srcWidth = recorded.width;
    this.srcHeight = recorded.height;
    this.srcFrames = recorded.frames.length;

    const worker = this.ensureWorker();
    if (worker) {
      // Clone buffers so transferring them into the worker leaves caller data intact.
      const copies = recorded.frames.map((f) => new Uint8Array(f));
      const transfers = copies.map((f) => f.buffer);
      try {
        await this.callWorker(
          {
            type: "load",
            width: recorded.width,
            height: recorded.height,
            fps: recorded.fps,
            frames: copies,
          },
          transfers,
        );
        return;
      } catch {
        this.workerFailed = true;
      }
    }

    // Chunked-async fallback when Worker is unavailable.
    this.fallbackSession?.free();
    this.fallbackSession = new GifOptimizeSession(
      recorded.width,
      recorded.height,
      recorded.fps,
    );
    for (let i = 0; i < recorded.frames.length; i++) {
      this.fallbackSession.add_frame(recorded.frames[i]);
      if ((i + 1) % 16 === 0) {
        await yieldToEventLoop();
      }
    }
  }

  async encode(options: GifOptimizeOptions): Promise<GifEncodeOutput> {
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
    const bytes = this.fallbackSession.encode(
      opts.delayCs,
      opts.frameSkip,
      opts.colors,
      opts.dither,
      opts.scale,
      opts.lossy,
      opts.frameDiff,
      opts.loopCount,
    );
    const dims = computeOutputDimensions(this.srcWidth, this.srcHeight, opts.scale);
    return {
      bytes,
      width: dims.width,
      height: dims.height,
      frames: computeOutputFrameCount(this.srcFrames, opts.frameSkip),
      options: opts,
    };
  }

  async fitTargetSize(
    baseOptions: GifOptimizeOptions,
    targetBytes: number,
  ): Promise<GifFitOutput> {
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
    const res = this.fallbackSession.fit_target_size(
      targetBytes,
      opts.delayCs,
      opts.frameSkip,
      opts.colors,
      opts.dither,
      opts.scale,
      opts.lossy,
      opts.frameDiff,
      opts.loopCount,
    );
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
          frameSkip: res.frame_skip as GifFrameSkip,
          colors: res.colors,
          dither: res.dither as GifDitherMode,
          scale: res.scale as GifScaleFactor,
          lossy: res.lossy,
          frameDiff: res.frame_diff,
          loopCount: res.loop_count,
        }),
      };
    } finally {
      res.free();
    }
  }

  dispose(): void {
    if (this.worker) {
      try {
        this.worker.postMessage({ type: "dispose" });
      } catch {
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
