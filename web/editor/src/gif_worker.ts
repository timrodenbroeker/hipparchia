// Dedicated ES module Web Worker for non-blocking GIF optimization in the
// Hipparchia Web Editor. Loads `hipparchia-wasm` once and keeps raw recorded
// RGBA8 frames inside a `GifOptimizeSession` in Wasm linear memory.

import {
  GifOptimizeSession,
  initHipparchia,
} from "../../pkg/dist/index.js";
import {
  computeOutputDimensions,
  computeOutputFrameCount,
  normalizeGifOptimizeOptions,
  type GifDitherMode,
  type GifFrameSkip,
  type GifOptimizeOptions,
  type GifScaleFactor,
} from "./gif_optimize.js";

interface LoadMsg {
  type: "load";
  id: number;
  width: number;
  height: number;
  fps: number;
  frames: Uint8Array[];
}

interface EncodeMsg {
  type: "encode";
  id: number;
  options: GifOptimizeOptions;
}

interface FitMsg {
  type: "fit";
  id: number;
  options: GifOptimizeOptions;
  targetBytes: number;
}

interface DisposeMsg {
  type: "dispose";
}

type WorkerRequest = LoadMsg | EncodeMsg | FitMsg | DisposeMsg;

let wasmReady: Promise<void> | null = null;
let session: GifOptimizeSession | null = null;

function ensureWasm(): Promise<void> {
  if (!wasmReady) {
    wasmReady = initHipparchia().then(() => undefined);
  }
  return wasmReady;
}

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
};

if (typeof self !== "undefined" && typeof workerScope.postMessage === "function") {
  workerScope.onmessage = (ev: MessageEvent<WorkerRequest>) => {
    const msg = ev.data;
    if (msg.type === "dispose") {
      session?.free();
      session = null;
      return;
    }

    void (async () => {
      try {
        await ensureWasm();
        if (msg.type === "load") {
          session?.free();
          const next = new GifOptimizeSession(msg.width, msg.height, msg.fps);
          for (const frame of msg.frames) {
            next.add_frame(frame);
          }
          session = next;
          workerScope.postMessage({ type: "loaded", id: msg.id });
          return;
        }

        if (!session) {
          throw new Error("GIF optimize session not initialized");
        }

        if (msg.type === "encode") {
          const opts = normalizeGifOptimizeOptions(msg.options);
          const bytes = session.encode(
            opts.delayCs,
            opts.frameSkip,
            opts.colors,
            opts.dither,
            opts.scale,
            opts.lossy,
            opts.frameDiff,
            opts.loopCount,
          );
          const dims = computeOutputDimensions(
            session.width(),
            session.height(),
            opts.scale,
          );
          const frames = computeOutputFrameCount(
            session.frame_count(),
            opts.frameSkip,
          );
          const copy = new Uint8Array(bytes);
          workerScope.postMessage(
            {
              type: "encoded",
              id: msg.id,
              bytes: copy,
              width: dims.width,
              height: dims.height,
              frames,
              options: opts,
            },
            [copy.buffer],
          );
          return;
        }

        if (msg.type === "fit") {
          const opts = normalizeGifOptimizeOptions(msg.options);
          const res = session.fit_target_size(
            msg.targetBytes,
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
            const bytes = new Uint8Array(res.bytes());
            const chosen = normalizeGifOptimizeOptions({
              delayCs: res.delay_cs,
              frameSkip: res.frame_skip as GifFrameSkip,
              colors: res.colors,
              dither: res.dither as GifDitherMode,
              scale: res.scale as GifScaleFactor,
              lossy: res.lossy,
              frameDiff: res.frame_diff,
              loopCount: res.loop_count,
            });
            workerScope.postMessage(
              {
                type: "fitted",
                id: msg.id,
                bytes,
                fileSize: res.file_size,
                targetBytes: res.target_bytes,
                fits: res.fits,
                summary: res.summary,
                width: res.output_width,
                height: res.output_height,
                frames: res.output_frames,
                options: chosen,
              },
              [bytes.buffer],
            );
          } finally {
            res.free();
          }
        }
      } catch (err) {
        workerScope.postMessage({
          type: "error",
          id: msg.id,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    })();
  };
}
