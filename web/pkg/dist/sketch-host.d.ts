import { HipparchiaCore, type InitInput } from "../wasm/hipparchia_wasm.js";
/**
 * Initialize the underlying `hipparchia-wasm` core module once. Safe to call
 * multiple times; subsequent calls reuse the cached promise.
 */
export declare function initHipparchia(moduleOrPath?: InitInput): Promise<unknown>;
/** Error raised when loading, instantiating, or executing a sketch `.wasm`. */
export declare class SketchRuntimeError extends Error {
    constructor(message: string);
}
/** One rendered RGBA8 canvas frame produced by {@link WebSketchRunner.step}. */
export interface RenderedFrame {
    readonly width: number;
    readonly height: number;
    readonly frameCount: number;
    readonly rgba: Uint8Array;
}
/** GIF export parameters requested by the sketch via `save_gif`/`save_gif_to`. */
export interface RequestedGifConfig {
    readonly fps: number;
    readonly frames: number;
    readonly mode: number;
}
/** Preloaded image asset passed to {@link WebSketchRunner.load}. */
export interface PreloadedImage {
    readonly path: string;
    readonly bytes: Uint8Array;
}
/** Options for {@link WebSketchRunner.load}. */
export interface SketchRunnerOptions {
    /** Try browser WebGPU (`navigator.gpu`) first, falling back to CPU if unavailable (default `true`). */
    preferWebGpu?: boolean;
    /** Optional images registered into the core before `hp_setup()` runs. */
    images?: ReadonlyArray<PreloadedImage>;
    /** Optional deterministic 64-bit seed returned by `hp_random_seed`. */
    randomSeed?: bigint;
    /** Optional initial mouse state applied before `hp_setup()` runs. */
    initialMouse?: {
        readonly x: number;
        readonly y: number;
        readonly pressed: boolean;
    };
}
/** Options for {@link WebSketchRunner.exportGif} and {@link WebSketchRunner.recordGifFrames}. */
export interface GifExportOptions {
    /** Override FPS (defaults to the sketch's `save_gif` fps, or 15). */
    fps?: number;
    /** Override frame count (defaults to the sketch's `save_gif` frames, `dur()`, or 60). */
    frames?: number;
    /** Optional deterministic 64-bit seed for reproducible exports. */
    randomSeed?: bigint;
    /** Optional progress callback invoked after each recorded frame. */
    onProgress?: (recordedFrames: number, totalFrames: number) => void;
}
/** Raw recorded RGBA8 frames returned by {@link WebSketchRunner.recordGifFrames}. */
export interface RecordedGifFramesData {
    readonly width: number;
    readonly height: number;
    readonly fps: number;
    readonly frames: Uint8Array[];
}
/**
 * Build the `"hipparchia"` WebAssembly import object linking a guest sketch
 * compiled against `hipparchia-sketch` to a {@link HipparchiaCore} instance.
 */
export declare function createHipparchiaImports(core: HipparchiaCore, options?: {
    randomSeed?: bigint;
}): {
    imports: WebAssembly.Imports;
    attachMemory: (memory: WebAssembly.Memory) => void;
    takeLastPanic: () => string | null;
    clearLastPanic: () => void;
};
/**
 * Browser host runner for a compiled Rust Hipparchia sketch (`.wasm` built
 * against `hipparchia-sketch`). Mirrors `hipparchia-host::SketchRunner`:
 * links the guest's `"hipparchia"` imports to {@link HipparchiaCore}, drives
 * `hp_setup`/`hp_draw`, renders RGBA8 frames via WebGPU or CPU fallback, and
 * exports animated GIF89a bytes in memory.
 */
export declare class WebSketchRunner {
    private readonly module;
    private readonly core;
    private readonly preferWebGpu;
    private readonly preloadedImages;
    private readonly randomSeed?;
    private guest;
    private disposed;
    private pendingOp;
    private cachedBackendName;
    private cachedWidth;
    private cachedHeight;
    private cachedFrameCount;
    private cachedZoom;
    private cachedTargetFps;
    private cachedShouldExit;
    private cachedDuration;
    private cachedGifConfig;
    private pendingMouse;
    private bufferedLogs;
    private constructor();
    /**
     * Compile and instantiate a Rust sketch `.wasm` binary, register any
     * preloaded images, and invoke `hp_setup()`.
     */
    static load(wasmBytes: BufferSource | Uint8Array, options?: SketchRunnerOptions): Promise<WebSketchRunner>;
    private ensureAlive;
    /**
     * Serialize async operations that borrow `this.core` mutably across an
     * `await` (e.g. WebGPU `render_frame`), preventing `wasm-bindgen` aliasing
     * errors if a caller invokes `restart()` or `step()` concurrently.
     */
    private serialized;
    private syncMetadata;
    private invokeSetup;
    /** Active rasterization backend: `"webgpu"` or `"cpu"`. */
    get backendName(): string;
    /** Canvas width in pixels (at most 128). */
    get width(): number;
    /** Canvas height in pixels (at most 128). */
    get height(): number;
    /** Current frame counter (`0` before the first {@link step}). */
    get frameCount(): number;
    /** Preview zoom factor requested via `h.zoom(...)`. */
    get zoom(): number;
    /** Target playback FPS (from `h.save_gif`, or 60 by default). */
    get targetFps(): number;
    /** Whether the sketch called `h.exit()` or reached `h.dur(...)`. */
    get shouldExit(): boolean;
    /** Sketch duration configured via `h.dur(...)`, if any. */
    get duration(): number | undefined;
    /** GIF configuration requested by the sketch, if any. */
    get gifConfig(): RequestedGifConfig | undefined;
    /** Update mouse state in canvas coordinates (`0..=width`, `0..=height`). */
    setMouse(x: number, y: number, pressed: boolean): void;
    /** Register an image asset in memory for `h.image(path, ...)` calls. */
    registerImage(path: string, bytes: Uint8Array): Promise<[number, number]>;
    /** Drain lines logged by the sketch via `h.println(...)`. */
    takeLogs(): string[];
    /** Reset the sketch cleanly from frame 0 with a fresh guest instance. */
    restart(): Promise<void>;
    /**
     * Advance the sketch by one frame (`hp_draw`), rasterize into RGBA8, and
     * apply post-process dithering if configured.
     */
    step(): Promise<RenderedFrame>;
    /**
     * Record raw RGBA8 animation frames starting cleanly from frame 1 using a
     * fresh guest instance (leaving live preview state intact).
     *
     * Keeping the recorded raw frames allows re-encoding with different GIF
     * optimization settings without re-running the sketch.
     */
    recordGifFrames(options?: GifExportOptions): Promise<RecordedGifFramesData>;
    /**
     * Export an animated GIF89a starting cleanly from frame 1 using a fresh
     * guest instance (leaving live preview state intact).
     */
    exportGif(options?: GifExportOptions): Promise<Uint8Array>;
    /** Release underlying Wasm/GPU resources once any in-flight render settles. */
    dispose(): void;
}
/**
 * Convenience entry point: take compiled Rust sketch `.wasm` bytes (built
 * against `hipparchia-sketch`), link their `"hipparchia"` imports against
 * `hipparchia-core` running in the page, invoke `hp_setup()`, and return a
 * ready-to-step {@link WebSketchRunner}.
 */
export declare function loadSketch(wasmBytes: BufferSource | Uint8Array, options?: SketchRunnerOptions): Promise<WebSketchRunner>;
