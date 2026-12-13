import initWasm, {
  GifRecorder,
  HipparchiaCore,
  max_size,
  next_random_seed,
  type InitInput,
} from "../wasm/hipparchia_wasm.js";

const MAX_GUEST_STR_LEN = 64 * 1024;
const MAX_GUEST_PATH_LEN = 4 * 1024;
const MAX_BUFFER_BYTES = 4 * 1024 * 1024;
const DEFAULT_TARGET_FPS = 60;
const DEFAULT_GIF_FPS = 15;
const DEFAULT_GIF_FRAMES = 60;

const textDecoder = new TextDecoder("utf-8", { fatal: true });

let wasmInitPromise: Promise<unknown> | null = null;

/**
 * Initialize the underlying `hipparchia-wasm` core module once. Safe to call
 * multiple times; subsequent calls reuse the cached promise.
 */
export function initHipparchia(moduleOrPath?: InitInput): Promise<unknown> {
  if (!wasmInitPromise) {
    wasmInitPromise = initWasm(moduleOrPath);
  }
  return wasmInitPromise;
}

/** Error raised when loading, instantiating, or executing a sketch `.wasm`. */
export class SketchRuntimeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SketchRuntimeError";
  }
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
  initialMouse?: { readonly x: number; readonly y: number; readonly pressed: boolean };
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

interface GuestExports {
  memory?: WebAssembly.Memory;
  main?: (...args: number[]) => unknown;
  _start?: () => void;
  hp_setup?: () => void;
  hp_draw?: () => void;
}

interface ImportBridgeState {
  memory: WebAssembly.Memory | null;
  lastPanic: string | null;
}

function readGuestString(
  state: ImportBridgeState,
  ptr: number,
  len: number,
  maxLen: number,
): string {
  const byteLen = len >>> 0;
  if (byteLen > maxLen) {
    throw new SketchRuntimeError(
      `guest string length ${byteLen} exceeds maximum ${maxLen}`,
    );
  }
  const memory = state.memory;
  if (!memory) {
    throw new SketchRuntimeError("guest module does not export linear memory");
  }
  const start = ptr >>> 0;
  const end = start + byteLen;
  const view = new Uint8Array(memory.buffer);
  if (end > view.byteLength) {
    throw new SketchRuntimeError("guest string pointer out of bounds");
  }
  return textDecoder.decode(view.subarray(start, end));
}

function readGuestBytes(
  state: ImportBridgeState,
  ptr: number,
  len: number,
  maxLen: number,
): Uint8Array {
  const byteLen = len >>> 0;
  if (byteLen === 0) {
    return new Uint8Array(0);
  }
  if (byteLen > maxLen) {
    throw new SketchRuntimeError(
      `guest byte slice length ${byteLen} exceeds maximum ${maxLen}`,
    );
  }
  const memory = state.memory;
  if (!memory) {
    throw new SketchRuntimeError("guest module does not export linear memory");
  }
  const start = ptr >>> 0;
  const end = start + byteLen;
  const view = new Uint8Array(memory.buffer);
  if (end > view.byteLength) {
    throw new SketchRuntimeError("guest byte slice pointer out of bounds");
  }
  return view.slice(start, end);
}

/**
 * Build the `"hipparchia"` WebAssembly import object linking a guest sketch
 * compiled against `hipparchia-sketch` to a {@link HipparchiaCore} instance.
 */
export function createHipparchiaImports(
  core: HipparchiaCore,
  options?: { randomSeed?: bigint },
): {
  imports: WebAssembly.Imports;
  attachMemory: (memory: WebAssembly.Memory) => void;
  takeLastPanic: () => string | null;
  clearLastPanic: () => void;
} {
  const state: ImportBridgeState = {
    memory: null,
    lastPanic: null,
  };

  let fixedSeed = options?.randomSeed;

  const hipparchia: WebAssembly.ModuleImports = {
    // Context state queries
    hp_width: (): number => core.width(),
    hp_height: (): number => core.height(),
    hp_frame_count: (): bigint => core.frame_count(),
    hp_mouse_x: (): number => core.mouse_x(),
    hp_mouse_y: (): number => core.mouse_y(),
    hp_mouse_pressed: (): number => (core.mouse_pressed() ? 1 : 0),

    // Lifecycle & canvas config
    hp_exit: (): void => core.exit(),
    hp_println: (ptr: number, len: number): void => {
      const msg = readGuestString(state, ptr, len, MAX_GUEST_STR_LEN);
      core.println(msg);
    },
    hp_dur: (frames: bigint): void => core.dur(frames),
    hp_size: (w: number, h: number): void => core.size(w >>> 0, h >>> 0),
    hp_zoom: (factor: number): void => core.zoom(factor),

    // Color / fill / stroke
    hp_background: (gray: number): void =>
      core.background(Math.min(gray >>> 0, 255)),
    hp_fill: (gray: number): void => core.fill(Math.min(gray >>> 0, 255)),
    hp_highlight: (color: number): void => core.highlight_raw(color >>> 0),
    hp_no_fill: (): void => core.no_fill(),
    hp_stroke: (gray: number): void => core.stroke(Math.min(gray >>> 0, 255)),
    hp_stroke_weight: (w: number): void => core.stroke_weight(w),
    hp_stroke_cap: (cap: number): void => core.stroke_cap_raw(cap >>> 0),
    hp_no_stroke: (): void => core.no_stroke(),

    // Shapes
    hp_line: (x1: number, y1: number, x2: number, y2: number): void =>
      core.line(x1, y1, x2, y2),
    hp_rect: (x: number, y: number, w: number, h: number): void =>
      core.rect(x, y, w, h),
    hp_square: (x: number, y: number, extent: number): void =>
      core.square(x, y, extent),
    hp_circle: (x: number, y: number, d: number): void => core.circle(x, y, d),
    hp_ellipse: (x: number, y: number, w: number, h: number): void =>
      core.ellipse(x, y, w, h),

    // Drawing modes
    hp_rect_mode: (mode: number): void => core.rect_mode_raw(mode >>> 0),
    hp_ellipse_mode: (mode: number): void => core.ellipse_mode_raw(mode >>> 0),

    // Transform stack
    hp_push: (): void => core.push(),
    hp_pop: (): void => core.pop(),
    hp_translate: (x: number, y: number): void => core.translate(x, y),
    hp_rotate: (angle: number): void => core.rotate(angle),
    hp_scale: (x: number, y: number): void => core.scale(x, y),
    hp_scale_uniform: (s: number): void => core.scale_uniform(s),

    // Dither & GIF
    hp_dither: (algorithm: number, colors: number): void =>
      core.dither_raw(algorithm >>> 0, colors >>> 0),
    hp_dither_offset: (x: number, y: number): void =>
      core.dither_offset(x | 0, y | 0),
    hp_dither_for: (algorithm: number, colors: number): void =>
      core.dither_for_raw(algorithm >>> 0, colors >>> 0),
    hp_no_dither_for: (): void => core.no_dither_for(),
    hp_dither_for_reset: (): void => core.dither_for_reset(),
    hp_save_gif: (fps: number, frames: bigint, mode: number): void =>
      core.save_gif_raw(fps >>> 0, frames, mode >>> 0),
    hp_save_gif_to: (
      pathPtr: number,
      pathLen: number,
      fps: number,
      frames: bigint,
      mode: number,
    ): number => {
      const path = readGuestString(state, pathPtr, pathLen, MAX_GUEST_PATH_LEN);
      return core.save_gif_to_raw(path, fps >>> 0, frames, mode >>> 0);
    },
    hp_is_recording_gif: (): number => (core.is_recording_gif() ? 1 : 0),

    // Images
    hp_image: (pathPtr: number, pathLen: number, x: number, y: number): void => {
      const path = readGuestString(state, pathPtr, pathLen, MAX_GUEST_PATH_LEN);
      core.image(path, x, y);
    },
    hp_image_size: (
      pathPtr: number,
      pathLen: number,
      x: number,
      y: number,
      w: number,
      h: number,
    ): void => {
      const path = readGuestString(state, pathPtr, pathLen, MAX_GUEST_PATH_LEN);
      core.image_size(path, x, y, w, h);
    },

    // Time, progress & pixel shaders
    hp_time: (): number => core.time(),
    hp_progress: (): number => core.progress(),
    hp_shader_new: (srcPtr: number, srcLen: number): number => {
      const src = readGuestString(state, srcPtr, srcLen, MAX_GUEST_STR_LEN);
      return core.shader_new(src);
    },
    hp_shader_uniform: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      x: number,
      y: number,
      z: number,
      w: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.shader_uniform_raw(id >>> 0, name, kind >>> 0, x, y, z, w);
    },
    hp_shader_set: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      x: number,
      y: number,
      z: number,
      w: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.shader_set_raw(id >>> 0, name, kind >>> 0, x, y, z, w);
    },
    hp_shader_uniform_bytes: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      dataPtr: number,
      dataLen: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      const bytes = readGuestBytes(state, dataPtr, dataLen, 64);
      core.shader_uniform_bytes(id >>> 0, name, kind >>> 0, bytes);
    },
    hp_shader_set_bytes: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      dataPtr: number,
      dataLen: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      const bytes = readGuestBytes(state, dataPtr, dataLen, 64);
      core.shader_set_bytes(id >>> 0, name, kind >>> 0, bytes);
    },
    hp_draw_shader: (id: number): void => core.draw_shader_id(id >>> 0),

    // Render shaders
    hp_render_shader_new: (srcPtr: number, srcLen: number): number => {
      const src = readGuestString(state, srcPtr, srcLen, MAX_GUEST_STR_LEN);
      return core.render_shader_new(src);
    },
    hp_render_shader_uniform: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      x: number,
      y: number,
      z: number,
      w: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.render_shader_uniform_raw(id >>> 0, name, kind >>> 0, x, y, z, w);
    },
    hp_render_shader_set: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      x: number,
      y: number,
      z: number,
      w: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.render_shader_set_raw(id >>> 0, name, kind >>> 0, x, y, z, w);
    },
    hp_render_shader_uniform_bytes: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      dataPtr: number,
      dataLen: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      const bytes = readGuestBytes(state, dataPtr, dataLen, 64);
      core.render_shader_uniform_bytes(id >>> 0, name, kind >>> 0, bytes);
    },
    hp_render_shader_set_bytes: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      dataPtr: number,
      dataLen: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      const bytes = readGuestBytes(state, dataPtr, dataLen, 64);
      core.render_shader_set_bytes(id >>> 0, name, kind >>> 0, bytes);
    },
    hp_render_shader_buffer: (
      id: number,
      namePtr: number,
      nameLen: number,
      bufId: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.render_shader_buffer(id >>> 0, name, bufId >>> 0);
    },
    hp_render_shader_set_buffer: (
      id: number,
      namePtr: number,
      nameLen: number,
      bufId: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.render_shader_set_buffer(id >>> 0, name, bufId >>> 0);
    },
    hp_render_shader_highlight: (id: number, color: number): void =>
      core.render_shader_highlight_raw(id >>> 0, color >>> 0),
    hp_draw_render_shader: (
      id: number,
      topology: number,
      vertexCount: number,
      instanceCount: number,
    ): void =>
      core.draw_render_shader_id(
        id >>> 0,
        topology >>> 0,
        vertexCount >>> 0,
        instanceCount >>> 0,
      ),
    hp_draw_render_shader_quads: (
      id: number,
      vertexCount: number,
      instanceCount: number,
      size: number,
    ): void =>
      core.draw_render_shader_quads_id(
        id >>> 0,
        vertexCount >>> 0,
        instanceCount >>> 0,
        size,
      ),

    // GPU storage buffers
    hp_buffer_new: (elemKind: number, count: number): number =>
      core.buffer_new(elemKind >>> 0, count >>> 0),
    hp_buffer_from_bytes: (
      elemKind: number,
      ptr: number,
      byteLen: number,
    ): number => {
      const len = byteLen >>> 0;
      if (len > MAX_BUFFER_BYTES) {
        return core.buffer_from_bytes_oversized(elemKind >>> 0, len);
      }
      const bytes = readGuestBytes(state, ptr, len, MAX_BUFFER_BYTES);
      return core.buffer_from_bytes(elemKind >>> 0, bytes);
    },
    hp_buffer_write: (
      id: number,
      elemKind: number,
      ptr: number,
      byteLen: number,
    ): void => {
      const len = byteLen >>> 0;
      if (len > MAX_BUFFER_BYTES) {
        core.buffer_write_oversized(id >>> 0, elemKind >>> 0, len);
        return;
      }
      const bytes = readGuestBytes(state, ptr, len, MAX_BUFFER_BYTES);
      core.buffer_write(id >>> 0, elemKind >>> 0, bytes);
    },

    // Compute shaders
    hp_compute_shader_new: (srcPtr: number, srcLen: number): number => {
      const src = readGuestString(state, srcPtr, srcLen, MAX_GUEST_STR_LEN);
      return core.compute_shader_new(src);
    },
    hp_compute_shader_uniform_bytes: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      dataPtr: number,
      dataLen: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      const bytes = readGuestBytes(state, dataPtr, dataLen, 64);
      core.compute_shader_uniform_bytes(id >>> 0, name, kind >>> 0, bytes);
    },
    hp_compute_shader_set_bytes: (
      id: number,
      namePtr: number,
      nameLen: number,
      kind: number,
      dataPtr: number,
      dataLen: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      const bytes = readGuestBytes(state, dataPtr, dataLen, 64);
      core.compute_shader_set_bytes(id >>> 0, name, kind >>> 0, bytes);
    },
    hp_compute_shader_buffer: (
      id: number,
      namePtr: number,
      nameLen: number,
      bufId: number,
      writable: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.compute_shader_buffer(id >>> 0, name, bufId >>> 0, (writable >>> 0) !== 0);
    },
    hp_compute_shader_set_buffer: (
      id: number,
      namePtr: number,
      nameLen: number,
      bufId: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.compute_shader_set_buffer(id >>> 0, name, bufId >>> 0);
    },
    hp_dispatch_compute: (
      id: number,
      dims: number,
      x: number,
      y: number,
      z: number,
    ): void =>
      core.dispatch_compute_id(
        id >>> 0,
        dims >>> 0,
        x >>> 0,
        y >>> 0,
        z >>> 0,
      ),

    // Depth & GPU textures
    hp_clear_depth: (): void => core.clear_depth(),
    hp_texture_new: (w: number, h: number): number =>
      core.texture_new(w >>> 0, h >>> 0),
    hp_texture_from_image: (pathPtr: number, pathLen: number): number => {
      const path = readGuestString(state, pathPtr, pathLen, MAX_GUEST_PATH_LEN);
      return core.texture_from_image(path);
    },
    hp_texture_width: (id: number): number => core.texture_width(id >>> 0),
    hp_texture_height: (id: number): number => core.texture_height(id >>> 0),
    hp_canvas_to_texture: (): number => core.canvas_to_texture(),
    hp_canvas_to_texture_new: (): number => core.canvas_to_texture_new(),
    hp_texture_to_canvas: (id: number, linear: number, repeat: number): void =>
      core.texture_to_canvas(
        id >>> 0,
        (linear >>> 0) !== 0,
        (repeat >>> 0) !== 0,
      ),
    hp_compute_shader_texture: (
      id: number,
      namePtr: number,
      nameLen: number,
      texId: number,
      linear: number,
      repeat: number,
      writable: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.compute_shader_texture(
        id >>> 0,
        name,
        texId >>> 0,
        (linear >>> 0) !== 0,
        (repeat >>> 0) !== 0,
        (writable >>> 0) !== 0,
      );
    },
    hp_compute_shader_set_texture: (
      id: number,
      namePtr: number,
      nameLen: number,
      texId: number,
      linear: number,
      repeat: number,
    ): void => {
      const name = readGuestString(state, namePtr, nameLen, MAX_GUEST_PATH_LEN);
      core.compute_shader_set_texture(
        id >>> 0,
        name,
        texId >>> 0,
        (linear >>> 0) !== 0,
        (repeat >>> 0) !== 0,
      );
    },

    // Random seed, sketch name & panic reporting
    hp_random_seed: (): bigint => {
      if (fixedSeed !== undefined) {
        const s = fixedSeed;
        fixedSeed = (fixedSeed + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
        return s === 0n ? 1n : s;
      }
      return next_random_seed();
    },
    hp_set_sketch_name: (ptr: number, len: number): void => {
      const name = readGuestString(state, ptr, len, MAX_GUEST_PATH_LEN);
      core.set_sketch_name(name);
    },
    hp_panic: (ptr: number, len: number): void => {
      state.lastPanic = readGuestString(state, ptr, len, MAX_GUEST_STR_LEN);
    },
  };

  return {
    imports: { hipparchia },
    attachMemory: (memory: WebAssembly.Memory) => {
      state.memory = memory;
    },
    takeLastPanic: () => {
      const p = state.lastPanic;
      state.lastPanic = null;
      return p;
    },
    clearLastPanic: () => {
      state.lastPanic = null;
    },
  };
}

interface InstantiatedSketch {
  instance: WebAssembly.Instance;
  hpSetup: () => void;
  hpDraw: () => void;
  takeLastPanic: () => string | null;
  clearLastPanic: () => void;
}

async function instantiateSketchModule(
  module: WebAssembly.Module,
  core: HipparchiaCore,
  randomSeed?: bigint,
): Promise<InstantiatedSketch> {
  const bridge = createHipparchiaImports(core, { randomSeed });
  let instance: WebAssembly.Instance;
  try {
    instance = await WebAssembly.instantiate(module, bridge.imports);
  } catch (err) {
    const panicMsg = bridge.takeLastPanic();
    throw new SketchRuntimeError(
      panicMsg ?? `failed to instantiate sketch wasm: ${String(err)}`,
    );
  }

  const exports = instance.exports as unknown as GuestExports;
  if (exports.memory instanceof WebAssembly.Memory) {
    bridge.attachMemory(exports.memory);
  }

  // Run registration entrypoint (`main` or `_start`) to register the Sketch impl.
  bridge.clearLastPanic();
  try {
    if (typeof exports.main === "function") {
      if (exports.main.length >= 2) {
        exports.main(0, 0);
      } else {
        exports.main();
      }
    } else if (typeof exports._start === "function") {
      exports._start();
    }
  } catch (err) {
    const panicMsg = bridge.takeLastPanic();
    throw new SketchRuntimeError(
      panicMsg ?? `sketch entrypoint trapped: ${String(err)}`,
    );
  }

  if (typeof exports.hp_setup !== "function") {
    throw new SketchRuntimeError("missing required wasm export: hp_setup");
  }
  if (typeof exports.hp_draw !== "function") {
    throw new SketchRuntimeError("missing required wasm export: hp_draw");
  }

  return {
    instance,
    hpSetup: exports.hp_setup,
    hpDraw: exports.hp_draw,
    takeLastPanic: bridge.takeLastPanic,
    clearLastPanic: bridge.clearLastPanic,
  };
}

/**
 * Browser host runner for a compiled Rust Hipparchia sketch (`.wasm` built
 * against `hipparchia-sketch`). Mirrors `hipparchia-host::SketchRunner`:
 * links the guest's `"hipparchia"` imports to {@link HipparchiaCore}, drives
 * `hp_setup`/`hp_draw`, renders RGBA8 frames via WebGPU or CPU fallback, and
 * exports animated GIF89a bytes in memory.
 */
export class WebSketchRunner {
  private readonly module: WebAssembly.Module;
  private readonly core: HipparchiaCore;
  private readonly preferWebGpu: boolean;
  private readonly preloadedImages: PreloadedImage[];
  private readonly randomSeed?: bigint;
  private guest: InstantiatedSketch;
  private disposed = false;
  private pendingOp: Promise<unknown> = Promise.resolve();

  // Cached metadata & queues so getters / mouse updates never borrow the
  // wasm-bindgen HipparchiaCore while an async WebGPU render_frame is in flight.
  private cachedBackendName: string;
  private cachedWidth: number;
  private cachedHeight: number;
  private cachedFrameCount: number;
  private cachedZoom: number;
  private cachedTargetFps: number;
  private cachedShouldExit: boolean;
  private cachedDuration: number | undefined;
  private cachedGifConfig: RequestedGifConfig | undefined;
  private pendingMouse: { x: number; y: number; pressed: boolean } | null = null;
  private bufferedLogs: string[] = [];

  private constructor(
    module: WebAssembly.Module,
    core: HipparchiaCore,
    guest: InstantiatedSketch,
    preferWebGpu: boolean,
    preloadedImages: PreloadedImage[],
    randomSeed?: bigint,
  ) {
    this.module = module;
    this.core = core;
    this.guest = guest;
    this.preferWebGpu = preferWebGpu;
    this.preloadedImages = preloadedImages;
    this.randomSeed = randomSeed;
    this.cachedBackendName = core.backend_name();
    this.cachedWidth = core.width();
    this.cachedHeight = core.height();
    this.cachedFrameCount = Number(core.frame_count());
    this.cachedZoom = core.zoom_factor();
    this.cachedTargetFps = DEFAULT_TARGET_FPS;
    this.cachedShouldExit = false;
    this.cachedDuration = undefined;
    this.cachedGifConfig = undefined;
  }

  /**
   * Compile and instantiate a Rust sketch `.wasm` binary, register any
   * preloaded images, and invoke `hp_setup()`.
   */
  static async load(
    wasmBytes: BufferSource | Uint8Array,
    options: SketchRunnerOptions = {},
  ): Promise<WebSketchRunner> {
    await initHipparchia();
    const preferWebGpu = options.preferWebGpu ?? true;
    const preloadedImages = [...(options.images ?? [])];

    const compileInput: BufferSource =
      wasmBytes instanceof Uint8Array
        ? new Uint8Array(wasmBytes)
        : wasmBytes;

    let module: WebAssembly.Module;
    try {
      module = await WebAssembly.compile(compileInput);
    } catch (err) {
      throw new SketchRuntimeError(
        `failed to compile sketch wasm: ${String(err)}`,
      );
    }

    const size = max_size();
    const core = await HipparchiaCore.create(size, size, preferWebGpu);
    try {
      for (const img of preloadedImages) {
        core.register_image(img.path, img.bytes);
      }
      const guest = await instantiateSketchModule(
        module,
        core,
        options.randomSeed,
      );
      const runner = new WebSketchRunner(
        module,
        core,
        guest,
        preferWebGpu,
        preloadedImages,
        options.randomSeed,
      );
      if (options.initialMouse) {
        core.set_mouse(
          options.initialMouse.x,
          options.initialMouse.y,
          options.initialMouse.pressed,
        );
      }
      runner.invokeSetup();
      return runner;
    } catch (err) {
      core.free();
      throw err;
    }
  }

  private ensureAlive(): void {
    if (this.disposed) {
      throw new SketchRuntimeError("WebSketchRunner has been disposed");
    }
  }

  /**
   * Serialize async operations that borrow `this.core` mutably across an
   * `await` (e.g. WebGPU `render_frame`), preventing `wasm-bindgen` aliasing
   * errors if a caller invokes `restart()` or `step()` concurrently.
   */
  private serialized<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.pendingOp.then(fn, fn);
    this.pendingOp = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }

  private syncMetadata(): void {
    this.cachedBackendName = this.core.backend_name();
    this.cachedWidth = this.core.width();
    this.cachedHeight = this.core.height();
    this.cachedFrameCount = Number(this.core.frame_count());
    this.cachedZoom = this.core.zoom_factor();
    this.cachedTargetFps =
      this.core.requested_gif_fps() ?? DEFAULT_TARGET_FPS;
    this.cachedShouldExit = this.core.should_exit();
    const d = this.core.duration();
    this.cachedDuration = d === undefined ? undefined : Number(d);
    const fps = this.core.requested_gif_fps();
    const frames = this.core.requested_gif_frames();
    const mode = this.core.requested_gif_mode();
    this.cachedGifConfig =
      fps !== undefined && frames !== undefined && mode !== undefined
        ? { fps, frames: Number(frames), mode }
        : undefined;
    const newLogs = this.core.take_logs();
    if (newLogs.length > 0) {
      this.bufferedLogs.push(...newLogs);
    }
  }

  private invokeSetup(): void {
    this.guest.clearLastPanic();
    try {
      this.guest.hpSetup();
    } catch (err) {
      const panicMsg = this.guest.takeLastPanic();
      throw new SketchRuntimeError(
        panicMsg ?? `sketch hp_setup trapped: ${String(err)}`,
      );
    }
    this.core.apply_pending_size();
    this.core.report_pending_shader_errors();
    this.syncMetadata();
  }

  /** Active rasterization backend: `"webgpu"` or `"cpu"`. */
  get backendName(): string {
    this.ensureAlive();
    return this.cachedBackendName;
  }

  /** Canvas width in pixels (at most 128). */
  get width(): number {
    this.ensureAlive();
    return this.cachedWidth;
  }

  /** Canvas height in pixels (at most 128). */
  get height(): number {
    this.ensureAlive();
    return this.cachedHeight;
  }

  /** Current frame counter (`0` before the first {@link step}). */
  get frameCount(): number {
    this.ensureAlive();
    return this.cachedFrameCount;
  }

  /** Preview zoom factor requested via `h.zoom(...)`. */
  get zoom(): number {
    this.ensureAlive();
    return this.cachedZoom;
  }

  /** Target playback FPS (from `h.save_gif`, or 60 by default). */
  get targetFps(): number {
    this.ensureAlive();
    return this.cachedTargetFps;
  }

  /** Whether the sketch called `h.exit()` or reached `h.dur(...)`. */
  get shouldExit(): boolean {
    this.ensureAlive();
    return this.cachedShouldExit;
  }

  /** Sketch duration configured via `h.dur(...)`, if any. */
  get duration(): number | undefined {
    this.ensureAlive();
    return this.cachedDuration;
  }

  /** GIF configuration requested by the sketch, if any. */
  get gifConfig(): RequestedGifConfig | undefined {
    this.ensureAlive();
    return this.cachedGifConfig;
  }

  /** Update mouse state in canvas coordinates (`0..=width`, `0..=height`). */
  setMouse(x: number, y: number, pressed: boolean): void {
    this.ensureAlive();
    this.pendingMouse = { x, y, pressed };
  }

  /** Register an image asset in memory for `h.image(path, ...)` calls. */
  registerImage(path: string, bytes: Uint8Array): Promise<[number, number]> {
    return this.serialized(async () => {
      this.ensureAlive();
      const dims = this.core.register_image(path, bytes);
      this.preloadedImages.push({ path, bytes });
      return [dims[0], dims[1]] as [number, number];
    });
  }

  /** Drain lines logged by the sketch via `h.println(...)`. */
  takeLogs(): string[] {
    this.ensureAlive();
    return this.bufferedLogs.splice(0, this.bufferedLogs.length);
  }

  /** Reset the sketch cleanly from frame 0 with a fresh guest instance. */
  restart(): Promise<void> {
    return this.serialized(async () => {
      this.ensureAlive();
      const size = max_size();
      this.core.reset(size, size);
      for (const img of this.preloadedImages) {
        this.core.register_image(img.path, img.bytes);
      }
      this.guest = await instantiateSketchModule(
        this.module,
        this.core,
        this.randomSeed,
      );
      if (this.pendingMouse) {
        this.core.set_mouse(
          this.pendingMouse.x,
          this.pendingMouse.y,
          this.pendingMouse.pressed,
        );
      }
      this.invokeSetup();
    });
  }

  /**
   * Advance the sketch by one frame (`hp_draw`), rasterize into RGBA8, and
   * apply post-process dithering if configured.
   */
  step(): Promise<RenderedFrame> {
    return this.serialized(async () => {
      this.ensureAlive();
      if (this.pendingMouse) {
        this.core.set_mouse(
          this.pendingMouse.x,
          this.pendingMouse.y,
          this.pendingMouse.pressed,
        );
      }
      this.core.begin_frame();
      this.guest.clearLastPanic();
      try {
        this.guest.hpDraw();
      } catch (err) {
        const panicMsg = this.guest.takeLastPanic();
        throw new SketchRuntimeError(
          panicMsg ?? `sketch hp_draw trapped: ${String(err)}`,
        );
      }
      const rgba = await this.core.render_frame();
      this.syncMetadata();
      return {
        width: this.cachedWidth,
        height: this.cachedHeight,
        frameCount: this.cachedFrameCount,
        rgba,
      };
    });
  }

  /**
   * Record raw RGBA8 animation frames starting cleanly from frame 1 using a
   * fresh guest instance (leaving live preview state intact).
   *
   * Keeping the recorded raw frames allows re-encoding with different GIF
   * optimization settings without re-running the sketch.
   */
  async recordGifFrames(
    options: GifExportOptions = {},
  ): Promise<RecordedGifFramesData> {
    this.ensureAlive();
    const size = max_size();
    const exportCore = await HipparchiaCore.create(
      size,
      size,
      this.preferWebGpu,
    );
    try {
      for (const img of this.preloadedImages) {
        exportCore.register_image(img.path, img.bytes);
      }
      const guest = await instantiateSketchModule(
        this.module,
        exportCore,
        options.randomSeed ?? this.randomSeed,
      );

      guest.clearLastPanic();
      try {
        guest.hpSetup();
      } catch (err) {
        const panicMsg = guest.takeLastPanic();
        throw new SketchRuntimeError(
          panicMsg ?? `export hp_setup trapped: ${String(err)}`,
        );
      }
      exportCore.apply_pending_size();
      exportCore.report_pending_shader_errors();

      const fps = Math.max(
        1,
        Math.round(
          options.fps ?? exportCore.requested_gif_fps() ?? DEFAULT_GIF_FPS,
        ),
      );
      const reqFrames = exportCore.requested_gif_frames();
      const durFrames = exportCore.duration();
      const totalFrames = Math.max(
        1,
        Math.round(
          options.frames ??
            (reqFrames !== undefined ? Number(reqFrames) : undefined) ??
            (durFrames !== undefined ? Number(durFrames) : undefined) ??
            DEFAULT_GIF_FRAMES,
        ),
      );

      const width = exportCore.width();
      const height = exportCore.height();
      const frames: Uint8Array[] = [];

      for (let i = 0; i < totalFrames; i++) {
        exportCore.begin_frame();
        guest.clearLastPanic();
        try {
          guest.hpDraw();
        } catch (err) {
          const panicMsg = guest.takeLastPanic();
          throw new SketchRuntimeError(
            panicMsg ?? `export hp_draw trapped: ${String(err)}`,
          );
        }
        const rgba = await exportCore.render_frame();
        frames.push(rgba);
        options.onProgress?.(i + 1, totalFrames);
        if (exportCore.should_exit()) {
          break;
        }
      }

      return { width, height, fps, frames };
    } finally {
      exportCore.free();
    }
  }

  /**
   * Export an animated GIF89a starting cleanly from frame 1 using a fresh
   * guest instance (leaving live preview state intact).
   */
  async exportGif(options: GifExportOptions = {}): Promise<Uint8Array> {
    const recorded = await this.recordGifFrames(options);
    const recorder = new GifRecorder(
      recorded.width,
      recorded.height,
      recorded.fps,
    );
    try {
      for (const rgba of recorded.frames) {
        recorder.add_frame(rgba);
      }
      return recorder.finish();
    } finally {
      recorder.free();
    }
  }

  /** Release underlying Wasm/GPU resources once any in-flight render settles. */
  dispose(): void {
    if (!this.disposed) {
      this.disposed = true;
      void this.pendingOp.finally(() => {
        this.core.free();
      });
    }
  }
}

/**
 * Convenience entry point: take compiled Rust sketch `.wasm` bytes (built
 * against `hipparchia-sketch`), link their `"hipparchia"` imports against
 * `hipparchia-core` running in the page, invoke `hp_setup()`, and return a
 * ready-to-step {@link WebSketchRunner}.
 */
export function loadSketch(
  wasmBytes: BufferSource | Uint8Array,
  options?: SketchRunnerOptions,
): Promise<WebSketchRunner> {
  return WebSketchRunner.load(wasmBytes, options);
}
