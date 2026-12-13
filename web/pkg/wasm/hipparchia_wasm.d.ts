/* tslint:disable */
/* eslint-disable */

/**
 * Post-process dithering algorithm (matches `hipparchia_core::DitherAlgorithm`).
 */
export enum DitherAlgorithm {
    Floyd = 0,
    Bayer = 1,
    BlueNoise = 2,
}

/**
 * Ellipse coordinate mode (matches `hipparchia_core::EllipseMode`).
 */
export enum EllipseMode {
    Center = 0,
    Radius = 1,
    Corner = 2,
    Corners = 3,
}

/**
 * GIF capture mode (matches `hipparchia_core::GifMode`).
 */
export enum GifMode {
    EveryFrame = 0,
    OnKey = 1,
}

/**
 * Holds raw recorded RGBA8 frames in Wasm memory so the browser Optimize tab
 * (or its Web Worker) can re-encode repeatedly with different optimization
 * settings without re-running the sketch or re-copying frame buffers.
 */
export class GifOptimizeSession {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Append one tightly packed RGBA8 frame (`width * height * 4` bytes).
     */
    add_frame(rgba: Uint8Array | number[]): void;
    /**
     * Encode the stored raw frames using the supplied optimization parameters.
     * `dither`: `0` = Off, `1` = Floyd, `2` = Bayer, `3` = BlueNoise.
     */
    encode(delay_cs: number, frame_skip: number, colors: number, dither: number, scale: number, lossy: number, frame_diff: boolean, loop_count: number): Uint8Array;
    /**
     * Search optimization settings starting from the current options to fit
     * within `target_bytes`.
     */
    fit_target_size(target_bytes: number, delay_cs: number, frame_skip: number, colors: number, dither: number, scale: number, lossy: number, frame_diff: boolean, loop_count: number): GifTargetSizeResult;
    fps(): number;
    frame_count(): number;
    height(): number;
    constructor(width: number, height: number, fps: number);
    width(): number;
}

/**
 * In-memory animated GIF89a encoder exposed to JS/TS.
 */
export class GifRecorder {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Append one tightly packed RGBA8 frame (`width * height * 4` bytes).
     */
    add_frame(rgba: Uint8Array | number[]): void;
    /**
     * Finalize the GIF stream and return the complete GIF89a bytes.
     */
    finish(): Uint8Array;
    constructor(width: number, height: number, fps: number);
}

/**
 * Result returned by [`GifOptimizeSession::fit_target_size`].
 */
export class GifTargetSizeResult {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    bytes(): Uint8Array;
    readonly colors: number;
    readonly delay_cs: number;
    readonly dither: number;
    readonly file_size: number;
    readonly fits: boolean;
    readonly frame_diff: boolean;
    readonly frame_skip: number;
    readonly loop_count: number;
    readonly lossy: number;
    readonly output_frames: number;
    readonly output_height: number;
    readonly output_width: number;
    readonly scale: number;
    readonly summary: string;
    readonly target_bytes: number;
}

/**
 * Spot highlight colors (matches `hipparchia_core::HighlightColor`).
 */
export enum HighlightColor {
    Red = 0,
    Green = 1,
    Blue = 2,
    Yellow = 3,
    Magenta = 4,
    Cyan = 5,
}

/**
 * Browser-side Hipparchia core runtime holding the drawing [`Context`],
 * optional WebGPU device/pipeline (with automatic CPU raster fallback), and
 * the most recently rendered RGBA8 frame buffer.
 */
export class HipparchiaCore {
    free(): void;
    [Symbol.dispose](): void;
    apply_pending_size(): void;
    /**
     * Active rasterization backend: `"webgpu"` or `"cpu"`.
     */
    backend_name(): string;
    background(gray: number): void;
    /**
     * Advance the frame counter (`frame_count += 1`) and check `dur()`.
     * Call immediately before invoking the sketch's `hp_draw()`.
     */
    begin_frame(): void;
    buffer_from_bytes(elem_kind: number, bytes: Uint8Array | number[]): number;
    buffer_from_bytes_oversized(elem_kind: number, byte_len: number): number;
    buffer_new(elem_kind: number, count: number): number;
    buffer_write(id: number, elem_kind: number, bytes: Uint8Array | number[]): void;
    buffer_write_oversized(id: number, elem_kind: number, byte_len: number): void;
    canvas_to_texture(): number;
    canvas_to_texture_new(): number;
    circle(x: number, y: number, d: number): void;
    clear_depth(): void;
    compute_shader_buffer(id: number, name: string, buf_id: number, writable: boolean): void;
    compute_shader_new(source: string): number;
    compute_shader_set_buffer(id: number, name: string, buf_id: number): void;
    compute_shader_set_bytes(id: number, name: string, kind: number, bytes: Uint8Array | number[]): void;
    compute_shader_set_texture(id: number, name: string, tex_id: number, linear: boolean, repeat: boolean): void;
    compute_shader_texture(id: number, name: string, tex_id: number, linear: boolean, repeat: boolean, writable: boolean): void;
    compute_shader_uniform_bytes(id: number, name: string, kind: number, bytes: Uint8Array | number[]): void;
    /**
     * Asynchronously create a core runtime. When `prefer_webgpu` is `true`,
     * initializes `wgpu` on browser WebGPU (`navigator.gpu`) and falls back
     * transparently to the CPU rasterizer if WebGPU is unavailable.
     */
    static create(width: number, height: number, prefer_webgpu: boolean): Promise<HipparchiaCore>;
    dispatch_compute_id(id: number, dims: number, x: number, y: number, z: number): void;
    dither(algorithm: DitherAlgorithm, colors: number): void;
    dither_for(algorithm: DitherAlgorithm, colors: number): void;
    dither_for_raw(algorithm: number, colors: number): void;
    dither_for_reset(): void;
    dither_offset(x: number, y: number): void;
    dither_raw(algorithm: number, colors: number): void;
    draw_render_shader_id(id: number, topology: number, vertex_count: number, instance_count: number): void;
    draw_render_shader_quads_id(id: number, vertex_count: number, instance_count: number, size: number): void;
    draw_shader_id(id: number): void;
    dur(frames: bigint): void;
    duration(): bigint | undefined;
    ellipse(x: number, y: number, w: number, h: number): void;
    ellipse_mode(mode: EllipseMode): void;
    ellipse_mode_raw(mode: number): void;
    exit(): void;
    fill(gray: number): void;
    frame_count(): bigint;
    height(): number;
    highlight(color: HighlightColor): void;
    highlight_raw(color: number): void;
    image(path: string, x: number, y: number): void;
    image_size(path: string, x: number, y: number, w: number, h: number): void;
    is_recording_gif(): boolean;
    /**
     * Whether the active rasterization backend is WebGPU.
     */
    is_webgpu(): boolean;
    /**
     * Copy of the most recently rendered RGBA8 frame buffer.
     */
    last_frame_rgba(): Uint8Array;
    line(x1: number, y1: number, x2: number, y2: number): void;
    mouse_pressed(): boolean;
    mouse_x(): number;
    mouse_y(): number;
    /**
     * Create a core runtime initialized with the synchronous CPU rasterizer.
     */
    constructor(width: number, height: number);
    no_dither_for(): void;
    no_fill(): void;
    no_stroke(): void;
    pop(): void;
    println(msg: string): void;
    progress(): number;
    push(): void;
    rect(x: number, y: number, w: number, h: number): void;
    rect_mode(mode: RectMode): void;
    rect_mode_raw(mode: number): void;
    /**
     * Register encoded image bytes (PNG, JPEG, GIF, WebP, BMP) under `path` so
     * sketches calling `h.image(path, ...)` or `h.image_size(path, ...)` work
     * in the browser without a filesystem. Returns `[width, height]`.
     */
    register_image(path: string, bytes: Uint8Array | number[]): Uint32Array;
    /**
     * Synchronous CPU rasterization of the current frame (works regardless of
     * whether WebGPU was initialized).
     */
    render_frame_cpu(): Uint8Array;
    /**
     * Consume recorded frame geometry, render to tightly packed RGBA8 using
     * WebGPU (if available, including GPU dithering) or the CPU raster
     * fallback (with CPU dithering), and return the frame bytes.
     */
    render_frame(): Promise<Uint8Array>;
    render_shader_buffer(id: number, name: string, buf_id: number): void;
    render_shader_highlight_raw(id: number, color: number): void;
    render_shader_new(source: string): number;
    render_shader_set_buffer(id: number, name: string, buf_id: number): void;
    render_shader_set_bytes(id: number, name: string, kind: number, bytes: Uint8Array | number[]): void;
    render_shader_set_raw(id: number, name: string, kind: number, x: number, y: number, z: number, w: number): void;
    render_shader_uniform_bytes(id: number, name: string, kind: number, bytes: Uint8Array | number[]): void;
    render_shader_uniform_raw(id: number, name: string, kind: number, x: number, y: number, z: number, w: number): void;
    report_pending_shader_errors(): void;
    requested_gif_fps(): number | undefined;
    requested_gif_frames(): bigint | undefined;
    requested_gif_mode(): GifMode | undefined;
    /**
     * Reset all sketch drawing state (preserving any initialized WebGPU device).
     */
    reset(width: number, height: number): void;
    rotate(angle: number): void;
    save_gif(fps: number, frames: bigint, mode: GifMode): void;
    save_gif_raw(fps: number, frames: bigint, mode: number): void;
    save_gif_to_raw(path: string, fps: number, frames: bigint, mode: number): number;
    scale(x: number, y: number): void;
    scale_uniform(s: number): void;
    set_mouse(x: number, y: number, pressed: boolean): void;
    set_sketch_name(name: string): void;
    shader_new(source: string): number;
    shader_set_bytes(id: number, name: string, kind: number, bytes: Uint8Array | number[]): void;
    shader_set_raw(id: number, name: string, kind: number, x: number, y: number, z: number, w: number): void;
    shader_uniform_bytes(id: number, name: string, kind: number, bytes: Uint8Array | number[]): void;
    shader_uniform_raw(id: number, name: string, kind: number, x: number, y: number, z: number, w: number): void;
    should_exit(): boolean;
    size(w: number, h: number): void;
    square(x: number, y: number, extent: number): void;
    stroke_cap(cap: StrokeCap): void;
    stroke_cap_raw(cap: number): void;
    stroke(gray: number): void;
    stroke_weight(w: number): void;
    take_logs(): string[];
    texture_from_image(path: string): number;
    texture_height(id: number): number;
    texture_new(w: number, h: number): number;
    texture_to_canvas(id: number, linear: boolean, repeat: boolean): void;
    texture_width(id: number): number;
    time(): number;
    translate(x: number, y: number): void;
    width(): number;
    zoom(factor: number): void;
    zoom_factor(): number;
}

/**
 * Rectangle coordinate mode (matches `hipparchia_core::RectMode`).
 */
export enum RectMode {
    Corner = 0,
    Corners = 1,
    Center = 2,
    Radius = 3,
}

/**
 * Stroke cap style (matches `hipparchia_core::StrokeCap`).
 */
export enum StrokeCap {
    Rect = 0,
}

/**
 * Structured WGSL validation error returned by [`validate_wgsl_shader`], with
 * 1-based line and column numbers relative to the user's shader snippet.
 */
export class WgslValidationError {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    readonly column: number | undefined;
    readonly line: number | undefined;
    readonly message: string;
}

/**
 * Cosine of `x` degrees.
 */
export function cos_deg(x: number): number;

/**
 * Default GIF delay in centiseconds (10 ms units) for a given `fps`.
 */
export function default_gif_delay_cs(fps: number): number;

/**
 * Number of gray levels (`128`: `0` = black ..= `127` = white).
 */
export function gray_levels(): number;

/**
 * Linearly remap `value` from `[from_min, from_max]` into `[to_min, to_max]`.
 */
export function map_range(value: number, from_min: number, from_max: number, to_min: number, to_max: number): number;

/**
 * Maximum canvas width and height in pixels (`128`).
 */
export function max_size(): number;

/**
 * Return a fresh non-zero 64-bit PRNG seed for initializing a guest sketch's
 * `hp_random_seed` import.
 */
export function next_random_seed(): bigint;

/**
 * Sine of `x` degrees (Processing/Hipparchia convention).
 */
export function sin_deg(x: number): number;

/**
 * Tangent of `x` degrees.
 */
export function tan_deg(x: number): number;

/**
 * Validate a user WGSL `ComputeShader` snippet with `naga` using the exact same
 * wrapping and built-in helper library as `ComputeShader::new`.
 */
export function validate_compute_wgsl_shader(source: string, uniforms_spec: string): WgslValidationError | undefined;

/**
 * Validate a user WGSL `ComputeShader` snippet with custom uniforms, bound
 * storage buffers (`name:wgsl_type:rw|r`), and bound textures (`name:rw|r`).
 */
export function validate_compute_wgsl_shader_with_bindings(source: string, uniforms_spec: string, buffers_spec: string, textures_spec: string): WgslValidationError | undefined;

/**
 * Validate a user WGSL `RenderShader` snippet with `naga` using the exact same
 * wrapping, `Varyings` flattening, and built-in helper library as `RenderShader::new`.
 *
 * `uniforms_spec` lists declared custom uniforms one per line as `name:f32`,
 * `name:vec2f`, or `name:vec4f`. Returns `undefined` when valid.
 */
export function validate_render_wgsl_shader(source: string, uniforms_spec: string): WgslValidationError | undefined;

/**
 * Validate a user WGSL `RenderShader` snippet with custom uniforms and bound
 * storage buffers (`buffers_spec` lines formatted as `name:wgsl_type`).
 */
export function validate_render_wgsl_shader_with_bindings(source: string, uniforms_spec: string, buffers_spec: string): WgslValidationError | undefined;

/**
 * Validate a user WGSL `PixelShader` snippet with `naga` using the exact same
 * wrapping and built-in helper library as `PixelShader::new`.
 *
 * `uniforms_spec` lists declared custom uniforms one per line as `name:f32`,
 * `name:vec2f`, or `name:vec4f`. Returns `undefined` when valid.
 */
export function validate_wgsl_shader(source: string, uniforms_spec: string): WgslValidationError | undefined;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_gifoptimizesession_free: (a: number, b: number) => void;
    readonly __wbg_gifrecorder_free: (a: number, b: number) => void;
    readonly __wbg_giftargetsizeresult_free: (a: number, b: number) => void;
    readonly __wbg_hipparchiacore_free: (a: number, b: number) => void;
    readonly __wbg_wgslvalidationerror_free: (a: number, b: number) => void;
    readonly cos_deg: (a: number) => number;
    readonly default_gif_delay_cs: (a: number) => number;
    readonly gifoptimizesession_add_frame: (a: number, b: number, c: number, d: number) => void;
    readonly gifoptimizesession_encode: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => void;
    readonly gifoptimizesession_fit_target_size: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => void;
    readonly gifoptimizesession_fps: (a: number) => number;
    readonly gifoptimizesession_frame_count: (a: number) => number;
    readonly gifoptimizesession_height: (a: number) => number;
    readonly gifoptimizesession_new: (a: number, b: number, c: number, d: number) => void;
    readonly gifoptimizesession_width: (a: number) => number;
    readonly gifrecorder_add_frame: (a: number, b: number, c: number, d: number) => void;
    readonly gifrecorder_finish: (a: number, b: number) => void;
    readonly gifrecorder_new: (a: number, b: number, c: number, d: number) => void;
    readonly giftargetsizeresult_bytes: (a: number, b: number) => void;
    readonly giftargetsizeresult_colors: (a: number) => number;
    readonly giftargetsizeresult_delay_cs: (a: number) => number;
    readonly giftargetsizeresult_dither: (a: number) => number;
    readonly giftargetsizeresult_file_size: (a: number) => number;
    readonly giftargetsizeresult_fits: (a: number) => number;
    readonly giftargetsizeresult_frame_diff: (a: number) => number;
    readonly giftargetsizeresult_frame_skip: (a: number) => number;
    readonly giftargetsizeresult_loop_count: (a: number) => number;
    readonly giftargetsizeresult_lossy: (a: number) => number;
    readonly giftargetsizeresult_output_frames: (a: number) => number;
    readonly giftargetsizeresult_output_height: (a: number) => number;
    readonly giftargetsizeresult_output_width: (a: number) => number;
    readonly giftargetsizeresult_scale: (a: number) => number;
    readonly giftargetsizeresult_summary: (a: number, b: number) => void;
    readonly giftargetsizeresult_target_bytes: (a: number) => number;
    readonly gray_levels: () => number;
    readonly hipparchiacore_apply_pending_size: (a: number) => void;
    readonly hipparchiacore_backend_name: (a: number, b: number) => void;
    readonly hipparchiacore_background: (a: number, b: number) => void;
    readonly hipparchiacore_begin_frame: (a: number) => void;
    readonly hipparchiacore_buffer_from_bytes: (a: number, b: number, c: number, d: number) => number;
    readonly hipparchiacore_buffer_from_bytes_oversized: (a: number, b: number, c: number) => number;
    readonly hipparchiacore_buffer_new: (a: number, b: number, c: number) => number;
    readonly hipparchiacore_buffer_write: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_buffer_write_oversized: (a: number, b: number, c: number, d: number) => void;
    readonly hipparchiacore_canvas_to_texture: (a: number) => number;
    readonly hipparchiacore_canvas_to_texture_new: (a: number) => number;
    readonly hipparchiacore_circle: (a: number, b: number, c: number, d: number) => void;
    readonly hipparchiacore_clear_depth: (a: number) => void;
    readonly hipparchiacore_compute_shader_buffer: (a: number, b: number, c: number, d: number, e: number, f: number) => void;
    readonly hipparchiacore_compute_shader_new: (a: number, b: number, c: number) => number;
    readonly hipparchiacore_compute_shader_set_buffer: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_compute_shader_set_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly hipparchiacore_compute_shader_set_texture: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly hipparchiacore_compute_shader_texture: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly hipparchiacore_compute_shader_uniform_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly hipparchiacore_create: (a: number, b: number, c: number) => any;
    readonly hipparchiacore_dispatch_compute_id: (a: number, b: number, c: number, d: number, e: number, f: number) => void;
    readonly hipparchiacore_dither: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_dither_for: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_dither_for_raw: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_dither_for_reset: (a: number) => void;
    readonly hipparchiacore_dither_offset: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_dither_raw: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_draw_render_shader_id: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_draw_render_shader_quads_id: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_draw_shader_id: (a: number, b: number) => void;
    readonly hipparchiacore_dur: (a: number, b: bigint) => void;
    readonly hipparchiacore_duration: (a: number, b: number) => void;
    readonly hipparchiacore_ellipse: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_ellipse_mode: (a: number, b: number) => void;
    readonly hipparchiacore_ellipse_mode_raw: (a: number, b: number) => void;
    readonly hipparchiacore_exit: (a: number) => void;
    readonly hipparchiacore_fill: (a: number, b: number) => void;
    readonly hipparchiacore_frame_count: (a: number) => bigint;
    readonly hipparchiacore_height: (a: number) => number;
    readonly hipparchiacore_highlight: (a: number, b: number) => void;
    readonly hipparchiacore_highlight_raw: (a: number, b: number) => void;
    readonly hipparchiacore_image: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_image_size: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly hipparchiacore_is_recording_gif: (a: number) => number;
    readonly hipparchiacore_is_webgpu: (a: number) => number;
    readonly hipparchiacore_last_frame_rgba: (a: number, b: number) => void;
    readonly hipparchiacore_line: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_mouse_pressed: (a: number) => number;
    readonly hipparchiacore_mouse_x: (a: number) => number;
    readonly hipparchiacore_mouse_y: (a: number) => number;
    readonly hipparchiacore_new: (a: number, b: number) => number;
    readonly hipparchiacore_no_dither_for: (a: number) => void;
    readonly hipparchiacore_no_fill: (a: number) => void;
    readonly hipparchiacore_no_stroke: (a: number) => void;
    readonly hipparchiacore_pop: (a: number) => void;
    readonly hipparchiacore_println: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_progress: (a: number) => number;
    readonly hipparchiacore_push: (a: number) => void;
    readonly hipparchiacore_rect: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_rect_mode: (a: number, b: number) => void;
    readonly hipparchiacore_rect_mode_raw: (a: number, b: number) => void;
    readonly hipparchiacore_register_image: (a: number, b: number, c: number, d: number, e: number, f: number) => void;
    readonly hipparchiacore_render_frame: (a: number) => any;
    readonly hipparchiacore_render_frame_cpu: (a: number, b: number) => void;
    readonly hipparchiacore_render_shader_buffer: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_render_shader_highlight_raw: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_render_shader_new: (a: number, b: number, c: number) => number;
    readonly hipparchiacore_render_shader_set_buffer: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly hipparchiacore_render_shader_set_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly hipparchiacore_render_shader_set_raw: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => void;
    readonly hipparchiacore_render_shader_uniform_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly hipparchiacore_render_shader_uniform_raw: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => void;
    readonly hipparchiacore_report_pending_shader_errors: (a: number) => void;
    readonly hipparchiacore_requested_gif_fps: (a: number) => number;
    readonly hipparchiacore_requested_gif_frames: (a: number, b: number) => void;
    readonly hipparchiacore_requested_gif_mode: (a: number) => number;
    readonly hipparchiacore_reset: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_rotate: (a: number, b: number) => void;
    readonly hipparchiacore_save_gif: (a: number, b: number, c: bigint, d: number) => void;
    readonly hipparchiacore_save_gif_raw: (a: number, b: number, c: bigint, d: number) => void;
    readonly hipparchiacore_save_gif_to_raw: (a: number, b: number, c: number, d: number, e: bigint, f: number) => number;
    readonly hipparchiacore_scale: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_scale_uniform: (a: number, b: number) => void;
    readonly hipparchiacore_set_mouse: (a: number, b: number, c: number, d: number) => void;
    readonly hipparchiacore_set_sketch_name: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_shader_new: (a: number, b: number, c: number) => number;
    readonly hipparchiacore_shader_set_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly hipparchiacore_shader_set_raw: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => void;
    readonly hipparchiacore_shader_uniform_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly hipparchiacore_shader_uniform_raw: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => void;
    readonly hipparchiacore_should_exit: (a: number) => number;
    readonly hipparchiacore_size: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_square: (a: number, b: number, c: number, d: number) => void;
    readonly hipparchiacore_stroke: (a: number, b: number) => void;
    readonly hipparchiacore_stroke_cap: (a: number, b: number) => void;
    readonly hipparchiacore_stroke_cap_raw: (a: number, b: number) => void;
    readonly hipparchiacore_stroke_weight: (a: number, b: number) => void;
    readonly hipparchiacore_take_logs: (a: number, b: number) => void;
    readonly hipparchiacore_texture_from_image: (a: number, b: number, c: number) => number;
    readonly hipparchiacore_texture_height: (a: number, b: number) => number;
    readonly hipparchiacore_texture_new: (a: number, b: number, c: number) => number;
    readonly hipparchiacore_texture_to_canvas: (a: number, b: number, c: number, d: number) => void;
    readonly hipparchiacore_texture_width: (a: number, b: number) => number;
    readonly hipparchiacore_time: (a: number) => number;
    readonly hipparchiacore_translate: (a: number, b: number, c: number) => void;
    readonly hipparchiacore_width: (a: number) => number;
    readonly hipparchiacore_zoom: (a: number, b: number) => void;
    readonly hipparchiacore_zoom_factor: (a: number) => number;
    readonly map_range: (a: number, b: number, c: number, d: number, e: number) => number;
    readonly max_size: () => number;
    readonly next_random_seed: () => bigint;
    readonly sin_deg: (a: number) => number;
    readonly tan_deg: (a: number) => number;
    readonly validate_compute_wgsl_shader: (a: number, b: number, c: number, d: number) => number;
    readonly validate_compute_wgsl_shader_with_bindings: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => number;
    readonly validate_render_wgsl_shader: (a: number, b: number, c: number, d: number) => number;
    readonly validate_render_wgsl_shader_with_bindings: (a: number, b: number, c: number, d: number, e: number, f: number) => number;
    readonly validate_wgsl_shader: (a: number, b: number, c: number, d: number) => number;
    readonly wgslvalidationerror_column: (a: number) => number;
    readonly wgslvalidationerror_line: (a: number) => number;
    readonly wgslvalidationerror_message: (a: number, b: number) => void;
    readonly __wasm_bindgen_func_elem_4886: (a: number, b: number, c: any, d: any) => void;
    readonly __wasm_bindgen_func_elem_4908: (a: number, b: number, c: number, d: any) => void;
    readonly __wasm_bindgen_func_elem_3593: (a: number, b: number, c: any) => void;
    readonly __wasm_bindgen_func_elem_3593_155: (a: number, b: number, c: any) => void;
    readonly __wbindgen_export: (a: number, b: number) => number;
    readonly __wbindgen_export2: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_export3: (a: number, b: number, c: number) => void;
    readonly __wbindgen_export4: (a: number) => void;
    readonly __wbindgen_export5: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_export6: (a: number, b: number) => void;
    readonly __wbindgen_add_to_stack_pointer: (a: number) => number;
    readonly __wbindgen_export7: (a: number) => void;
    readonly __wbindgen_export8: (a: number, b: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
