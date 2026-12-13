/* @ts-self-types="./hipparchia_wasm.d.ts" */

/**
 * Post-process dithering algorithm (matches `hipparchia_core::DitherAlgorithm`).
 * @enum {0 | 1 | 2}
 */
export const DitherAlgorithm = Object.freeze({
    Floyd: 0, "0": "Floyd",
    Bayer: 1, "1": "Bayer",
    BlueNoise: 2, "2": "BlueNoise",
});

/**
 * Ellipse coordinate mode (matches `hipparchia_core::EllipseMode`).
 * @enum {0 | 1 | 2 | 3}
 */
export const EllipseMode = Object.freeze({
    Center: 0, "0": "Center",
    Radius: 1, "1": "Radius",
    Corner: 2, "2": "Corner",
    Corners: 3, "3": "Corners",
});

/**
 * GIF capture mode (matches `hipparchia_core::GifMode`).
 * @enum {0 | 1}
 */
export const GifMode = Object.freeze({
    EveryFrame: 0, "0": "EveryFrame",
    OnKey: 1, "1": "OnKey",
});

/**
 * Holds raw recorded RGBA8 frames in Wasm memory so the browser Optimize tab
 * (or its Web Worker) can re-encode repeatedly with different optimization
 * settings without re-running the sketch or re-copying frame buffers.
 */
export class GifOptimizeSession {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        GifOptimizeSessionFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_gifoptimizesession_free(ptr, 0);
    }
    /**
     * Append one tightly packed RGBA8 frame (`width * height * 4` bytes).
     * @param {Uint8Array | number[]} rgba
     */
    add_frame(rgba) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            const ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_export);
            const len0 = WASM_VECTOR_LEN;
            wasm.gifoptimizesession_add_frame(retptr, this.__wbg_ptr, ptr0, len0);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            if (r1) {
                throw takeFromExternrefTable0(r0);
            }
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * Encode the stored raw frames using the supplied optimization parameters.
     * `dither`: `0` = Off, `1` = Floyd, `2` = Bayer, `3` = BlueNoise.
     * @param {number} delay_cs
     * @param {number} frame_skip
     * @param {number} colors
     * @param {number} dither
     * @param {number} scale
     * @param {number} lossy
     * @param {boolean} frame_diff
     * @param {number} loop_count
     * @returns {Uint8Array}
     */
    encode(delay_cs, frame_skip, colors, dither, scale, lossy, frame_diff, loop_count) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.gifoptimizesession_encode(retptr, this.__wbg_ptr, delay_cs, frame_skip, colors, dither, scale, lossy, frame_diff, loop_count);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var r2 = getDataViewMemory0().getInt32(retptr + 4 * 2, true);
            var r3 = getDataViewMemory0().getInt32(retptr + 4 * 3, true);
            if (r3) {
                throw takeFromExternrefTable0(r2);
            }
            var v1 = getArrayU8FromWasm0(r0, r1).slice();
            wasm.__wbindgen_export3(r0, r1 * 1, 1);
            return v1;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * Search optimization settings starting from the current options to fit
     * within `target_bytes`.
     * @param {number} target_bytes
     * @param {number} delay_cs
     * @param {number} frame_skip
     * @param {number} colors
     * @param {number} dither
     * @param {number} scale
     * @param {number} lossy
     * @param {boolean} frame_diff
     * @param {number} loop_count
     * @returns {GifTargetSizeResult}
     */
    fit_target_size(target_bytes, delay_cs, frame_skip, colors, dither, scale, lossy, frame_diff, loop_count) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.gifoptimizesession_fit_target_size(retptr, this.__wbg_ptr, target_bytes, delay_cs, frame_skip, colors, dither, scale, lossy, frame_diff, loop_count);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var r2 = getDataViewMemory0().getInt32(retptr + 4 * 2, true);
            if (r2) {
                throw takeFromExternrefTable0(r1);
            }
            return GifTargetSizeResult.__wrap(r0);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * @returns {number}
     */
    fps() {
        const ret = wasm.gifoptimizesession_fps(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    frame_count() {
        const ret = wasm.gifoptimizesession_frame_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    height() {
        const ret = wasm.gifoptimizesession_height(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {number} width
     * @param {number} height
     * @param {number} fps
     */
    constructor(width, height, fps) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.gifoptimizesession_new(retptr, width, height, fps);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var r2 = getDataViewMemory0().getInt32(retptr + 4 * 2, true);
            if (r2) {
                throw takeFromExternrefTable0(r1);
            }
            this.__wbg_ptr = r0;
            GifOptimizeSessionFinalization.register(this, this.__wbg_ptr, this);
            return this;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * @returns {number}
     */
    width() {
        const ret = wasm.gifoptimizesession_width(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) GifOptimizeSession.prototype[Symbol.dispose] = GifOptimizeSession.prototype.free;

/**
 * In-memory animated GIF89a encoder exposed to JS/TS.
 */
export class GifRecorder {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        GifRecorderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_gifrecorder_free(ptr, 0);
    }
    /**
     * Append one tightly packed RGBA8 frame (`width * height * 4` bytes).
     * @param {Uint8Array | number[]} rgba
     */
    add_frame(rgba) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            const ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_export);
            const len0 = WASM_VECTOR_LEN;
            wasm.gifrecorder_add_frame(retptr, this.__wbg_ptr, ptr0, len0);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            if (r1) {
                throw takeFromExternrefTable0(r0);
            }
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * Finalize the GIF stream and return the complete GIF89a bytes.
     * @returns {Uint8Array}
     */
    finish() {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.gifrecorder_finish(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var r2 = getDataViewMemory0().getInt32(retptr + 4 * 2, true);
            var r3 = getDataViewMemory0().getInt32(retptr + 4 * 3, true);
            if (r3) {
                throw takeFromExternrefTable0(r2);
            }
            var v1 = getArrayU8FromWasm0(r0, r1).slice();
            wasm.__wbindgen_export3(r0, r1 * 1, 1);
            return v1;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * @param {number} width
     * @param {number} height
     * @param {number} fps
     */
    constructor(width, height, fps) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.gifrecorder_new(retptr, width, height, fps);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var r2 = getDataViewMemory0().getInt32(retptr + 4 * 2, true);
            if (r2) {
                throw takeFromExternrefTable0(r1);
            }
            this.__wbg_ptr = r0;
            GifRecorderFinalization.register(this, this.__wbg_ptr, this);
            return this;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
}
if (Symbol.dispose) GifRecorder.prototype[Symbol.dispose] = GifRecorder.prototype.free;

/**
 * Result returned by [`GifOptimizeSession::fit_target_size`].
 */
export class GifTargetSizeResult {
    static __wrap(ptr) {
        const obj = Object.create(GifTargetSizeResult.prototype);
        obj.__wbg_ptr = ptr;
        GifTargetSizeResultFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        GifTargetSizeResultFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_giftargetsizeresult_free(ptr, 0);
    }
    /**
     * @returns {Uint8Array}
     */
    bytes() {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.giftargetsizeresult_bytes(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var v1 = getArrayU8FromWasm0(r0, r1).slice();
            wasm.__wbindgen_export3(r0, r1 * 1, 1);
            return v1;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * @returns {number}
     */
    get colors() {
        const ret = wasm.giftargetsizeresult_colors(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get delay_cs() {
        const ret = wasm.giftargetsizeresult_delay_cs(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get dither() {
        const ret = wasm.giftargetsizeresult_dither(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get file_size() {
        const ret = wasm.giftargetsizeresult_file_size(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {boolean}
     */
    get fits() {
        const ret = wasm.giftargetsizeresult_fits(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {boolean}
     */
    get frame_diff() {
        const ret = wasm.giftargetsizeresult_frame_diff(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    get frame_skip() {
        const ret = wasm.giftargetsizeresult_frame_skip(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get loop_count() {
        const ret = wasm.giftargetsizeresult_loop_count(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get lossy() {
        const ret = wasm.giftargetsizeresult_lossy(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get output_frames() {
        const ret = wasm.giftargetsizeresult_output_frames(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get output_height() {
        const ret = wasm.giftargetsizeresult_output_height(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get output_width() {
        const ret = wasm.giftargetsizeresult_output_width(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get scale() {
        const ret = wasm.giftargetsizeresult_scale(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {string}
     */
    get summary() {
        let deferred1_0;
        let deferred1_1;
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.giftargetsizeresult_summary(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            deferred1_0 = r0;
            deferred1_1 = r1;
            return getStringFromWasm0(r0, r1);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
            wasm.__wbindgen_export3(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @returns {number}
     */
    get target_bytes() {
        const ret = wasm.giftargetsizeresult_target_bytes(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) GifTargetSizeResult.prototype[Symbol.dispose] = GifTargetSizeResult.prototype.free;

/**
 * Spot highlight colors (matches `hipparchia_core::HighlightColor`).
 * @enum {0 | 1 | 2 | 3 | 4 | 5}
 */
export const HighlightColor = Object.freeze({
    Red: 0, "0": "Red",
    Green: 1, "1": "Green",
    Blue: 2, "2": "Blue",
    Yellow: 3, "3": "Yellow",
    Magenta: 4, "4": "Magenta",
    Cyan: 5, "5": "Cyan",
});

/**
 * Browser-side Hipparchia core runtime holding the drawing [`Context`],
 * optional WebGPU device/pipeline (with automatic CPU raster fallback), and
 * the most recently rendered RGBA8 frame buffer.
 */
export class HipparchiaCore {
    static __wrap(ptr) {
        const obj = Object.create(HipparchiaCore.prototype);
        obj.__wbg_ptr = ptr;
        HipparchiaCoreFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        HipparchiaCoreFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_hipparchiacore_free(ptr, 0);
    }
    apply_pending_size() {
        wasm.hipparchiacore_apply_pending_size(this.__wbg_ptr);
    }
    /**
     * Active rasterization backend: `"webgpu"` or `"cpu"`.
     * @returns {string}
     */
    backend_name() {
        let deferred1_0;
        let deferred1_1;
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.hipparchiacore_backend_name(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            deferred1_0 = r0;
            deferred1_1 = r1;
            return getStringFromWasm0(r0, r1);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
            wasm.__wbindgen_export3(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @param {number} gray
     */
    background(gray) {
        wasm.hipparchiacore_background(this.__wbg_ptr, gray);
    }
    /**
     * Advance the frame counter (`frame_count += 1`) and check `dur()`.
     * Call immediately before invoking the sketch's `hp_draw()`.
     */
    begin_frame() {
        wasm.hipparchiacore_begin_frame(this.__wbg_ptr);
    }
    /**
     * @param {number} elem_kind
     * @param {Uint8Array | number[]} bytes
     * @returns {number}
     */
    buffer_from_bytes(elem_kind, bytes) {
        const val2 = +elem_kind;
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.hipparchiacore_buffer_from_bytes(this.__wbg_ptr, val2, ptr0, len0);
        return ret >>> 0;
    }
    /**
     * @param {number} elem_kind
     * @param {number} byte_len
     * @returns {number}
     */
    buffer_from_bytes_oversized(elem_kind, byte_len) {
        const ret = wasm.hipparchiacore_buffer_from_bytes_oversized(this.__wbg_ptr, elem_kind, byte_len);
        return ret >>> 0;
    }
    /**
     * @param {number} elem_kind
     * @param {number} count
     * @returns {number}
     */
    buffer_new(elem_kind, count) {
        const ret = wasm.hipparchiacore_buffer_new(this.__wbg_ptr, elem_kind, count);
        return ret >>> 0;
    }
    /**
     * @param {number} id
     * @param {number} elem_kind
     * @param {Uint8Array | number[]} bytes
     */
    buffer_write(id, elem_kind, bytes) {
        const val2 = +id;
        const val3 = +elem_kind;
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_export);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_buffer_write(this.__wbg_ptr, val2, val3, ptr0, len0);
    }
    /**
     * @param {number} id
     * @param {number} elem_kind
     * @param {number} byte_len
     */
    buffer_write_oversized(id, elem_kind, byte_len) {
        wasm.hipparchiacore_buffer_write_oversized(this.__wbg_ptr, id, elem_kind, byte_len);
    }
    /**
     * @returns {number}
     */
    canvas_to_texture() {
        const ret = wasm.hipparchiacore_canvas_to_texture(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    canvas_to_texture_new() {
        const ret = wasm.hipparchiacore_canvas_to_texture_new(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {number} x
     * @param {number} y
     * @param {number} d
     */
    circle(x, y, d) {
        wasm.hipparchiacore_circle(this.__wbg_ptr, x, y, d);
    }
    clear_depth() {
        wasm.hipparchiacore_clear_depth(this.__wbg_ptr);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} buf_id
     * @param {boolean} writable
     */
    compute_shader_buffer(id, name, buf_id, writable) {
        const val2 = +id;
        const val3 = +buf_id;
        const val4 = +writable;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_compute_shader_buffer(this.__wbg_ptr, val2, ptr0, len0, val3, val4);
    }
    /**
     * @param {string} source
     * @returns {number}
     */
    compute_shader_new(source) {
        const ptr0 = passStringToWasm0(source, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.hipparchiacore_compute_shader_new(this.__wbg_ptr, ptr0, len0);
        return ret >>> 0;
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} buf_id
     */
    compute_shader_set_buffer(id, name, buf_id) {
        const val2 = +id;
        const val3 = +buf_id;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_compute_shader_set_buffer(this.__wbg_ptr, val2, ptr0, len0, val3);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {Uint8Array | number[]} bytes
     */
    compute_shader_set_bytes(id, name, kind, bytes) {
        const val3 = +id;
        const val4 = +kind;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(bytes, wasm.__wbindgen_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.hipparchiacore_compute_shader_set_bytes(this.__wbg_ptr, val3, ptr0, len0, val4, ptr1, len1);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} tex_id
     * @param {boolean} linear
     * @param {boolean} repeat
     */
    compute_shader_set_texture(id, name, tex_id, linear, repeat) {
        const val2 = +id;
        const val3 = +tex_id;
        const val4 = +linear;
        const val5 = +repeat;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_compute_shader_set_texture(this.__wbg_ptr, val2, ptr0, len0, val3, val4, val5);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} tex_id
     * @param {boolean} linear
     * @param {boolean} repeat
     * @param {boolean} writable
     */
    compute_shader_texture(id, name, tex_id, linear, repeat, writable) {
        const val2 = +id;
        const val3 = +tex_id;
        const val4 = +linear;
        const val5 = +repeat;
        const val6 = +writable;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_compute_shader_texture(this.__wbg_ptr, val2, ptr0, len0, val3, val4, val5, val6);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {Uint8Array | number[]} bytes
     */
    compute_shader_uniform_bytes(id, name, kind, bytes) {
        const val3 = +id;
        const val4 = +kind;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(bytes, wasm.__wbindgen_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.hipparchiacore_compute_shader_uniform_bytes(this.__wbg_ptr, val3, ptr0, len0, val4, ptr1, len1);
    }
    /**
     * Asynchronously create a core runtime. When `prefer_webgpu` is `true`,
     * initializes `wgpu` on browser WebGPU (`navigator.gpu`) and falls back
     * transparently to the CPU rasterizer if WebGPU is unavailable.
     * @param {number} width
     * @param {number} height
     * @param {boolean} prefer_webgpu
     * @returns {Promise<HipparchiaCore>}
     */
    static create(width, height, prefer_webgpu) {
        const ret = wasm.hipparchiacore_create(width, height, prefer_webgpu);
        return ret;
    }
    /**
     * @param {number} id
     * @param {number} dims
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    dispatch_compute_id(id, dims, x, y, z) {
        wasm.hipparchiacore_dispatch_compute_id(this.__wbg_ptr, id, dims, x, y, z);
    }
    /**
     * @param {DitherAlgorithm} algorithm
     * @param {number} colors
     */
    dither(algorithm, colors) {
        wasm.hipparchiacore_dither(this.__wbg_ptr, algorithm, colors);
    }
    /**
     * @param {DitherAlgorithm} algorithm
     * @param {number} colors
     */
    dither_for(algorithm, colors) {
        wasm.hipparchiacore_dither_for(this.__wbg_ptr, algorithm, colors);
    }
    /**
     * @param {number} algorithm
     * @param {number} colors
     */
    dither_for_raw(algorithm, colors) {
        wasm.hipparchiacore_dither_for_raw(this.__wbg_ptr, algorithm, colors);
    }
    dither_for_reset() {
        wasm.hipparchiacore_dither_for_reset(this.__wbg_ptr);
    }
    /**
     * @param {number} x
     * @param {number} y
     */
    dither_offset(x, y) {
        wasm.hipparchiacore_dither_offset(this.__wbg_ptr, x, y);
    }
    /**
     * @param {number} algorithm
     * @param {number} colors
     */
    dither_raw(algorithm, colors) {
        wasm.hipparchiacore_dither_raw(this.__wbg_ptr, algorithm, colors);
    }
    /**
     * @param {number} id
     * @param {number} topology
     * @param {number} vertex_count
     * @param {number} instance_count
     */
    draw_render_shader_id(id, topology, vertex_count, instance_count) {
        wasm.hipparchiacore_draw_render_shader_id(this.__wbg_ptr, id, topology, vertex_count, instance_count);
    }
    /**
     * @param {number} id
     * @param {number} vertex_count
     * @param {number} instance_count
     * @param {number} size
     */
    draw_render_shader_quads_id(id, vertex_count, instance_count, size) {
        wasm.hipparchiacore_draw_render_shader_quads_id(this.__wbg_ptr, id, vertex_count, instance_count, size);
    }
    /**
     * @param {number} id
     */
    draw_shader_id(id) {
        wasm.hipparchiacore_draw_shader_id(this.__wbg_ptr, id);
    }
    /**
     * @param {bigint} frames
     */
    dur(frames) {
        wasm.hipparchiacore_dur(this.__wbg_ptr, frames);
    }
    /**
     * @returns {bigint | undefined}
     */
    duration() {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.hipparchiacore_duration(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r2 = getDataViewMemory0().getBigInt64(retptr + 8 * 1, true);
            return r0 === 0 ? undefined : BigInt.asUintN(64, r2);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * @param {number} x
     * @param {number} y
     * @param {number} w
     * @param {number} h
     */
    ellipse(x, y, w, h) {
        wasm.hipparchiacore_ellipse(this.__wbg_ptr, x, y, w, h);
    }
    /**
     * @param {EllipseMode} mode
     */
    ellipse_mode(mode) {
        wasm.hipparchiacore_ellipse_mode(this.__wbg_ptr, mode);
    }
    /**
     * @param {number} mode
     */
    ellipse_mode_raw(mode) {
        wasm.hipparchiacore_ellipse_mode_raw(this.__wbg_ptr, mode);
    }
    exit() {
        wasm.hipparchiacore_exit(this.__wbg_ptr);
    }
    /**
     * @param {number} gray
     */
    fill(gray) {
        wasm.hipparchiacore_fill(this.__wbg_ptr, gray);
    }
    /**
     * @returns {bigint}
     */
    frame_count() {
        const ret = wasm.hipparchiacore_frame_count(this.__wbg_ptr);
        return BigInt.asUintN(64, ret);
    }
    /**
     * @returns {number}
     */
    height() {
        const ret = wasm.hipparchiacore_height(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {HighlightColor} color
     */
    highlight(color) {
        wasm.hipparchiacore_highlight(this.__wbg_ptr, color);
    }
    /**
     * @param {number} color
     */
    highlight_raw(color) {
        wasm.hipparchiacore_highlight_raw(this.__wbg_ptr, color);
    }
    /**
     * @param {string} path
     * @param {number} x
     * @param {number} y
     */
    image(path, x, y) {
        const val2 = +x;
        const val3 = +y;
        const ptr0 = passStringToWasm0(path, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_image(this.__wbg_ptr, ptr0, len0, val2, val3);
    }
    /**
     * @param {string} path
     * @param {number} x
     * @param {number} y
     * @param {number} w
     * @param {number} h
     */
    image_size(path, x, y, w, h) {
        const val2 = +x;
        const val3 = +y;
        const val4 = +w;
        const val5 = +h;
        const ptr0 = passStringToWasm0(path, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_image_size(this.__wbg_ptr, ptr0, len0, val2, val3, val4, val5);
    }
    /**
     * @returns {boolean}
     */
    is_recording_gif() {
        const ret = wasm.hipparchiacore_is_recording_gif(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Whether the active rasterization backend is WebGPU.
     * @returns {boolean}
     */
    is_webgpu() {
        const ret = wasm.hipparchiacore_is_webgpu(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Copy of the most recently rendered RGBA8 frame buffer.
     * @returns {Uint8Array}
     */
    last_frame_rgba() {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.hipparchiacore_last_frame_rgba(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var v1 = getArrayU8FromWasm0(r0, r1).slice();
            wasm.__wbindgen_export3(r0, r1 * 1, 1);
            return v1;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * @param {number} x1
     * @param {number} y1
     * @param {number} x2
     * @param {number} y2
     */
    line(x1, y1, x2, y2) {
        wasm.hipparchiacore_line(this.__wbg_ptr, x1, y1, x2, y2);
    }
    /**
     * @returns {boolean}
     */
    mouse_pressed() {
        const ret = wasm.hipparchiacore_mouse_pressed(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    mouse_x() {
        const ret = wasm.hipparchiacore_mouse_x(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    mouse_y() {
        const ret = wasm.hipparchiacore_mouse_y(this.__wbg_ptr);
        return ret;
    }
    /**
     * Create a core runtime initialized with the synchronous CPU rasterizer.
     * @param {number} width
     * @param {number} height
     */
    constructor(width, height) {
        const ret = wasm.hipparchiacore_new(width, height);
        this.__wbg_ptr = ret;
        HipparchiaCoreFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    no_dither_for() {
        wasm.hipparchiacore_no_dither_for(this.__wbg_ptr);
    }
    no_fill() {
        wasm.hipparchiacore_no_fill(this.__wbg_ptr);
    }
    no_stroke() {
        wasm.hipparchiacore_no_stroke(this.__wbg_ptr);
    }
    pop() {
        wasm.hipparchiacore_pop(this.__wbg_ptr);
    }
    /**
     * @param {string} msg
     */
    println(msg) {
        const ptr0 = passStringToWasm0(msg, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_println(this.__wbg_ptr, ptr0, len0);
    }
    /**
     * @returns {number}
     */
    progress() {
        const ret = wasm.hipparchiacore_progress(this.__wbg_ptr);
        return ret;
    }
    push() {
        wasm.hipparchiacore_push(this.__wbg_ptr);
    }
    /**
     * @param {number} x
     * @param {number} y
     * @param {number} w
     * @param {number} h
     */
    rect(x, y, w, h) {
        wasm.hipparchiacore_rect(this.__wbg_ptr, x, y, w, h);
    }
    /**
     * @param {RectMode} mode
     */
    rect_mode(mode) {
        wasm.hipparchiacore_rect_mode(this.__wbg_ptr, mode);
    }
    /**
     * @param {number} mode
     */
    rect_mode_raw(mode) {
        wasm.hipparchiacore_rect_mode_raw(this.__wbg_ptr, mode);
    }
    /**
     * Register encoded image bytes (PNG, JPEG, GIF, WebP, BMP) under `path` so
     * sketches calling `h.image(path, ...)` or `h.image_size(path, ...)` work
     * in the browser without a filesystem. Returns `[width, height]`.
     * @param {string} path
     * @param {Uint8Array | number[]} bytes
     * @returns {Uint32Array}
     */
    register_image(path, bytes) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            let ptr0, len0, ptr1, len1;
            try {
                ptr0 = passStringToWasm0(path, wasm.__wbindgen_export, wasm.__wbindgen_export2);
                len0 = WASM_VECTOR_LEN;
                ptr1 = passArray8ToWasm0(bytes, wasm.__wbindgen_export);
                len1 = WASM_VECTOR_LEN;
            } catch (e) {
                if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
                if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
                throw e;
            }
            wasm.hipparchiacore_register_image(retptr, this.__wbg_ptr, ptr0, len0, ptr1, len1);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var r2 = getDataViewMemory0().getInt32(retptr + 4 * 2, true);
            var r3 = getDataViewMemory0().getInt32(retptr + 4 * 3, true);
            if (r3) {
                throw takeFromExternrefTable0(r2);
            }
            var v3 = getArrayU32FromWasm0(r0, r1).slice();
            wasm.__wbindgen_export3(r0, r1 * 4, 4);
            return v3;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * Synchronous CPU rasterization of the current frame (works regardless of
     * whether WebGPU was initialized).
     * @returns {Uint8Array}
     */
    render_frame_cpu() {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.hipparchiacore_render_frame_cpu(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var v1 = getArrayU8FromWasm0(r0, r1).slice();
            wasm.__wbindgen_export3(r0, r1 * 1, 1);
            return v1;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * Consume recorded frame geometry, render to tightly packed RGBA8 using
     * WebGPU (if available, including GPU dithering) or the CPU raster
     * fallback (with CPU dithering), and return the frame bytes.
     * @returns {Promise<Uint8Array>}
     */
    render_frame() {
        const ret = wasm.hipparchiacore_render_frame(this.__wbg_ptr);
        return ret;
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} buf_id
     */
    render_shader_buffer(id, name, buf_id) {
        const val2 = +id;
        const val3 = +buf_id;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_render_shader_buffer(this.__wbg_ptr, val2, ptr0, len0, val3);
    }
    /**
     * @param {number} id
     * @param {number} color
     */
    render_shader_highlight_raw(id, color) {
        wasm.hipparchiacore_render_shader_highlight_raw(this.__wbg_ptr, id, color);
    }
    /**
     * @param {string} source
     * @returns {number}
     */
    render_shader_new(source) {
        const ptr0 = passStringToWasm0(source, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.hipparchiacore_render_shader_new(this.__wbg_ptr, ptr0, len0);
        return ret >>> 0;
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} buf_id
     */
    render_shader_set_buffer(id, name, buf_id) {
        const val2 = +id;
        const val3 = +buf_id;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_render_shader_set_buffer(this.__wbg_ptr, val2, ptr0, len0, val3);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {Uint8Array | number[]} bytes
     */
    render_shader_set_bytes(id, name, kind, bytes) {
        const val3 = +id;
        const val4 = +kind;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(bytes, wasm.__wbindgen_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.hipparchiacore_render_shader_set_bytes(this.__wbg_ptr, val3, ptr0, len0, val4, ptr1, len1);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {number} x
     * @param {number} y
     * @param {number} z
     * @param {number} w
     */
    render_shader_set_raw(id, name, kind, x, y, z, w) {
        const val2 = +id;
        const val3 = +kind;
        const val4 = +x;
        const val5 = +y;
        const val6 = +z;
        const val7 = +w;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_render_shader_set_raw(this.__wbg_ptr, val2, ptr0, len0, val3, val4, val5, val6, val7);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {Uint8Array | number[]} bytes
     */
    render_shader_uniform_bytes(id, name, kind, bytes) {
        const val3 = +id;
        const val4 = +kind;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(bytes, wasm.__wbindgen_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.hipparchiacore_render_shader_uniform_bytes(this.__wbg_ptr, val3, ptr0, len0, val4, ptr1, len1);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {number} x
     * @param {number} y
     * @param {number} z
     * @param {number} w
     */
    render_shader_uniform_raw(id, name, kind, x, y, z, w) {
        const val2 = +id;
        const val3 = +kind;
        const val4 = +x;
        const val5 = +y;
        const val6 = +z;
        const val7 = +w;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_render_shader_uniform_raw(this.__wbg_ptr, val2, ptr0, len0, val3, val4, val5, val6, val7);
    }
    report_pending_shader_errors() {
        wasm.hipparchiacore_report_pending_shader_errors(this.__wbg_ptr);
    }
    /**
     * @returns {number | undefined}
     */
    requested_gif_fps() {
        const ret = wasm.hipparchiacore_requested_gif_fps(this.__wbg_ptr);
        return ret === 0xFFFFFF ? undefined : ret;
    }
    /**
     * @returns {bigint | undefined}
     */
    requested_gif_frames() {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.hipparchiacore_requested_gif_frames(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r2 = getDataViewMemory0().getBigInt64(retptr + 8 * 1, true);
            return r0 === 0 ? undefined : BigInt.asUintN(64, r2);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * @returns {GifMode | undefined}
     */
    requested_gif_mode() {
        const ret = wasm.hipparchiacore_requested_gif_mode(this.__wbg_ptr);
        return ret === 2 ? undefined : ret;
    }
    /**
     * Reset all sketch drawing state (preserving any initialized WebGPU device).
     * @param {number} width
     * @param {number} height
     */
    reset(width, height) {
        wasm.hipparchiacore_reset(this.__wbg_ptr, width, height);
    }
    /**
     * @param {number} angle
     */
    rotate(angle) {
        wasm.hipparchiacore_rotate(this.__wbg_ptr, angle);
    }
    /**
     * @param {number} fps
     * @param {bigint} frames
     * @param {GifMode} mode
     */
    save_gif(fps, frames, mode) {
        wasm.hipparchiacore_save_gif(this.__wbg_ptr, fps, frames, mode);
    }
    /**
     * @param {number} fps
     * @param {bigint} frames
     * @param {number} mode
     */
    save_gif_raw(fps, frames, mode) {
        wasm.hipparchiacore_save_gif_raw(this.__wbg_ptr, fps, frames, mode);
    }
    /**
     * @param {string} path
     * @param {number} fps
     * @param {bigint} frames
     * @param {number} mode
     * @returns {number}
     */
    save_gif_to_raw(path, fps, frames, mode) {
        const val2 = +fps;
        const val3 = BigInt.asIntN(64, frames);
        const val4 = +mode;
        const ptr0 = passStringToWasm0(path, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.hipparchiacore_save_gif_to_raw(this.__wbg_ptr, ptr0, len0, val2, val3, val4);
        return ret;
    }
    /**
     * @param {number} x
     * @param {number} y
     */
    scale(x, y) {
        wasm.hipparchiacore_scale(this.__wbg_ptr, x, y);
    }
    /**
     * @param {number} s
     */
    scale_uniform(s) {
        wasm.hipparchiacore_scale_uniform(this.__wbg_ptr, s);
    }
    /**
     * @param {number} x
     * @param {number} y
     * @param {boolean} pressed
     */
    set_mouse(x, y, pressed) {
        wasm.hipparchiacore_set_mouse(this.__wbg_ptr, x, y, pressed);
    }
    /**
     * @param {string} name
     */
    set_sketch_name(name) {
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_set_sketch_name(this.__wbg_ptr, ptr0, len0);
    }
    /**
     * @param {string} source
     * @returns {number}
     */
    shader_new(source) {
        const ptr0 = passStringToWasm0(source, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.hipparchiacore_shader_new(this.__wbg_ptr, ptr0, len0);
        return ret >>> 0;
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {Uint8Array | number[]} bytes
     */
    shader_set_bytes(id, name, kind, bytes) {
        const val3 = +id;
        const val4 = +kind;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(bytes, wasm.__wbindgen_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.hipparchiacore_shader_set_bytes(this.__wbg_ptr, val3, ptr0, len0, val4, ptr1, len1);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {number} x
     * @param {number} y
     * @param {number} z
     * @param {number} w
     */
    shader_set_raw(id, name, kind, x, y, z, w) {
        const val2 = +id;
        const val3 = +kind;
        const val4 = +x;
        const val5 = +y;
        const val6 = +z;
        const val7 = +w;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_shader_set_raw(this.__wbg_ptr, val2, ptr0, len0, val3, val4, val5, val6, val7);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {Uint8Array | number[]} bytes
     */
    shader_uniform_bytes(id, name, kind, bytes) {
        const val3 = +id;
        const val4 = +kind;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(bytes, wasm.__wbindgen_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.hipparchiacore_shader_uniform_bytes(this.__wbg_ptr, val3, ptr0, len0, val4, ptr1, len1);
    }
    /**
     * @param {number} id
     * @param {string} name
     * @param {number} kind
     * @param {number} x
     * @param {number} y
     * @param {number} z
     * @param {number} w
     */
    shader_uniform_raw(id, name, kind, x, y, z, w) {
        const val2 = +id;
        const val3 = +kind;
        const val4 = +x;
        const val5 = +y;
        const val6 = +z;
        const val7 = +w;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        wasm.hipparchiacore_shader_uniform_raw(this.__wbg_ptr, val2, ptr0, len0, val3, val4, val5, val6, val7);
    }
    /**
     * @returns {boolean}
     */
    should_exit() {
        const ret = wasm.hipparchiacore_should_exit(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @param {number} w
     * @param {number} h
     */
    size(w, h) {
        wasm.hipparchiacore_size(this.__wbg_ptr, w, h);
    }
    /**
     * @param {number} x
     * @param {number} y
     * @param {number} extent
     */
    square(x, y, extent) {
        wasm.hipparchiacore_square(this.__wbg_ptr, x, y, extent);
    }
    /**
     * @param {StrokeCap} cap
     */
    stroke_cap(cap) {
        wasm.hipparchiacore_stroke_cap(this.__wbg_ptr, cap);
    }
    /**
     * @param {number} cap
     */
    stroke_cap_raw(cap) {
        wasm.hipparchiacore_stroke_cap_raw(this.__wbg_ptr, cap);
    }
    /**
     * @param {number} gray
     */
    stroke(gray) {
        wasm.hipparchiacore_stroke(this.__wbg_ptr, gray);
    }
    /**
     * @param {number} w
     */
    stroke_weight(w) {
        wasm.hipparchiacore_stroke_weight(this.__wbg_ptr, w);
    }
    /**
     * @returns {string[]}
     */
    take_logs() {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.hipparchiacore_take_logs(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            var v1 = getArrayJsValueFromWasm0(r0, r1);
            wasm.__wbindgen_export3(r0, r1 * 4, 4);
            return v1;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
     * @param {string} path
     * @returns {number}
     */
    texture_from_image(path) {
        const ptr0 = passStringToWasm0(path, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.hipparchiacore_texture_from_image(this.__wbg_ptr, ptr0, len0);
        return ret >>> 0;
    }
    /**
     * @param {number} id
     * @returns {number}
     */
    texture_height(id) {
        const ret = wasm.hipparchiacore_texture_height(this.__wbg_ptr, id);
        return ret >>> 0;
    }
    /**
     * @param {number} w
     * @param {number} h
     * @returns {number}
     */
    texture_new(w, h) {
        const ret = wasm.hipparchiacore_texture_new(this.__wbg_ptr, w, h);
        return ret >>> 0;
    }
    /**
     * @param {number} id
     * @param {boolean} linear
     * @param {boolean} repeat
     */
    texture_to_canvas(id, linear, repeat) {
        wasm.hipparchiacore_texture_to_canvas(this.__wbg_ptr, id, linear, repeat);
    }
    /**
     * @param {number} id
     * @returns {number}
     */
    texture_width(id) {
        const ret = wasm.hipparchiacore_texture_width(this.__wbg_ptr, id);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    time() {
        const ret = wasm.hipparchiacore_time(this.__wbg_ptr);
        return ret;
    }
    /**
     * @param {number} x
     * @param {number} y
     */
    translate(x, y) {
        wasm.hipparchiacore_translate(this.__wbg_ptr, x, y);
    }
    /**
     * @returns {number}
     */
    width() {
        const ret = wasm.hipparchiacore_width(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {number} factor
     */
    zoom(factor) {
        wasm.hipparchiacore_zoom(this.__wbg_ptr, factor);
    }
    /**
     * @returns {number}
     */
    zoom_factor() {
        const ret = wasm.hipparchiacore_zoom_factor(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) HipparchiaCore.prototype[Symbol.dispose] = HipparchiaCore.prototype.free;

/**
 * Rectangle coordinate mode (matches `hipparchia_core::RectMode`).
 * @enum {0 | 1 | 2 | 3}
 */
export const RectMode = Object.freeze({
    Corner: 0, "0": "Corner",
    Corners: 1, "1": "Corners",
    Center: 2, "2": "Center",
    Radius: 3, "3": "Radius",
});

/**
 * Stroke cap style (matches `hipparchia_core::StrokeCap`).
 * @enum {0}
 */
export const StrokeCap = Object.freeze({
    Rect: 0, "0": "Rect",
});

/**
 * Structured WGSL validation error returned by [`validate_wgsl_shader`], with
 * 1-based line and column numbers relative to the user's shader snippet.
 */
export class WgslValidationError {
    static __wrap(ptr) {
        const obj = Object.create(WgslValidationError.prototype);
        obj.__wbg_ptr = ptr;
        WgslValidationErrorFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WgslValidationErrorFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wgslvalidationerror_free(ptr, 0);
    }
    /**
     * @returns {number | undefined}
     */
    get column() {
        const ret = wasm.wgslvalidationerror_column(this.__wbg_ptr);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * @returns {number | undefined}
     */
    get line() {
        const ret = wasm.wgslvalidationerror_line(this.__wbg_ptr);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * @returns {string}
     */
    get message() {
        let deferred1_0;
        let deferred1_1;
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
            wasm.wgslvalidationerror_message(retptr, this.__wbg_ptr);
            var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
            var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
            deferred1_0 = r0;
            deferred1_1 = r1;
            return getStringFromWasm0(r0, r1);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
            wasm.__wbindgen_export3(deferred1_0, deferred1_1, 1);
        }
    }
}
if (Symbol.dispose) WgslValidationError.prototype[Symbol.dispose] = WgslValidationError.prototype.free;

/**
 * Cosine of `x` degrees.
 * @param {number} x
 * @returns {number}
 */
export function cos_deg(x) {
    const ret = wasm.cos_deg(x);
    return ret;
}

/**
 * Default GIF delay in centiseconds (10 ms units) for a given `fps`.
 * @param {number} fps
 * @returns {number}
 */
export function default_gif_delay_cs(fps) {
    const ret = wasm.default_gif_delay_cs(fps);
    return ret;
}

/**
 * Number of gray levels (`128`: `0` = black ..= `127` = white).
 * @returns {number}
 */
export function gray_levels() {
    const ret = wasm.gray_levels();
    return ret;
}

/**
 * Linearly remap `value` from `[from_min, from_max]` into `[to_min, to_max]`.
 * @param {number} value
 * @param {number} from_min
 * @param {number} from_max
 * @param {number} to_min
 * @param {number} to_max
 * @returns {number}
 */
export function map_range(value, from_min, from_max, to_min, to_max) {
    const ret = wasm.map_range(value, from_min, from_max, to_min, to_max);
    return ret;
}

/**
 * Maximum canvas width and height in pixels (`128`).
 * @returns {number}
 */
export function max_size() {
    const ret = wasm.max_size();
    return ret >>> 0;
}

/**
 * Return a fresh non-zero 64-bit PRNG seed for initializing a guest sketch's
 * `hp_random_seed` import.
 * @returns {bigint}
 */
export function next_random_seed() {
    const ret = wasm.next_random_seed();
    return BigInt.asUintN(64, ret);
}

/**
 * Sine of `x` degrees (Processing/Hipparchia convention).
 * @param {number} x
 * @returns {number}
 */
export function sin_deg(x) {
    const ret = wasm.sin_deg(x);
    return ret;
}

/**
 * Tangent of `x` degrees.
 * @param {number} x
 * @returns {number}
 */
export function tan_deg(x) {
    const ret = wasm.tan_deg(x);
    return ret;
}

/**
 * Validate a user WGSL `ComputeShader` snippet with `naga` using the exact same
 * wrapping and built-in helper library as `ComputeShader::new`.
 * @param {string} source
 * @param {string} uniforms_spec
 * @returns {WgslValidationError | undefined}
 */
export function validate_compute_wgsl_shader(source, uniforms_spec) {
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passStringToWasm0(source, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passStringToWasm0(uniforms_spec, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.validate_compute_wgsl_shader(ptr0, len0, ptr1, len1);
    return ret === 0 ? undefined : WgslValidationError.__wrap(ret);
}

/**
 * Validate a user WGSL `ComputeShader` snippet with custom uniforms, bound
 * storage buffers (`name:wgsl_type:rw|r`), and bound textures (`name:rw|r`).
 * @param {string} source
 * @param {string} uniforms_spec
 * @param {string} buffers_spec
 * @param {string} textures_spec
 * @returns {WgslValidationError | undefined}
 */
export function validate_compute_wgsl_shader_with_bindings(source, uniforms_spec, buffers_spec, textures_spec) {
    let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
    try {
        ptr0 = passStringToWasm0(source, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passStringToWasm0(uniforms_spec, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passStringToWasm0(buffers_spec, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len2 = WASM_VECTOR_LEN;
        ptr3 = passStringToWasm0(textures_spec, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len3 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr3) { wasm.__wbindgen_export3(ptr3, len3 * 1, 1); }
        if (ptr2) { wasm.__wbindgen_export3(ptr2, len2 * 1, 1); }
        if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.validate_compute_wgsl_shader_with_bindings(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3);
    return ret === 0 ? undefined : WgslValidationError.__wrap(ret);
}

/**
 * Validate a user WGSL `RenderShader` snippet with `naga` using the exact same
 * wrapping, `Varyings` flattening, and built-in helper library as `RenderShader::new`.
 *
 * `uniforms_spec` lists declared custom uniforms one per line as `name:f32`,
 * `name:vec2f`, or `name:vec4f`. Returns `undefined` when valid.
 * @param {string} source
 * @param {string} uniforms_spec
 * @returns {WgslValidationError | undefined}
 */
export function validate_render_wgsl_shader(source, uniforms_spec) {
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passStringToWasm0(source, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passStringToWasm0(uniforms_spec, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.validate_render_wgsl_shader(ptr0, len0, ptr1, len1);
    return ret === 0 ? undefined : WgslValidationError.__wrap(ret);
}

/**
 * Validate a user WGSL `RenderShader` snippet with custom uniforms and bound
 * storage buffers (`buffers_spec` lines formatted as `name:wgsl_type`).
 * @param {string} source
 * @param {string} uniforms_spec
 * @param {string} buffers_spec
 * @returns {WgslValidationError | undefined}
 */
export function validate_render_wgsl_shader_with_bindings(source, uniforms_spec, buffers_spec) {
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passStringToWasm0(source, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passStringToWasm0(uniforms_spec, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passStringToWasm0(buffers_spec, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_export3(ptr2, len2 * 1, 1); }
        if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.validate_render_wgsl_shader_with_bindings(ptr0, len0, ptr1, len1, ptr2, len2);
    return ret === 0 ? undefined : WgslValidationError.__wrap(ret);
}

/**
 * Validate a user WGSL `PixelShader` snippet with `naga` using the exact same
 * wrapping and built-in helper library as `PixelShader::new`.
 *
 * `uniforms_spec` lists declared custom uniforms one per line as `name:f32`,
 * `name:vec2f`, or `name:vec4f`. Returns `undefined` when valid.
 * @param {string} source
 * @param {string} uniforms_spec
 * @returns {WgslValidationError | undefined}
 */
export function validate_wgsl_shader(source, uniforms_spec) {
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passStringToWasm0(source, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passStringToWasm0(uniforms_spec, wasm.__wbindgen_export, wasm.__wbindgen_export2);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_export3(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_export3(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.validate_wgsl_shader(ptr0, len0, ptr1, len1);
    return ret === 0 ? undefined : WgslValidationError.__wrap(ret);
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_208446807d0d1e30: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_Window_44a614001c1cf09e: function(arg0) {
            const ret = arg0.Window;
            return ret;
        },
        __wbg_WorkerGlobalScope_501167dadab90667: function(arg0) {
            const ret = arg0.WorkerGlobalScope;
            return ret;
        },
        __wbg___wbindgen_debug_string_f249a2a76caa9a55: function(arg0, arg1) {
            const ret = debugString(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_export, wasm.__wbindgen_export2);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_is_function_741ff2bb612836f5: function(arg0) {
            const ret = typeof(arg0) === 'function';
            return ret;
        },
        __wbg___wbindgen_is_null_c22311b1cc228e3a: function(arg0) {
            const ret = arg0 === null;
            return ret;
        },
        __wbg___wbindgen_is_undefined_be5b34249ff1fc15: function(arg0) {
            const ret = arg0 === undefined;
            return ret;
        },
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg__wbg_cb_unref_09736879a3f67559: function(arg0) {
            arg0._wbg_cb_unref();
        },
        __wbg_beginComputePass_42c1dc19dd244059: function(arg0, arg1) {
            const ret = arg0.beginComputePass(arg1);
            return ret;
        },
        __wbg_beginRenderPass_db0d7e086a54d4e9: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.beginRenderPass(arg1);
            return ret;
        }, arguments); },
        __wbg_buffer_aca05a93c046db1a: function(arg0) {
            const ret = arg0.buffer;
            return ret;
        },
        __wbg_call_a410eb4b59ed5965: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.call(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_copyBufferToBuffer_68f9e808541e0f9a: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.copyBufferToBuffer(arg1, arg2, arg3, arg4, arg5);
        }, arguments); },
        __wbg_copyTextureToBuffer_30230ca392aebf94: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.copyTextureToBuffer(arg1, arg2, arg3);
        }, arguments); },
        __wbg_copyTextureToTexture_577c0230854d42b6: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.copyTextureToTexture(arg1, arg2, arg3);
        }, arguments); },
        __wbg_createBindGroupLayout_52148bceb32b0363: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createBindGroupLayout(arg1);
            return ret;
        }, arguments); },
        __wbg_createBindGroup_4a548d28221a3724: function(arg0, arg1) {
            const ret = arg0.createBindGroup(arg1);
            return ret;
        },
        __wbg_createBuffer_d1005610945f1747: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createBuffer(arg1);
            return ret;
        }, arguments); },
        __wbg_createCommandEncoder_f1ebf253171c6c1b: function(arg0, arg1) {
            const ret = arg0.createCommandEncoder(arg1);
            return ret;
        },
        __wbg_createComputePipeline_62e5760885549445: function(arg0, arg1) {
            const ret = arg0.createComputePipeline(arg1);
            return ret;
        },
        __wbg_createPipelineLayout_8d969fc745f20f23: function(arg0, arg1) {
            const ret = arg0.createPipelineLayout(arg1);
            return ret;
        },
        __wbg_createRenderPipeline_cbfffa0158014887: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createRenderPipeline(arg1);
            return ret;
        }, arguments); },
        __wbg_createSampler_80b553fb1915ad98: function(arg0, arg1) {
            const ret = arg0.createSampler(arg1);
            return ret;
        },
        __wbg_createShaderModule_4a697f05633fc0d8: function(arg0, arg1) {
            const ret = arg0.createShaderModule(arg1);
            return ret;
        },
        __wbg_createTexture_280a9998f7845a4b: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createTexture(arg1);
            return ret;
        }, arguments); },
        __wbg_createView_d2ad3c9d12398d1d: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createView(arg1);
            return ret;
        }, arguments); },
        __wbg_dispatchWorkgroups_f22f0de17d48bf6f: function(arg0, arg1, arg2, arg3) {
            arg0.dispatchWorkgroups(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0);
        },
        __wbg_draw_144fe15cf5de8254: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.draw(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_end_65366a9d18a534f9: function(arg0) {
            arg0.end();
        },
        __wbg_end_68d2bd9f647a2a38: function(arg0) {
            arg0.end();
        },
        __wbg_error_0e3966570b045b4b: function(arg0) {
            const ret = arg0.error;
            return ret;
        },
        __wbg_finish_7d949e916fb756c0: function(arg0) {
            const ret = arg0.finish();
            return ret;
        },
        __wbg_finish_7dc4e63765afdf59: function(arg0, arg1) {
            const ret = arg0.finish(arg1);
            return ret;
        },
        __wbg_getMappedRange_60375862c28fcf7d: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getMappedRange(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_get_2080c49015e35254: function() { return handleError(function (arg0, arg1) {
            const ret = Reflect.get(arg0, arg1);
            return ret;
        }, arguments); },
        __wbg_gpu_f52c7c4d794ccc07: function(arg0) {
            const ret = arg0.gpu;
            return ret;
        },
        __wbg_hipparchiacore_new: function(arg0) {
            const ret = HipparchiaCore.__wrap(arg0);
            return ret;
        },
        __wbg_instanceof_GpuAdapter_a83e2d3bad3d1e7e: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUAdapter;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_GpuOutOfMemoryError_84e9d10fc8a48fb3: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUOutOfMemoryError;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_GpuValidationError_b944eaf51025264a: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUValidationError;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_label_6728914788243a6c: function(arg0, arg1) {
            const ret = arg1.label;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_export, wasm.__wbindgen_export2);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_length_186163212ffe79c3: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_mapAsync_d12bc60445b38969: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.mapAsync(arg1 >>> 0, arg2, arg3);
            return ret;
        },
        __wbg_message_1b8aa74a7f8dbbba: function(arg0, arg1) {
            const ret = arg1.message;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_export, wasm.__wbindgen_export2);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_navigator_9641ab32fa612dd1: function(arg0) {
            const ret = arg0.navigator;
            return ret;
        },
        __wbg_navigator_c17f443a6fe5d38d: function(arg0) {
            const ret = arg0.navigator;
            return ret;
        },
        __wbg_new_37eb45aaf5eeb820: function() {
            const ret = new Array();
            return ret;
        },
        __wbg_new_cd4348290afae586: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_from_slice_b8daf545a41c6aa0: function(arg0, arg1) {
            const ret = new Uint8Array(getArrayU8FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_typed_e09da9dae6ee5935: function(arg0, arg1) {
            try {
                var state0 = {a: arg0, b: arg1};
                var cb0 = (arg0, arg1) => {
                    const a = state0.a;
                    state0.a = 0;
                    try {
                        return __wasm_bindgen_func_elem_4869(a, state0.b, arg0, arg1);
                    } finally {
                        state0.a = a;
                    }
                };
                const ret = new Promise(cb0);
                return ret;
            } finally {
                state0.a = 0;
            }
        },
        __wbg_new_with_byte_offset_and_length_3cd32055a417f095: function(arg0, arg1, arg2) {
            const ret = new Uint8Array(arg0, arg1 >>> 0, arg2 >>> 0);
            return ret;
        },
        __wbg_now_463ac581d2fc7ea3: function() {
            const ret = Date.now();
            return ret;
        },
        __wbg_prototypesetcall_13162965d1fe7aa3: function(arg0, arg1, arg2) {
            Uint8Array.prototype.set.call(getArrayU8FromWasm0(arg0, arg1), arg2);
        },
        __wbg_push_c9f4893fc209f768: function(arg0, arg1) {
            const ret = arg0.push(arg1);
            return ret;
        },
        __wbg_queueMicrotask_1e8503a8a690f0a3: function(arg0) {
            const ret = arg0.queueMicrotask;
            return ret;
        },
        __wbg_queueMicrotask_4a1a4d8dd332373b: function(arg0) {
            queueMicrotask(arg0);
        },
        __wbg_queue_3dd21301b01f04a9: function(arg0) {
            const ret = arg0.queue;
            return ret;
        },
        __wbg_requestAdapter_dc3b730968f39ede: function(arg0, arg1) {
            const ret = arg0.requestAdapter(arg1);
            return ret;
        },
        __wbg_requestDevice_0666fa181666d96b: function(arg0, arg1) {
            const ret = arg0.requestDevice(arg1);
            return ret;
        },
        __wbg_resolve_dbf78ab4942478b0: function(arg0) {
            const ret = Promise.resolve(arg0);
            return ret;
        },
        __wbg_setBindGroup_0e436951403cf1df: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.setBindGroup(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
        }, arguments); },
        __wbg_setBindGroup_3e9afe0921b76fc0: function(arg0, arg1, arg2) {
            arg0.setBindGroup(arg1 >>> 0, arg2);
        },
        __wbg_setBindGroup_4d965ae927c8aca7: function(arg0, arg1, arg2) {
            arg0.setBindGroup(arg1 >>> 0, arg2);
        },
        __wbg_setBindGroup_626ce83ba910da46: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.setBindGroup(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
        }, arguments); },
        __wbg_setPipeline_53daa3617ec29b41: function(arg0, arg1) {
            arg0.setPipeline(arg1);
        },
        __wbg_setPipeline_88a119262ecbb240: function(arg0, arg1) {
            arg0.setPipeline(arg1);
        },
        __wbg_setVertexBuffer_6a8d07ae366fb470: function(arg0, arg1, arg2, arg3) {
            arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3);
        },
        __wbg_setVertexBuffer_8538c8d57ff796e6: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3, arg4);
        },
        __wbg_set_118fefd528ab0a79: function(arg0, arg1, arg2) {
            arg0.set(arg1, arg2 >>> 0);
        },
        __wbg_set_2793479888329cb6: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = Reflect.set(arg0, arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_set_a_258659e4e61dcec1: function(arg0, arg1) {
            arg0.a = arg1;
        },
        __wbg_set_access_ae2b40881154e05b: function(arg0, arg1) {
            arg0.access = __wbindgen_enum_GpuStorageTextureAccess[arg1];
        },
        __wbg_set_address_mode_u_e48f1cf00e1ec248: function(arg0, arg1) {
            arg0.addressModeU = __wbindgen_enum_GpuAddressMode[arg1];
        },
        __wbg_set_address_mode_v_6f94e09132f181bd: function(arg0, arg1) {
            arg0.addressModeV = __wbindgen_enum_GpuAddressMode[arg1];
        },
        __wbg_set_address_mode_w_0b576198666d7c95: function(arg0, arg1) {
            arg0.addressModeW = __wbindgen_enum_GpuAddressMode[arg1];
        },
        __wbg_set_alpha_2d6d673b4df57f89: function(arg0, arg1) {
            arg0.alpha = arg1;
        },
        __wbg_set_alpha_to_coverage_enabled_82e139612dc8d175: function(arg0, arg1) {
            arg0.alphaToCoverageEnabled = arg1 !== 0;
        },
        __wbg_set_array_layer_count_b5fe68ddcf103b43: function(arg0, arg1) {
            arg0.arrayLayerCount = arg1 >>> 0;
        },
        __wbg_set_array_stride_d4e4de1a287f0534: function(arg0, arg1) {
            arg0.arrayStride = arg1;
        },
        __wbg_set_aspect_55eb667adbf6fa4d: function(arg0, arg1) {
            arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
        },
        __wbg_set_attributes_ed6019660202eada: function(arg0, arg1) {
            arg0.attributes = arg1;
        },
        __wbg_set_b_9f034d83f71ead0a: function(arg0, arg1) {
            arg0.b = arg1;
        },
        __wbg_set_base_array_layer_84f45a0370ef952e: function(arg0, arg1) {
            arg0.baseArrayLayer = arg1 >>> 0;
        },
        __wbg_set_base_mip_level_a05b179f45079bad: function(arg0, arg1) {
            arg0.baseMipLevel = arg1 >>> 0;
        },
        __wbg_set_beginning_of_pass_write_index_0cbfebc945a8f423: function(arg0, arg1) {
            arg0.beginningOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_beginning_of_pass_write_index_3039953918e925c0: function(arg0, arg1) {
            arg0.beginningOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_bind_group_layouts_9fa3d4dd22955993: function(arg0, arg1) {
            arg0.bindGroupLayouts = arg1;
        },
        __wbg_set_binding_0ab8323147f68c70: function(arg0, arg1) {
            arg0.binding = arg1 >>> 0;
        },
        __wbg_set_binding_9c3c68946b2513e4: function(arg0, arg1) {
            arg0.binding = arg1 >>> 0;
        },
        __wbg_set_blend_7fd0988c06ead0aa: function(arg0, arg1) {
            arg0.blend = arg1;
        },
        __wbg_set_buffer_c465a203b56373bb: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_buffer_d4cfa870f75a29a2: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_buffer_fdec1f1633b6f093: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_buffers_f1bad03a2940ccc2: function(arg0, arg1) {
            arg0.buffers = arg1;
        },
        __wbg_set_bytes_per_row_1d6cadc0de10805c: function(arg0, arg1) {
            arg0.bytesPerRow = arg1 >>> 0;
        },
        __wbg_set_bytes_per_row_67d76029359a8ec9: function(arg0, arg1) {
            arg0.bytesPerRow = arg1 >>> 0;
        },
        __wbg_set_clear_value_3b9472c33820a30a: function(arg0, arg1) {
            arg0.clearValue = arg1;
        },
        __wbg_set_code_69c39c799e532923: function(arg0, arg1, arg2) {
            arg0.code = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_color_attachments_aa2972d99a7a043b: function(arg0, arg1) {
            arg0.colorAttachments = arg1;
        },
        __wbg_set_color_ec3dbb6a0abbc748: function(arg0, arg1) {
            arg0.color = arg1;
        },
        __wbg_set_compare_0f289cffb42ce222: function(arg0, arg1) {
            arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
        },
        __wbg_set_compare_6c23563e9fe4467a: function(arg0, arg1) {
            arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
        },
        __wbg_set_compute_f97d6575a265d763: function(arg0, arg1) {
            arg0.compute = arg1;
        },
        __wbg_set_count_6d31a36ca2b74db7: function(arg0, arg1) {
            arg0.count = arg1 >>> 0;
        },
        __wbg_set_cull_mode_3bc327ef1b69f991: function(arg0, arg1) {
            arg0.cullMode = __wbindgen_enum_GpuCullMode[arg1];
        },
        __wbg_set_depth_bias_a3b7824517a07433: function(arg0, arg1) {
            arg0.depthBias = arg1;
        },
        __wbg_set_depth_bias_clamp_e5261b8d0f54bf33: function(arg0, arg1) {
            arg0.depthBiasClamp = arg1;
        },
        __wbg_set_depth_bias_slope_scale_6eadb7159b82e2b4: function(arg0, arg1) {
            arg0.depthBiasSlopeScale = arg1;
        },
        __wbg_set_depth_clear_value_7bfa8b17e3eae620: function(arg0, arg1) {
            arg0.depthClearValue = arg1;
        },
        __wbg_set_depth_compare_68e9bd8ed39b7c0b: function(arg0, arg1) {
            arg0.depthCompare = __wbindgen_enum_GpuCompareFunction[arg1];
        },
        __wbg_set_depth_fail_op_c50b0f17c262da84: function(arg0, arg1) {
            arg0.depthFailOp = __wbindgen_enum_GpuStencilOperation[arg1];
        },
        __wbg_set_depth_load_op_fe8e07859db7e8b0: function(arg0, arg1) {
            arg0.depthLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
        },
        __wbg_set_depth_or_array_layers_02463a1f8422d4d3: function(arg0, arg1) {
            arg0.depthOrArrayLayers = arg1 >>> 0;
        },
        __wbg_set_depth_read_only_493c3f992b2a9dfc: function(arg0, arg1) {
            arg0.depthReadOnly = arg1 !== 0;
        },
        __wbg_set_depth_stencil_2f1ffdbf24b1311c: function(arg0, arg1) {
            arg0.depthStencil = arg1;
        },
        __wbg_set_depth_stencil_attachment_2947dfbe87aae603: function(arg0, arg1) {
            arg0.depthStencilAttachment = arg1;
        },
        __wbg_set_depth_store_op_dbd739346af02929: function(arg0, arg1) {
            arg0.depthStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
        },
        __wbg_set_depth_write_enabled_f7554874b8f7d9a7: function(arg0, arg1) {
            arg0.depthWriteEnabled = arg1 !== 0;
        },
        __wbg_set_dimension_3ae4859a4a8e04bc: function(arg0, arg1) {
            arg0.dimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_dimension_c217bc654fc326b7: function(arg0, arg1) {
            arg0.dimension = __wbindgen_enum_GpuTextureDimension[arg1];
        },
        __wbg_set_dst_factor_3af589af0af16efc: function(arg0, arg1) {
            arg0.dstFactor = __wbindgen_enum_GpuBlendFactor[arg1];
        },
        __wbg_set_end_of_pass_write_index_410f57f5540a2afe: function(arg0, arg1) {
            arg0.endOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_end_of_pass_write_index_56d0bb52b20a0e7d: function(arg0, arg1) {
            arg0.endOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_entries_d2014a4f54641722: function(arg0, arg1) {
            arg0.entries = arg1;
        },
        __wbg_set_entries_d91a9b1436fbb388: function(arg0, arg1) {
            arg0.entries = arg1;
        },
        __wbg_set_entry_point_0d62a51b6b675d0c: function(arg0, arg1, arg2) {
            arg0.entryPoint = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_entry_point_49ae6d9963a27b8b: function(arg0, arg1, arg2) {
            arg0.entryPoint = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_entry_point_e4bcd2023fbb6db1: function(arg0, arg1, arg2) {
            arg0.entryPoint = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_fail_op_6106c55058600ccb: function(arg0, arg1) {
            arg0.failOp = __wbindgen_enum_GpuStencilOperation[arg1];
        },
        __wbg_set_format_05b543a2867fdbde: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_28959d4a7522c734: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_490362df2c20a69d: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuVertexFormat[arg1];
        },
        __wbg_set_format_7b5cb297281d1fdc: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_90db13c1c8799b53: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_ad3c3674ad8619b7: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_fragment_31dc6a45db474d4d: function(arg0, arg1) {
            arg0.fragment = arg1;
        },
        __wbg_set_front_face_b9379f98dffe0c7d: function(arg0, arg1) {
            arg0.frontFace = __wbindgen_enum_GpuFrontFace[arg1];
        },
        __wbg_set_g_1806df57c5d201d9: function(arg0, arg1) {
            arg0.g = arg1;
        },
        __wbg_set_has_dynamic_offset_3657df19b559577c: function(arg0, arg1) {
            arg0.hasDynamicOffset = arg1 !== 0;
        },
        __wbg_set_height_ceea4ce068cbb9ca: function(arg0, arg1) {
            arg0.height = arg1 >>> 0;
        },
        __wbg_set_label_0a9a4d61dfdf3e80: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_10e85c4e48730935: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_1d34d2376b338b60: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_2a1d01ab7f7e2860: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_421c160f3d6ebb4d: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_4569ba2a4542baca: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_68b5082299f75233: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_7bf11725e0622568: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_7ccb4dede6804965: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_7e3b8ac6d12a8c32: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_bc2558ad60e40cf9: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_c03a1c694571dc59: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_ce19ebee735725f1: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_dcad96a9f2bc7f93: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_f6f4dcda40f4dfee: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_layout_599df6b3272c69ee: function(arg0, arg1) {
            arg0.layout = arg1;
        },
        __wbg_set_layout_8017f51f5255bbae: function(arg0, arg1) {
            arg0.layout = arg1;
        },
        __wbg_set_layout_f66970b650469b4b: function(arg0, arg1) {
            arg0.layout = arg1;
        },
        __wbg_set_load_op_8347acb8dd4fccbb: function(arg0, arg1) {
            arg0.loadOp = __wbindgen_enum_GpuLoadOp[arg1];
        },
        __wbg_set_lod_max_clamp_c68d124ede8ac9e6: function(arg0, arg1) {
            arg0.lodMaxClamp = arg1;
        },
        __wbg_set_lod_min_clamp_0232942734b28c1f: function(arg0, arg1) {
            arg0.lodMinClamp = arg1;
        },
        __wbg_set_mag_filter_e58b95d8c20154c8: function(arg0, arg1) {
            arg0.magFilter = __wbindgen_enum_GpuFilterMode[arg1];
        },
        __wbg_set_mapped_at_creation_5fdb1cbadeed20b3: function(arg0, arg1) {
            arg0.mappedAtCreation = arg1 !== 0;
        },
        __wbg_set_mask_9466fe52b3c19f0a: function(arg0, arg1) {
            arg0.mask = arg1 >>> 0;
        },
        __wbg_set_max_anisotropy_8a3d8e4e0b2fc1b2: function(arg0, arg1) {
            arg0.maxAnisotropy = arg1;
        },
        __wbg_set_min_binding_size_aa986a4eec70e3b0: function(arg0, arg1) {
            arg0.minBindingSize = arg1;
        },
        __wbg_set_min_filter_7b8b06259e5dc5d6: function(arg0, arg1) {
            arg0.minFilter = __wbindgen_enum_GpuFilterMode[arg1];
        },
        __wbg_set_mip_level_338c64e8503629af: function(arg0, arg1) {
            arg0.mipLevel = arg1 >>> 0;
        },
        __wbg_set_mip_level_count_252aa2999b0bdae8: function(arg0, arg1) {
            arg0.mipLevelCount = arg1 >>> 0;
        },
        __wbg_set_mip_level_count_3b2bf60bbda3283f: function(arg0, arg1) {
            arg0.mipLevelCount = arg1 >>> 0;
        },
        __wbg_set_mipmap_filter_2d1d2439069d12ea: function(arg0, arg1) {
            arg0.mipmapFilter = __wbindgen_enum_GpuMipmapFilterMode[arg1];
        },
        __wbg_set_module_84b64233eb3a0f99: function(arg0, arg1) {
            arg0.module = arg1;
        },
        __wbg_set_module_df6e7429f29dbdfa: function(arg0, arg1) {
            arg0.module = arg1;
        },
        __wbg_set_module_eca22920d6a055d5: function(arg0, arg1) {
            arg0.module = arg1;
        },
        __wbg_set_multisample_17a25fbd6feda468: function(arg0, arg1) {
            arg0.multisample = arg1;
        },
        __wbg_set_multisampled_a0df5104a622eb0b: function(arg0, arg1) {
            arg0.multisampled = arg1 !== 0;
        },
        __wbg_set_offset_1306bdfce2131635: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_offset_408e60664f02f4f6: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_offset_df50651035ff7c66: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_offset_eb294bf84ee7f4a1: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_onuncapturederror_ffe0ba49584d2af2: function(arg0, arg1) {
            arg0.onuncapturederror = arg1;
        },
        __wbg_set_operation_724373a300d8f06b: function(arg0, arg1) {
            arg0.operation = __wbindgen_enum_GpuBlendOperation[arg1];
        },
        __wbg_set_origin_11f09ffc2ed2f8c5: function(arg0, arg1) {
            arg0.origin = arg1;
        },
        __wbg_set_pass_op_c14e0b30b602fc37: function(arg0, arg1) {
            arg0.passOp = __wbindgen_enum_GpuStencilOperation[arg1];
        },
        __wbg_set_power_preference_70279965da989257: function(arg0, arg1) {
            arg0.powerPreference = __wbindgen_enum_GpuPowerPreference[arg1];
        },
        __wbg_set_primitive_818e10519952d1bc: function(arg0, arg1) {
            arg0.primitive = arg1;
        },
        __wbg_set_query_set_0195509203cc45e8: function(arg0, arg1) {
            arg0.querySet = arg1;
        },
        __wbg_set_query_set_684ecb980d5379d0: function(arg0, arg1) {
            arg0.querySet = arg1;
        },
        __wbg_set_r_f2437e24af0a171c: function(arg0, arg1) {
            arg0.r = arg1;
        },
        __wbg_set_required_features_09dba474b33694db: function(arg0, arg1) {
            arg0.requiredFeatures = arg1;
        },
        __wbg_set_resolve_target_c7f07fedf8b7c92c: function(arg0, arg1) {
            arg0.resolveTarget = arg1;
        },
        __wbg_set_resource_33c12f4a3726060e: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_rows_per_image_3626ff7c02d878ab: function(arg0, arg1) {
            arg0.rowsPerImage = arg1 >>> 0;
        },
        __wbg_set_rows_per_image_737e89fb8d6cc876: function(arg0, arg1) {
            arg0.rowsPerImage = arg1 >>> 0;
        },
        __wbg_set_sample_count_f05e665d70be63da: function(arg0, arg1) {
            arg0.sampleCount = arg1 >>> 0;
        },
        __wbg_set_sample_type_ea9010952f4be08e: function(arg0, arg1) {
            arg0.sampleType = __wbindgen_enum_GpuTextureSampleType[arg1];
        },
        __wbg_set_sampler_28d2867fae1fb540: function(arg0, arg1) {
            arg0.sampler = arg1;
        },
        __wbg_set_shader_location_cd75a3b23ba192f6: function(arg0, arg1) {
            arg0.shaderLocation = arg1 >>> 0;
        },
        __wbg_set_size_2d86b4770e10a777: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_size_3270bcf59751be75: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_size_707bdf3588c2b80c: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_src_factor_5e9b73a667f39881: function(arg0, arg1) {
            arg0.srcFactor = __wbindgen_enum_GpuBlendFactor[arg1];
        },
        __wbg_set_stencil_back_7b37423d873e5f9b: function(arg0, arg1) {
            arg0.stencilBack = arg1;
        },
        __wbg_set_stencil_clear_value_03626e8d5adee1dd: function(arg0, arg1) {
            arg0.stencilClearValue = arg1 >>> 0;
        },
        __wbg_set_stencil_front_ffb467c2728d3838: function(arg0, arg1) {
            arg0.stencilFront = arg1;
        },
        __wbg_set_stencil_load_op_89d80056866b26aa: function(arg0, arg1) {
            arg0.stencilLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
        },
        __wbg_set_stencil_read_mask_2a37b85cb98780a8: function(arg0, arg1) {
            arg0.stencilReadMask = arg1 >>> 0;
        },
        __wbg_set_stencil_read_only_73df5870bfad7c16: function(arg0, arg1) {
            arg0.stencilReadOnly = arg1 !== 0;
        },
        __wbg_set_stencil_store_op_80ecc6fc06a360a9: function(arg0, arg1) {
            arg0.stencilStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
        },
        __wbg_set_stencil_write_mask_cad5c9be3cf235a1: function(arg0, arg1) {
            arg0.stencilWriteMask = arg1 >>> 0;
        },
        __wbg_set_step_mode_8b32bd9d15144f9c: function(arg0, arg1) {
            arg0.stepMode = __wbindgen_enum_GpuVertexStepMode[arg1];
        },
        __wbg_set_storage_texture_5c5eca51b116e4b2: function(arg0, arg1) {
            arg0.storageTexture = arg1;
        },
        __wbg_set_store_op_da8fc417efcc330a: function(arg0, arg1) {
            arg0.storeOp = __wbindgen_enum_GpuStoreOp[arg1];
        },
        __wbg_set_strip_index_format_55467bed4e733ef8: function(arg0, arg1) {
            arg0.stripIndexFormat = __wbindgen_enum_GpuIndexFormat[arg1];
        },
        __wbg_set_targets_9ded26466d5aeb9b: function(arg0, arg1) {
            arg0.targets = arg1;
        },
        __wbg_set_texture_87dfb029a19e7ebc: function(arg0, arg1) {
            arg0.texture = arg1;
        },
        __wbg_set_texture_970682a06636f9c3: function(arg0, arg1) {
            arg0.texture = arg1;
        },
        __wbg_set_timestamp_writes_21d40019bbf306e2: function(arg0, arg1) {
            arg0.timestampWrites = arg1;
        },
        __wbg_set_timestamp_writes_7b04510832d203f4: function(arg0, arg1) {
            arg0.timestampWrites = arg1;
        },
        __wbg_set_topology_d1b28437e5ca62db: function(arg0, arg1) {
            arg0.topology = __wbindgen_enum_GpuPrimitiveTopology[arg1];
        },
        __wbg_set_type_6873e58fd5c5ee67: function(arg0, arg1) {
            arg0.type = __wbindgen_enum_GpuBufferBindingType[arg1];
        },
        __wbg_set_type_b3caf82952a90996: function(arg0, arg1) {
            arg0.type = __wbindgen_enum_GpuSamplerBindingType[arg1];
        },
        __wbg_set_usage_110cc6d227d0d464: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_usage_3cc9237fdeec69eb: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_usage_5d7364016bf66d8b: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_vertex_5334c720a43620cb: function(arg0, arg1) {
            arg0.vertex = arg1;
        },
        __wbg_set_view_0ffecc09268503b7: function(arg0, arg1) {
            arg0.view = arg1;
        },
        __wbg_set_view_ae1e4e629afb312e: function(arg0, arg1) {
            arg0.view = arg1;
        },
        __wbg_set_view_dimension_ac392395a427a063: function(arg0, arg1) {
            arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_view_dimension_c526afea63003f06: function(arg0, arg1) {
            arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_view_formats_1dd55f85d65d8e34: function(arg0, arg1) {
            arg0.viewFormats = arg1;
        },
        __wbg_set_visibility_16c22838fac9903b: function(arg0, arg1) {
            arg0.visibility = arg1 >>> 0;
        },
        __wbg_set_width_f1c1506765506cb9: function(arg0, arg1) {
            arg0.width = arg1 >>> 0;
        },
        __wbg_set_write_mask_a01b575d18fee9dd: function(arg0, arg1) {
            arg0.writeMask = arg1 >>> 0;
        },
        __wbg_set_x_55f68ed8361bf675: function(arg0, arg1) {
            arg0.x = arg1 >>> 0;
        },
        __wbg_set_y_04cc4b33d2d09c3c: function(arg0, arg1) {
            arg0.y = arg1 >>> 0;
        },
        __wbg_set_z_ffe9177600583527: function(arg0, arg1) {
            arg0.z = arg1 >>> 0;
        },
        __wbg_static_accessor_GLOBAL_THIS_003ee833af9699fc: function() {
            const ret = typeof globalThis === 'undefined' ? undefined : globalThis;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_GLOBAL_e4293fb22cbe77da: function() {
            const ret = typeof global === 'undefined' ? undefined : global;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_SELF_53bb20457401453d: function() {
            const ret = typeof self === 'undefined' ? undefined : self;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_WINDOW_b5e0810bfecb7feb: function() {
            const ret = typeof window === 'undefined' ? undefined : window;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_submit_a0eef27ac882fdbc: function(arg0, arg1) {
            arg0.submit(arg1);
        },
        __wbg_then_656f253a5dd7d8ea: function(arg0, arg1, arg2) {
            const ret = arg0.then(arg1, arg2);
            return ret;
        },
        __wbg_then_7ede85da03ac5cd0: function(arg0, arg1, arg2) {
            const ret = arg0.then(arg1, arg2);
            return ret;
        },
        __wbg_then_e3f7f2d365708be8: function(arg0, arg1) {
            const ret = arg0.then(arg1);
            return ret;
        },
        __wbg_unmap_86f345d7fc3ecd10: function(arg0) {
            arg0.unmap();
        },
        __wbg_valueOf_2ad4a09774ac959e: function(arg0) {
            const ret = arg0.valueOf();
            return ret;
        },
        __wbg_writeBuffer_e2581ce883f3801a: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.writeBuffer(arg1, arg2, arg3, arg4, arg5);
        }, arguments); },
        __wbg_writeTexture_87ec0e2978b3bc63: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
            arg0.writeTexture(arg1, arg2, arg3, arg4);
        }, arguments); },
        __wbindgen_generic_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 811, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, __wasm_bindgen_func_elem_3576);
            return ret;
        },
        __wbindgen_generic_0000000000000002: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 857, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, __wasm_bindgen_func_elem_4891);
            return ret;
        },
        __wbindgen_generic_0000000000000003: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUUncapturedErrorEvent")], shim_idx: 811, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, __wasm_bindgen_func_elem_3576_155);
            return ret;
        },
        __wbindgen_generic_0000000000000004: function(arg0) {
            // Cast intrinsic for `F64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000005: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(U8)) -> NamedExternref("Uint8Array")`.
            const ret = getArrayU8FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_0000000000000006: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_0000000000000007: function(arg0, arg1) {
            var v0 = getArrayU8FromWasm0(arg0, arg1).slice();
            wasm.__wbindgen_export3(arg0, arg1 * 1, 1);
            // Cast intrinsic for `Vector(U8) -> Externref`.
            const ret = v0;
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./hipparchia_wasm_bg.js": import0,
    };
}

function __wasm_bindgen_func_elem_3576(arg0, arg1, arg2) {
    wasm.__wasm_bindgen_func_elem_3576(arg0, arg1, arg2);
}

function __wasm_bindgen_func_elem_3576_155(arg0, arg1, arg2) {
    wasm.__wasm_bindgen_func_elem_3576_155(arg0, arg1, arg2);
}

function __wasm_bindgen_func_elem_4869(arg0, arg1, arg2, arg3) {
    wasm.__wasm_bindgen_func_elem_4869(arg0, arg1, arg2, arg3);
}

function __wasm_bindgen_func_elem_4891(arg0, arg1, arg2) {
    try {
        const retptr = wasm.__wbindgen_add_to_stack_pointer(-16) >>> 0;
        wasm.__wasm_bindgen_func_elem_4891(retptr, arg0, arg1, arg2);
        var r0 = getDataViewMemory0().getInt32(retptr + 4 * 0, true);
        var r1 = getDataViewMemory0().getInt32(retptr + 4 * 1, true);
        if (r1) {
            throw takeFromExternrefTable0(r0);
        }
    } finally {
        wasm.__wbindgen_add_to_stack_pointer(16);
    }
}


const __wbindgen_enum_GpuAddressMode = ["clamp-to-edge", "repeat", "mirror-repeat"];


const __wbindgen_enum_GpuBlendFactor = ["zero", "one", "src", "one-minus-src", "src-alpha", "one-minus-src-alpha", "dst", "one-minus-dst", "dst-alpha", "one-minus-dst-alpha", "src-alpha-saturated", "constant", "one-minus-constant", "src1", "one-minus-src1", "src1-alpha", "one-minus-src1-alpha"];


const __wbindgen_enum_GpuBlendOperation = ["add", "subtract", "reverse-subtract", "min", "max"];


const __wbindgen_enum_GpuBufferBindingType = ["uniform", "storage", "read-only-storage"];


const __wbindgen_enum_GpuCompareFunction = ["never", "less", "equal", "less-equal", "greater", "not-equal", "greater-equal", "always"];


const __wbindgen_enum_GpuCullMode = ["none", "front", "back"];


const __wbindgen_enum_GpuFilterMode = ["nearest", "linear"];


const __wbindgen_enum_GpuFrontFace = ["ccw", "cw"];


const __wbindgen_enum_GpuIndexFormat = ["uint16", "uint32"];


const __wbindgen_enum_GpuLoadOp = ["load", "clear"];


const __wbindgen_enum_GpuMipmapFilterMode = ["nearest", "linear"];


const __wbindgen_enum_GpuPowerPreference = ["low-power", "high-performance"];


const __wbindgen_enum_GpuPrimitiveTopology = ["point-list", "line-list", "line-strip", "triangle-list", "triangle-strip"];


const __wbindgen_enum_GpuSamplerBindingType = ["filtering", "non-filtering", "comparison"];


const __wbindgen_enum_GpuStencilOperation = ["keep", "zero", "replace", "invert", "increment-clamp", "decrement-clamp", "increment-wrap", "decrement-wrap"];


const __wbindgen_enum_GpuStorageTextureAccess = ["write-only", "read-only", "read-write"];


const __wbindgen_enum_GpuStoreOp = ["store", "discard"];


const __wbindgen_enum_GpuTextureAspect = ["all", "stencil-only", "depth-only"];


const __wbindgen_enum_GpuTextureDimension = ["1d", "2d", "3d"];


const __wbindgen_enum_GpuTextureFormat = ["r8unorm", "r8snorm", "r8uint", "r8sint", "r16uint", "r16sint", "r16float", "rg8unorm", "rg8snorm", "rg8uint", "rg8sint", "r32uint", "r32sint", "r32float", "rg16uint", "rg16sint", "rg16float", "rgba8unorm", "rgba8unorm-srgb", "rgba8snorm", "rgba8uint", "rgba8sint", "bgra8unorm", "bgra8unorm-srgb", "rgb9e5ufloat", "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat", "rg32uint", "rg32sint", "rg32float", "rgba16uint", "rgba16sint", "rgba16float", "rgba32uint", "rgba32sint", "rgba32float", "stencil8", "depth16unorm", "depth24plus", "depth24plus-stencil8", "depth32float", "depth32float-stencil8", "bc1-rgba-unorm", "bc1-rgba-unorm-srgb", "bc2-rgba-unorm", "bc2-rgba-unorm-srgb", "bc3-rgba-unorm", "bc3-rgba-unorm-srgb", "bc4-r-unorm", "bc4-r-snorm", "bc5-rg-unorm", "bc5-rg-snorm", "bc6h-rgb-ufloat", "bc6h-rgb-float", "bc7-rgba-unorm", "bc7-rgba-unorm-srgb", "etc2-rgb8unorm", "etc2-rgb8unorm-srgb", "etc2-rgb8a1unorm", "etc2-rgb8a1unorm-srgb", "etc2-rgba8unorm", "etc2-rgba8unorm-srgb", "eac-r11unorm", "eac-r11snorm", "eac-rg11unorm", "eac-rg11snorm", "astc-4x4-unorm", "astc-4x4-unorm-srgb", "astc-5x4-unorm", "astc-5x4-unorm-srgb", "astc-5x5-unorm", "astc-5x5-unorm-srgb", "astc-6x5-unorm", "astc-6x5-unorm-srgb", "astc-6x6-unorm", "astc-6x6-unorm-srgb", "astc-8x5-unorm", "astc-8x5-unorm-srgb", "astc-8x6-unorm", "astc-8x6-unorm-srgb", "astc-8x8-unorm", "astc-8x8-unorm-srgb", "astc-10x5-unorm", "astc-10x5-unorm-srgb", "astc-10x6-unorm", "astc-10x6-unorm-srgb", "astc-10x8-unorm", "astc-10x8-unorm-srgb", "astc-10x10-unorm", "astc-10x10-unorm-srgb", "astc-12x10-unorm", "astc-12x10-unorm-srgb", "astc-12x12-unorm", "astc-12x12-unorm-srgb"];


const __wbindgen_enum_GpuTextureSampleType = ["float", "unfilterable-float", "depth", "sint", "uint"];


const __wbindgen_enum_GpuTextureViewDimension = ["1d", "2d", "2d-array", "cube", "cube-array", "3d"];


const __wbindgen_enum_GpuVertexFormat = ["uint8", "uint8x2", "uint8x4", "sint8", "sint8x2", "sint8x4", "unorm8", "unorm8x2", "unorm8x4", "snorm8", "snorm8x2", "snorm8x4", "uint16", "uint16x2", "uint16x4", "sint16", "sint16x2", "sint16x4", "unorm16", "unorm16x2", "unorm16x4", "snorm16", "snorm16x2", "snorm16x4", "float16", "float16x2", "float16x4", "float32", "float32x2", "float32x3", "float32x4", "uint32", "uint32x2", "uint32x3", "uint32x4", "sint32", "sint32x2", "sint32x3", "sint32x4", "unorm10-10-10-2", "unorm8x4-bgra"];


const __wbindgen_enum_GpuVertexStepMode = ["vertex", "instance"];
const GifOptimizeSessionFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_gifoptimizesession_free(ptr, 1));
const GifRecorderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_gifrecorder_free(ptr, 1));
const GifTargetSizeResultFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_giftargetsizeresult_free(ptr, 1));
const HipparchiaCoreFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_hipparchiacore_free(ptr, 1));
const WgslValidationErrorFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wgslvalidationerror_free(ptr, 1));

function addToExternrefTable0(obj) {
    const idx = wasm.__wbindgen_export5();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
}

const CLOSURE_DTORS = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(state => wasm.__wbindgen_export6(state.a, state.b));

function debugString(val) {
    switch (typeof val) {
        // primitive types
        case 'number':
        case 'boolean':
        case 'undefined':
        return `${val}`;
        case 'string':
        return JSON.stringify(val);
        case 'bigint':
        return `${val}n`;
        case 'symbol':
        return val.description !== undefined
            ? `Symbol(${val.description})`
            : 'Symbol';
        case 'function':
        return typeof val.name === 'string' && val.name !== ''
            ? `Function(${val.name})`
            : 'Function';
        case 'object': {
            if (val === null) {
                return 'null';
            }
            // objects
            if (Array.isArray(val)) {
                return '[' + Array.from(val, debugString).join(', ') + ']';
            }
            // errors
            if (val instanceof Error) {
                return `${val.name}: ${val.message}\n${val.stack}`;
            }

            const toStringOutput = toString.call(val);
            // Test for built-in
            const className = /\[object ([^\]]+)\]/.exec(toStringOutput)?.[1];

            // Failed to match the standard '[object ClassName]'
            if (className === undefined) {
                return toStringOutput;
            }
            if (className === 'Object') {
                // we're a user defined class or Object
                // JSON.stringify avoids problems with cycles, and is generally much
                // easier than looping through ownProperties of `val`.
                try {
                    return 'Object(' + JSON.stringify(val) + ')';
                } catch (_) {
                    return 'Object';
                }
            }
            // TODO we could test for more things here, like `Set`s and `Map`s.
            return className;
        }
        // Per MDN: 'This list of values is exhaustive.'
        // https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/typeof#description
    }
}

function getArrayJsValueFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    const mem = getDataViewMemory0();
    const result = [];
    for (let i = ptr; i < ptr + 4 * len; i += 4) {
        result.push(wasm.__wbindgen_externrefs.get(mem.getUint32(i, true)));
    }
    wasm.__wbindgen_export8(ptr, len);
    return result;
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        const idx = addToExternrefTable0(e);
        wasm.__wbindgen_export4(idx);
    }
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function makeMutClosure(arg0, arg1, f) {
    const state = { a: arg0, b: arg1, cnt: 1 };
    const real = (...args) => {

        // First up with a closure we increment the internal reference
        // count. This ensures that the Rust closure environment won't
        // be deallocated while we're invoking it.
        state.cnt++;
        const a = state.a;
        state.a = 0;
        try {
            return f(a, state.b, ...args);
        } finally {
            state.a = a;
            real._wbg_cb_unref();
        }
    };
    real._wbg_cb_unref = () => {
        if (--state.cnt === 0) {
            wasm.__wbindgen_export6(state.a, state.b);
            state.a = 0;
            CLOSURE_DTORS.unregister(state);
        }
    };
    CLOSURE_DTORS.register(real, state, state);
    return real;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__wbindgen_export7(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('hipparchia_wasm_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
