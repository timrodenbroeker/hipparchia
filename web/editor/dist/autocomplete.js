// Non-AI static API + WGSL autocomplete, doc lookup, and live `naga` WGSL
// shader validation helpers for the Hipparchia Web Editor.
// Mirrors `crates/hipparchia-editor/src/autocomplete.rs` with zero external deps.
import { RUST_ITEMS, RUST_METHOD_ITEMS, RUST_PATH_ITEMS, WGSL_ITEMS, WGSL_UNIFORMS, } from "./completion_catalogue.js";
const MAX_COMPLETION_ITEMS = 40;
export function kindBadge(kind) {
    switch (kind) {
        case "fn":
            return "fn";
        case "method":
            return "meth";
        case "enum":
            return "enum";
        case "variant":
            return "var";
        case "struct":
            return "struct";
        case "trait":
            return "trait";
        case "type":
            return "type";
        case "macro":
            return "macro";
        case "const":
            return "const";
        case "keyword":
            return "kw";
        case "field":
            return "field";
        case "var":
            return "let";
        case "uniform":
            return "unif";
        case "wgsl_fn":
            return "wgsl";
        case "wgsl_builtin":
            return "std";
        case "wgsl_type":
            return "type";
        case "snippet":
            return "snip";
    }
}
function fromStatic(s) {
    return {
        label: s.label,
        insert: s.insert,
        kind: s.kind,
        signature: s.signature,
        doc: s.doc,
        details: s.details || s.doc,
        category: s.category,
    };
}
function isAsciiWhitespace(ch) {
    return ch === 32 || ch === 9 || ch === 10 || ch === 13 || ch === 12;
}
function isAsciiDigit(ch) {
    return ch >= 48 && ch <= 57;
}
function isAsciiAlpha(ch) {
    return (ch >= 65 && ch <= 90) || (ch >= 97 && ch <= 122);
}
function isAsciiAlnumOrUnderscore(ch) {
    return isAsciiAlpha(ch) || isAsciiDigit(ch) || ch === 95;
}
function matchRawOpenAt(source, pos) {
    const len = source.length;
    let rIdx = -1;
    if (pos < len && source.charCodeAt(pos) === 114 /* 'r' */) {
        rIdx = pos;
    }
    else if (pos + 1 < len &&
        (source.charCodeAt(pos) === 98 /* 'b' */ || source.charCodeAt(pos) === 99 /* 'c' */) &&
        source.charCodeAt(pos + 1) === 114 /* 'r' */) {
        rIdx = pos + 1;
    }
    else {
        return null;
    }
    let j = rIdx + 1;
    let hashes = 0;
    while (j < len && source.charCodeAt(j) === 35 /* '#' */) {
        hashes += 1;
        j += 1;
    }
    if (j < len && source.charCodeAt(j) === 34 /* '"' */) {
        return { openEnd: j + 1, hashes };
    }
    return null;
}
function unescapeRustString(raw) {
    let out = "";
    for (let i = 0; i < raw.length; i++) {
        if (raw[i] === "\\" && i + 1 < raw.length) {
            const next = raw[++i];
            if (next === "n")
                out += "\n";
            else if (next === "r")
                out += "\r";
            else if (next === "t")
                out += "\t";
            else if (next === "\\")
                out += "\\";
            else if (next === '"')
                out += '"';
            else
                out += `\\${next}`;
        }
        else {
            out += raw[i];
        }
    }
    return out;
}
function extractStringLiteralContents(source, tokStart, tokEnd) {
    const slice = source.slice(tokStart, tokEnd);
    const rawOpen = matchRawOpenAt(slice, 0);
    if (rawOpen !== null) {
        const contentStart = tokStart + rawOpen.openEnd;
        const closeLen = 1 + rawOpen.hashes;
        let hasClose = slice.length >= rawOpen.openEnd + closeLen && slice.charCodeAt(slice.length - closeLen) === 34;
        if (hasClose) {
            for (let h = 0; h < rawOpen.hashes; h++) {
                if (slice.charCodeAt(slice.length - 1 - h) !== 35) {
                    hasClose = false;
                    break;
                }
            }
        }
        const contentEnd = hasClose ? tokEnd - closeLen : tokEnd;
        return {
            contentStart,
            contentEnd,
            isRaw: true,
            text: source.slice(contentStart, contentEnd),
        };
    }
    if (slice.startsWith('"')) {
        const contentStart = tokStart + 1;
        const contentEnd = slice.length >= 2 && slice.endsWith('"') ? tokEnd - 1 : tokEnd;
        return {
            contentStart,
            contentEnd,
            isRaw: false,
            text: unescapeRustString(source.slice(contentStart, contentEnd)),
        };
    }
    return null;
}
function isSimpleIdent(s) {
    return /^[A-Za-z_][A-Za-z0-9_]*$/.test(s);
}
function stripBalancedParens(s) {
    if (!s.startsWith("(") || !s.endsWith(")"))
        return null;
    let depth = 0;
    for (let i = 0; i < s.length; i++) {
        const ch = s[i];
        if (ch === "(")
            depth += 1;
        else if (ch === ")") {
            depth -= 1;
            if (depth === 0 && i + 1 < s.length)
                return null;
        }
    }
    return depth === 0 ? s.slice(1, -1) : null;
}
function stripExprWrappers(expr) {
    let trimmed = expr.trim().replace(/,\s*$/, "").trim();
    for (let pass = 0; pass < 8; pass++) {
        const prev = trimmed;
        if (trimmed.startsWith("&")) {
            trimmed = trimmed.slice(1).trimStart();
            if (/^mut(?:\s|\()/.test(trimmed)) {
                trimmed = trimmed.slice(3).trimStart();
            }
        }
        else if (trimmed.startsWith("*")) {
            trimmed = trimmed.slice(1).trimStart();
        }
        else if (trimmed.startsWith("(") && trimmed.endsWith(")")) {
            const inner = stripBalancedParens(trimmed);
            if (inner !== null)
                trimmed = inner.trim();
        }
        else if (trimmed.startsWith("UniformValue::from")) {
            const inner = stripBalancedParens(trimmed.slice("UniformValue::from".length).trim());
            if (inner !== null)
                trimmed = inner.trim();
        }
        if (trimmed === prev)
            break;
    }
    return trimmed;
}
function rustTypeToWgslUniformType(ty) {
    const clean = ty
        .trim()
        .replace(/^&+/, "")
        .trim()
        .replace(/^mut\s+/, "")
        .trim();
    if (!clean)
        return null;
    if (clean.startsWith("[") && clean.endsWith("]")) {
        const compact = clean.replace(/\s+/g, "");
        if (compact === "[f32;2]")
            return "vec2f";
        if (compact === "[f32;3]")
            return "vec3f";
        if (compact === "[f32;4]")
            return "vec4f";
        return null;
    }
    const segs = clean.split("::");
    const base = segs[segs.length - 1].trim();
    switch (base) {
        case "Texture":
            return "texture_2d<f32>";
        case "Float2":
        case "Vec2":
            return "vec2f";
        case "Float3":
        case "Vec3":
            return "vec3f";
        case "Float4":
        case "Vec4":
            return "vec4f";
        case "Matrix2":
        case "Float2x2":
            return "mat2x2f";
        case "Matrix3":
        case "Float3x3":
            return "mat3x3f";
        case "Matrix4":
        case "Float4x4":
            return "mat4x4f";
        case "f32":
        case "Float":
            return "f32";
        default:
            return null;
    }
}
function rustBufferElemToWgsl(ty) {
    const mapped = rustTypeToWgslUniformType(ty);
    if (mapped === null || mapped === "texture_2d<f32>")
        return null;
    return mapped;
}
function extractTurbofishType(expr, prefix) {
    const pos = expr.indexOf(prefix);
    if (pos === -1)
        return null;
    const rest = expr.slice(pos + prefix.length).trimStart();
    if (!rest.startsWith("::<"))
        return null;
    const inner = rest.slice(3);
    let depth = 1;
    for (let i = 0; i < inner.length; i++) {
        if (inner[i] === "<")
            depth += 1;
        else if (inner[i] === ">") {
            depth -= 1;
            if (depth === 0)
                return inner.slice(0, i).trim();
        }
    }
    return null;
}
function inferBufferConstructorElemType(rhs, locals) {
    let trimmed = stripExprWrappers(rhs);
    if (trimmed.endsWith(".clone()")) {
        trimmed = trimmed.slice(0, -".clone()".length).trimEnd();
    }
    if (!trimmed.includes("Buffer::"))
        return null;
    const tf = extractTurbofishType(trimmed, "Buffer::new") ??
        extractTurbofishType(trimmed, "Buffer::from_slice");
    if (tf !== null) {
        const mapped = rustBufferElemToWgsl(tf);
        if (mapped !== null)
            return mapped;
    }
    const fsIdx = trimmed.indexOf("Buffer::from_slice");
    if (fsIdx !== -1) {
        const rest = trimmed.slice(fsIdx + "Buffer::from_slice".length);
        const open = rest.indexOf("(");
        if (open !== -1) {
            const args = rest.slice(open + 1).trim().replace(/\)\s*$/, "").trim();
            const markers = [
                ["Matrix4::", "mat4x4f"],
                ["Float4x4::", "mat4x4f"],
                ["Matrix3::", "mat3x3f"],
                ["Float3x3::", "mat3x3f"],
                ["Matrix2::", "mat2x2f"],
                ["Float2x2::", "mat2x2f"],
                ["Float4::", "vec4f"],
                ["Vec4::", "vec4f"],
                ["Float3::", "vec3f"],
                ["Vec3::", "vec3f"],
                ["Float2::", "vec2f"],
                ["Vec2::", "vec2f"],
                ["Float::", "f32"],
            ];
            for (const [needle, wgslTy] of markers) {
                if (args.includes(needle))
                    return wgslTy;
            }
            const argBase = stripExprWrappers(args);
            if (isSimpleIdent(argBase)) {
                const loc = locals.find((l) => l.name === argBase);
                if (loc && loc.ty) {
                    const lt = loc.ty.indexOf("<");
                    const gt = loc.ty.lastIndexOf(">");
                    let inner = null;
                    if (lt !== -1 && gt > lt)
                        inner = loc.ty.slice(lt + 1, gt);
                    else if (loc.ty.startsWith("["))
                        inner = loc.ty.slice(1).split(";")[0];
                    if (inner !== null) {
                        const mapped = rustBufferElemToWgsl(inner);
                        if (mapped !== null)
                            return mapped;
                    }
                }
            }
        }
    }
    return null;
}
function inferBufferElemWgslType(expr, locals, bufferElemTypes) {
    const inline = inferBufferConstructorElemType(expr, locals);
    if (inline !== null)
        return inline;
    let base = stripExprWrappers(expr);
    if (base.endsWith(".clone()")) {
        base = base.slice(0, -".clone()".length).trimEnd();
    }
    const normalized = base.replace(/\s+/g, "");
    const direct = bufferElemTypes.get(normalized);
    if (direct)
        return direct;
    const dotIdx = normalized.lastIndexOf(".");
    if (dotIdx !== -1) {
        const field = bufferElemTypes.get(normalized.slice(dotIdx + 1));
        if (field)
            return field;
    }
    return "f32";
}
function inferArrayLiteralWgslType(trimmed) {
    if (!trimmed.startsWith("[") || !trimmed.endsWith("]"))
        return null;
    const inner = trimmed.slice(1, -1);
    let depth = 0;
    let commas = 0;
    let semiPos = -1;
    for (let i = 0; i < inner.length; i++) {
        const ch = inner[i];
        if (ch === "(" || ch === "[" || ch === "{")
            depth += 1;
        else if (ch === ")" || ch === "]" || ch === "}")
            depth = Math.max(0, depth - 1);
        else if (ch === "," && depth === 0)
            commas += 1;
        else if (ch === ";" && depth === 0 && semiPos === -1)
            semiPos = i;
    }
    if (semiPos !== -1) {
        const count = inner.slice(semiPos + 1).trim();
        if (count === "2")
            return "vec2f";
        if (count === "3")
            return "vec3f";
        if (count === "4")
            return "vec4f";
        return null;
    }
    if (commas === 1)
        return "vec2f";
    if (commas === 2)
        return "vec3f";
    if (commas === 3)
        return "vec4f";
    return null;
}
function inferConstructorWgslType(trimmed) {
    const open = trimmed.indexOf("(");
    if (open === -1)
        return null;
    const head = trimmed.slice(0, open).trim();
    if (!head || !/^[A-Za-z0-9_:]+$/.test(head))
        return null;
    const segments = head.split("::");
    const last = segments[segments.length - 1];
    const prev = segments.length >= 2 ? segments[segments.length - 2] : null;
    if (prev === "UniformValue") {
        switch (last) {
            case "Texture":
                return "texture_2d<f32>";
            case "Mat4":
                return "mat4x4f";
            case "Mat3":
                return "mat3x3f";
            case "Mat2":
                return "mat2x2f";
            case "Vec4":
                return "vec4f";
            case "Vec3":
                return "vec3f";
            case "Vec2":
                return "vec2f";
            case "Float":
                return "f32";
            default:
                return null;
        }
    }
    if (prev !== null) {
        switch (prev) {
            case "Texture":
                return "texture_2d<f32>";
            case "Matrix4":
            case "Float4x4":
                return "mat4x4f";
            case "Matrix3":
            case "Float3x3":
                return "mat3x3f";
            case "Matrix2":
            case "Float2x2":
                return "mat2x2f";
            case "Float4":
            case "Vec4":
                return "vec4f";
            case "Float3":
            case "Vec3":
                return "vec3f";
            case "Float2":
            case "Vec2":
                return "vec2f";
            case "Float":
                return "f32";
            default:
                break;
        }
    }
    if (last === "canvas_to_texture" || last === "canvas_to_texture_new") {
        return "texture_2d<f32>";
    }
    return null;
}
function inferUniformWgslType(expr, callOffset, structs, implSpans, locals, fns) {
    const trimmed = stripExprWrappers(expr);
    const ctor = inferConstructorWgslType(trimmed);
    if (ctor !== null)
        return ctor;
    const arr = inferArrayLiteralWgslType(trimmed);
    if (arr !== null)
        return arr;
    let base = trimmed;
    let sawTextureMethod = false;
    while (true) {
        const stripped = base.trimEnd();
        if (stripped.endsWith(".clone()")) {
            base = stripped.slice(0, -".clone()".length).trimEnd();
            continue;
        }
        let matchedTex = false;
        for (const suffix of [".linear()", ".nearest()", ".repeat()", ".clamp()"]) {
            if (stripped.endsWith(suffix)) {
                base = stripped.slice(0, -suffix.length).trimEnd();
                sawTextureMethod = true;
                matchedTex = true;
                break;
            }
        }
        if (!matchedTex)
            break;
    }
    if (sawTextureMethod)
        return "texture_2d<f32>";
    const dotPos = base.lastIndexOf(".");
    if (dotPos !== -1) {
        const owner = base.slice(0, dotPos).trim();
        const field = base.slice(dotPos + 1).trim();
        if (isSimpleIdent(field)) {
            if (owner === "self") {
                let activeStruct = null;
                for (let idx = implSpans.length - 1; idx >= 0; idx--) {
                    const sp = implSpans[idx];
                    if (callOffset >= sp.start && callOffset <= sp.end) {
                        activeStruct = sp.targetStruct;
                        break;
                    }
                }
                if (activeStruct !== null) {
                    const st = structs.find((s) => s.name === activeStruct);
                    const f = st?.fields.find((ff) => ff.name === field);
                    if (f) {
                        const mapped = rustTypeToWgslUniformType(f.ty);
                        if (mapped !== null)
                            return mapped;
                    }
                }
                for (const st of structs) {
                    const f = st.fields.find((ff) => ff.name === field);
                    if (f) {
                        const mapped = rustTypeToWgslUniformType(f.ty);
                        if (mapped !== null)
                            return mapped;
                    }
                }
            }
            else if (isSimpleIdent(owner)) {
                const loc = locals.find((l) => l.name === owner);
                if (loc?.receiverKind) {
                    const st = structs.find((s) => s.name === loc.receiverKind);
                    const f = st?.fields.find((ff) => ff.name === field);
                    if (f) {
                        const mapped = rustTypeToWgslUniformType(f.ty);
                        if (mapped !== null)
                            return mapped;
                    }
                }
            }
        }
    }
    if (isSimpleIdent(base)) {
        const loc = locals.find((l) => l.name === base);
        if (loc) {
            const mapped = rustTypeToWgslUniformType(loc.ty);
            if (mapped !== null)
                return mapped;
        }
    }
    const open = base.indexOf("(");
    if (open !== -1 && base.endsWith(")")) {
        const callee = base.slice(0, open).trim();
        if (isSimpleIdent(callee)) {
            const fnInfo = fns.find((f) => f.name === callee && f.owner === null);
            const arrowIdx = fnInfo?.signature.indexOf("->") ?? -1;
            if (fnInfo && arrowIdx !== -1) {
                const mapped = rustTypeToWgslUniformType(fnInfo.signature.slice(arrowIdx + 2));
                if (mapped !== null)
                    return mapped;
            }
        }
    }
    return "f32";
}
function compactWs(s) {
    return s.trim().replace(/\s+/g, " ");
}
function classifyReceiverType(ty) {
    const clean = ty
        .trim()
        .replace(/^&+/, "")
        .trim()
        .replace(/^mut\s+/, "")
        .trim();
    if (!clean)
        return null;
    if ((clean.startsWith("List<") || clean.startsWith("Vec<")) && clean.includes("dyn Thing")) {
        return "ThingList";
    }
    if (clean.startsWith("List<") || clean.startsWith("Vec<") || clean === "List" || clean === "Vec") {
        return "List";
    }
    const segs = clean.split("::");
    const lastSeg = segs[segs.length - 1].trim();
    switch (lastSeg) {
        case "PixelShader":
            return "PixelShader";
        case "RenderShader":
            return "RenderShader";
        case "ComputeShader":
            return "ComputeShader";
        case "Buffer":
            return "Buffer";
        case "Texture":
            return "Texture";
        case "Float":
            return "Float";
        case "Float2":
        case "Vec2":
            return "Float2";
        case "Float3":
        case "Vec3":
            return "Float3";
        case "Float4":
        case "Vec4":
            return "Float4";
        case "Matrix2":
        case "Float2x2":
            return "Matrix2";
        case "Matrix3":
        case "Float3x3":
            return "Matrix3";
        case "Matrix4":
        case "Float4x4":
            return "Matrix4";
        default:
            break;
    }
    const base = lastSeg.split("<")[0].trim();
    if (/^[A-Z][A-Za-z0-9_]*$/.test(base)) {
        return base;
    }
    return null;
}
function inferRustExprType(rhs, fns) {
    const t = rhs.trim();
    if (t.startsWith("PixelShader::"))
        return "PixelShader";
    if (t.startsWith("RenderShader::"))
        return "RenderShader";
    if (t.startsWith("ComputeShader::"))
        return "ComputeShader";
    if (t.startsWith("Buffer::"))
        return "Buffer";
    if (t.startsWith("list!") || t.startsWith("Vec::") || t.startsWith("vec!"))
        return "List<_>";
    const ctor = inferConstructorWgslType(t);
    if (ctor !== null) {
        switch (ctor) {
            case "texture_2d<f32>":
                return "Texture";
            case "vec2f":
                return "Float2";
            case "vec3f":
                return "Float3";
            case "vec4f":
                return "Float4";
            case "mat2x2f":
                return "Matrix2";
            case "mat3x3f":
                return "Matrix3";
            case "mat4x4f":
                return "Matrix4";
            default:
                return "f32";
        }
    }
    const arr = inferArrayLiteralWgslType(t);
    if (arr === "vec2f")
        return "[f32; 2]";
    if (arr === "vec3f")
        return "[f32; 3]";
    if (arr === "vec4f")
        return "[f32; 4]";
    if ([".linear()", ".nearest()", ".repeat()", ".clamp()"].some((s) => t.endsWith(s))) {
        return "Texture";
    }
    const open = t.indexOf("(");
    if (open !== -1 && t.endsWith(")")) {
        const callee = t.slice(0, open).trim();
        if (isSimpleIdent(callee)) {
            const fnInfo = fns.find((f) => f.name === callee && f.owner === null);
            const arrowIdx = fnInfo?.signature.indexOf("->") ?? -1;
            if (fnInfo && arrowIdx !== -1) {
                const ret = fnInfo.signature.slice(arrowIdx + 2).trim();
                if (ret)
                    return ret;
            }
        }
    }
    return null;
}
function findMatchingBrace(toks, openIdx) {
    let depth = 0;
    for (let i = openIdx; i < toks.length; i++) {
        if (toks[i].kind === "lBrace")
            depth += 1;
        else if (toks[i].kind === "rBrace") {
            depth -= 1;
            if (depth === 0)
                return i;
        }
    }
    return Math.max(0, toks.length - 1);
}
/**
 * Single-pass scan of a Rust sketch buffer for `PixelShader::new(...)` WGSL blocks,
 * structs/fields, impl spans, enums, functions, and local bindings.
 */
export function scanBuffer(source) {
    const wgslBlocks = [];
    const rustNonCodeRanges = [];
    const structs = [];
    const implSpans = [];
    const thingStructs = new Set();
    const enums = [];
    const fns = [];
    const locals = [];
    const len = source.length;
    const lineStarts = [0];
    for (let i = 0; i < len; i++) {
        if (source.charCodeAt(i) === 10)
            lineStarts.push(i + 1);
    }
    const offsetToLineColFast = (pos) => {
        const clamped = Math.max(0, Math.min(pos, len));
        let lo = 0;
        let hi = lineStarts.length - 1;
        while (lo <= hi) {
            const mid = (lo + hi) >> 1;
            if (lineStarts[mid] <= clamped)
                lo = mid + 1;
            else
                hi = mid - 1;
        }
        const lineIdx = Math.max(0, hi);
        return { line: lineIdx + 1, col: clamped - lineStarts[lineIdx] + 1 };
    };
    // Pass 1: Lex Rust tokens + track non-code ranges
    const toks = [];
    let i = 0;
    while (i < len) {
        const ch = source.charCodeAt(i);
        // Line comment
        if (ch === 47 && i + 1 < len && source.charCodeAt(i + 1) === 47) {
            const start = i;
            i += 2;
            while (i < len && source.charCodeAt(i) !== 10)
                i += 1;
            rustNonCodeRanges.push([start, i]);
            continue;
        }
        // Block comment
        if (ch === 47 && i + 1 < len && source.charCodeAt(i + 1) === 42) {
            const start = i;
            i += 2;
            let depth = 1;
            while (i < len && depth > 0) {
                if (source.charCodeAt(i) === 47 && i + 1 < len && source.charCodeAt(i + 1) === 42) {
                    depth += 1;
                    i += 2;
                }
                else if (source.charCodeAt(i) === 42 && i + 1 < len && source.charCodeAt(i + 1) === 47) {
                    depth -= 1;
                    i += 2;
                }
                else {
                    i += 1;
                }
            }
            rustNonCodeRanges.push([start, i]);
            continue;
        }
        // Raw string
        const rawOpen = matchRawOpenAt(source, i);
        if (rawOpen !== null) {
            const start = i;
            let cur = rawOpen.openEnd;
            let closeEnd = len;
            while (cur < len) {
                if (source.charCodeAt(cur) === 34) {
                    let k = cur + 1;
                    let matched = 0;
                    while (matched < rawOpen.hashes && k < len && source.charCodeAt(k) === 35) {
                        matched += 1;
                        k += 1;
                    }
                    if (matched === rawOpen.hashes) {
                        closeEnd = k;
                        break;
                    }
                }
                cur += 1;
            }
            rustNonCodeRanges.push([start, closeEnd]);
            toks.push({ kind: "string", start, end: closeEnd });
            i = closeEnd;
            continue;
        }
        // Normal string
        if (ch === 34) {
            const start = i;
            i += 1;
            while (i < len) {
                const c = source.charCodeAt(i);
                if (c === 92 && i + 1 < len)
                    i += 2;
                else if (c === 34) {
                    i += 1;
                    break;
                }
                else {
                    i += 1;
                }
            }
            rustNonCodeRanges.push([start, i]);
            toks.push({ kind: "string", start, end: i });
            continue;
        }
        // Char literal
        if (ch === 39) {
            if (i + 2 < len && source.charCodeAt(i + 1) === 92) {
                let j = i + 2;
                while (j < len && source.charCodeAt(j) !== 39 && source.charCodeAt(j) !== 10)
                    j += 1;
                if (j < len && source.charCodeAt(j) === 39) {
                    rustNonCodeRanges.push([i, j + 1]);
                    i = j + 1;
                    continue;
                }
            }
            else if (i + 2 < len && source.charCodeAt(i + 2) === 39) {
                rustNonCodeRanges.push([i, i + 3]);
                i += 3;
                continue;
            }
        }
        if (isAsciiWhitespace(ch)) {
            i += 1;
            continue;
        }
        if (ch === 58 && i + 1 < len && source.charCodeAt(i + 1) === 58) {
            toks.push({ kind: "colonColon", start: i, end: i + 2 });
            i += 2;
            continue;
        }
        if (ch === 45 && i + 1 < len && source.charCodeAt(i + 1) === 62) {
            toks.push({ kind: "arrow", start: i, end: i + 2 });
            i += 2;
            continue;
        }
        if (isAsciiAlpha(ch) || ch === 95) {
            const start = i;
            i += 1;
            while (i < len && isAsciiAlnumOrUnderscore(source.charCodeAt(i)))
                i += 1;
            toks.push({ kind: "ident", start, end: i });
            continue;
        }
        let kind = "other";
        if (ch === 46)
            kind = "dot";
        else if (ch === 40)
            kind = "lParen";
        else if (ch === 41)
            kind = "rParen";
        else if (ch === 123)
            kind = "lBrace";
        else if (ch === 125)
            kind = "rBrace";
        else if (ch === 91)
            kind = "lBracket";
        else if (ch === 93)
            kind = "rBracket";
        else if (ch === 58)
            kind = "colon";
        else if (ch === 44)
            kind = "comma";
        else if (ch === 59)
            kind = "semi";
        else if (ch === 61)
            kind = "eq";
        toks.push({ kind, start: i, end: i + 1 });
        i += 1;
    }
    const tokText = (idx) => source.slice(toks[idx].start, toks[idx].end);
    const bufferElemTypes = new Map();
    // Pass 2: Scan structs, enums, impl spans, fns, local bindings, and Buffer element types
    let braceDepth = 0;
    const implStack = [];
    const seenLocals = new Set();
    for (let idx = 0; idx < toks.length; idx++) {
        const k = toks[idx].kind;
        if (k === "lBrace") {
            braceDepth += 1;
            continue;
        }
        if (k === "rBrace") {
            braceDepth = Math.max(0, braceDepth - 1);
            while (implStack.length > 0 && braceDepth < implStack[implStack.length - 1].depth) {
                implStack.pop();
            }
            continue;
        }
        if (k !== "ident")
            continue;
        const word = tokText(idx);
        if (word === "struct" && idx + 1 < toks.length && toks[idx + 1].kind === "ident") {
            const structName = tokText(idx + 1);
            const fields = [];
            let j = idx + 2;
            if (j < toks.length && tokText(j) === "<") {
                let angle = 1;
                j += 1;
                while (j < toks.length && angle > 0) {
                    if (tokText(j) === "<")
                        angle += 1;
                    else if (tokText(j) === ">")
                        angle -= 1;
                    j += 1;
                }
            }
            if (j < toks.length && toks[j].kind === "lBrace") {
                const bodyEnd = findMatchingBrace(toks, j);
                let f = j + 1;
                while (f < bodyEnd) {
                    if (toks[f].kind === "ident" && tokText(f) === "pub") {
                        f += 1;
                        if (f < bodyEnd && toks[f].kind === "lParen") {
                            while (f < bodyEnd && toks[f].kind !== "rParen")
                                f += 1;
                            f += 1;
                        }
                    }
                    if (f + 2 < bodyEnd && toks[f].kind === "ident" && toks[f + 1].kind === "colon") {
                        const fname = tokText(f);
                        const tyStart = toks[f + 2].start;
                        let te = f + 2;
                        let angle = 0;
                        let paren = 0;
                        let bracket = 0;
                        while (te < bodyEnd) {
                            const tt = tokText(te);
                            if (tt === "<")
                                angle += 1;
                            else if (tt === ">")
                                angle = Math.max(0, angle - 1);
                            else if (toks[te].kind === "lParen")
                                paren += 1;
                            else if (toks[te].kind === "rParen")
                                paren = Math.max(0, paren - 1);
                            else if (toks[te].kind === "lBracket")
                                bracket += 1;
                            else if (toks[te].kind === "rBracket")
                                bracket = Math.max(0, bracket - 1);
                            else if (toks[te].kind === "comma" && angle === 0 && paren === 0 && bracket === 0) {
                                break;
                            }
                            te += 1;
                        }
                        if (te > f + 2) {
                            const ty = compactWs(source.slice(tyStart, toks[te - 1].end));
                            fields.push({ name: fname, ty, receiverKind: classifyReceiverType(ty) });
                        }
                        f = te < bodyEnd ? te + 1 : bodyEnd;
                    }
                    else {
                        f += 1;
                    }
                }
            }
            structs.push({ name: structName, fields });
            idx += 1;
            continue;
        }
        if (word === "enum" && idx + 1 < toks.length && toks[idx + 1].kind === "ident") {
            const enumName = tokText(idx + 1);
            const variants = [];
            if (idx + 2 < toks.length && toks[idx + 2].kind === "lBrace") {
                const bodyEnd = findMatchingBrace(toks, idx + 2);
                let innerDepth = 0;
                let expectVariant = true;
                for (let v = idx + 3; v < bodyEnd; v++) {
                    const vk = toks[v].kind;
                    if (vk === "lBrace" || vk === "lParen")
                        innerDepth += 1;
                    else if (vk === "rBrace" || vk === "rParen")
                        innerDepth = Math.max(0, innerDepth - 1);
                    else if (vk === "comma" && innerDepth === 0)
                        expectVariant = true;
                    else if (vk === "ident" && innerDepth === 0 && expectVariant) {
                        const vn = tokText(v);
                        if (/^[A-Z]/.test(vn)) {
                            variants.push(vn);
                            expectVariant = false;
                        }
                    }
                }
            }
            enums.push({ name: enumName, variants });
            idx += 1;
            continue;
        }
        if (word === "impl" && braceDepth === 0) {
            let j = idx + 1;
            if (j < toks.length && tokText(j) === "<") {
                let angle = 1;
                j += 1;
                while (j < toks.length && angle > 0) {
                    if (tokText(j) === "<")
                        angle += 1;
                    else if (tokText(j) === ">")
                        angle -= 1;
                    j += 1;
                }
            }
            let sawFor = false;
            let traitName = null;
            let targetType = null;
            while (j < toks.length && toks[j].kind !== "lBrace" && toks[j].kind !== "semi") {
                if (toks[j].kind === "ident") {
                    const w = tokText(j);
                    if (w === "for")
                        sawFor = true;
                    else if (sawFor) {
                        if (targetType === null)
                            targetType = w;
                    }
                    else {
                        traitName = w;
                    }
                }
                j += 1;
            }
            const resolvedTarget = sawFor ? targetType : traitName;
            if (sawFor && traitName === "Thing" && targetType) {
                thingStructs.add(targetType);
            }
            if (resolvedTarget && j < toks.length && toks[j].kind === "lBrace") {
                const endTok = findMatchingBrace(toks, j);
                implSpans.push({
                    targetStruct: resolvedTarget,
                    start: toks[j].start,
                    end: toks[endTok]?.end ?? len,
                });
                implStack.push({ depth: braceDepth + 1, target: resolvedTarget });
            }
            continue;
        }
        if (word === "fn" && idx + 2 < toks.length && toks[idx + 1].kind === "ident") {
            const fnName = tokText(idx + 1);
            let p = idx + 2;
            if (p < toks.length && tokText(p) === "<") {
                let angle = 1;
                p += 1;
                while (p < toks.length && angle > 0) {
                    if (tokText(p) === "<")
                        angle += 1;
                    else if (tokText(p) === ">")
                        angle -= 1;
                    p += 1;
                }
            }
            if (p < toks.length && toks[p].kind === "lParen") {
                const lparen = p;
                let depth = 1;
                p += 1;
                while (p < toks.length && depth > 0) {
                    if (toks[p].kind === "lParen")
                        depth += 1;
                    else if (toks[p].kind === "rParen")
                        depth -= 1;
                    p += 1;
                }
                const rparen = Math.max(lparen, p - 1);
                let a = lparen + 1;
                while (a < rparen) {
                    if (toks[a].kind === "ident" && tokText(a) === "mut")
                        a += 1;
                    if (a + 2 < rparen && toks[a].kind === "ident" && toks[a + 1].kind === "colon") {
                        const pname = tokText(a);
                        if (pname !== "self") {
                            const tyStart = toks[a + 2].start;
                            let te = a + 2;
                            while (te < rparen && toks[te].kind !== "comma")
                                te += 1;
                            if (te > a + 2 && !seenLocals.has(pname)) {
                                seenLocals.add(pname);
                                const ty = compactWs(source.slice(tyStart, toks[te - 1].end));
                                locals.push({ name: pname, ty, receiverKind: classifyReceiverType(ty) });
                            }
                            a = te + 1;
                            continue;
                        }
                    }
                    a += 1;
                }
                let sigEnd = toks[rparen].end;
                if (p < toks.length && toks[p].kind === "arrow") {
                    let r = p + 1;
                    while (r < toks.length && toks[r].kind !== "lBrace" && toks[r].kind !== "semi") {
                        sigEnd = toks[r].end;
                        r += 1;
                    }
                }
                const sig = compactWs(source.slice(toks[idx].start, sigEnd));
                const owner = implStack.length > 0 ? implStack[implStack.length - 1].target : null;
                fns.push({ name: fnName, signature: sig, owner });
            }
            idx += 1;
            continue;
        }
        if (word === "let" && idx + 1 < toks.length) {
            let j = idx + 1;
            if (toks[j].kind === "ident" && tokText(j) === "mut")
                j += 1;
            if (j < toks.length && toks[j].kind === "ident") {
                const vname = tokText(j);
                let ty = "";
                let k2 = j + 1;
                if (k2 < toks.length && toks[k2].kind === "colon") {
                    const tyStart = toks[k2 + 1]?.start;
                    k2 += 1;
                    let angle = 0;
                    while (k2 < toks.length &&
                        !((toks[k2].kind === "eq" || toks[k2].kind === "semi") && angle === 0)) {
                        if (tokText(k2) === "<")
                            angle += 1;
                        else if (tokText(k2) === ">")
                            angle = Math.max(0, angle - 1);
                        k2 += 1;
                    }
                    if (tyStart !== undefined && k2 > j + 2) {
                        ty = compactWs(source.slice(tyStart, toks[k2 - 1].end));
                    }
                }
                if (k2 < toks.length && toks[k2].kind === "eq") {
                    const rhsStart = toks[k2 + 1]?.start;
                    let r = k2 + 1;
                    while (r < toks.length && toks[r].kind !== "semi")
                        r += 1;
                    if (rhsStart !== undefined && r > k2 + 1) {
                        const rhs = source.slice(rhsStart, toks[r - 1].end);
                        if (!ty) {
                            ty = inferRustExprType(rhs, fns) ?? "";
                        }
                        const bufElem = inferBufferConstructorElemType(rhs, locals);
                        if (bufElem !== null) {
                            bufferElemTypes.set(vname, bufElem);
                        }
                    }
                }
                if (vname !== "_" && !seenLocals.has(vname)) {
                    seenLocals.add(vname);
                    locals.push({ name: vname, ty, receiverKind: classifyReceiverType(ty) });
                }
            }
            continue;
        }
        if (word === "self" &&
            idx + 4 < toks.length &&
            toks[idx + 1].kind === "dot" &&
            toks[idx + 2].kind === "ident" &&
            toks[idx + 3].kind === "eq") {
            const fname = tokText(idx + 2);
            const rhsStart = toks[idx + 4].start;
            let r = idx + 4;
            while (r < toks.length && toks[r].kind !== "semi")
                r += 1;
            if (r > idx + 4) {
                const rhs = source.slice(rhsStart, toks[r - 1].end);
                const bufElem = inferBufferConstructorElemType(rhs, locals);
                if (bufElem !== null) {
                    bufferElemTypes.set(`self.${fname}`, bufElem);
                    if (!bufferElemTypes.has(fname))
                        bufferElemTypes.set(fname, bufElem);
                }
            }
        }
        else if (idx + 2 < toks.length && toks[idx + 1].kind === "eq") {
            const rhsStart = toks[idx + 2].start;
            let r = idx + 2;
            while (r < toks.length && toks[r].kind !== "semi")
                r += 1;
            if (r > idx + 2) {
                const rhs = source.slice(rhsStart, toks[r - 1].end);
                const bufElem = inferBufferConstructorElemType(rhs, locals);
                if (bufElem !== null) {
                    bufferElemTypes.set(word, bufElem);
                }
            }
        }
        if (word === "for" &&
            idx + 2 < toks.length &&
            toks[idx + 1].kind === "ident" &&
            tokText(idx + 2) === "in") {
            const vname = tokText(idx + 1);
            if (vname !== "_" && !seenLocals.has(vname)) {
                seenLocals.add(vname);
                locals.push({ name: vname, ty: "", receiverKind: null });
            }
        }
    }
    // Pass 3: Extract PixelShader/RenderShader/ComputeShader::new(<string>) + chained calls
    const blockOwners = [];
    for (let t = 0; t < toks.length; t++) {
        if (toks[t].kind !== "ident")
            continue;
        const ctorName = tokText(t);
        const shaderKind = ctorName === "PixelShader"
            ? "pixel"
            : ctorName === "RenderShader"
                ? "render"
                : ctorName === "ComputeShader"
                    ? "compute"
                    : null;
        if (shaderKind !== null &&
            t + 4 < toks.length &&
            toks[t + 1].kind === "colonColon" &&
            toks[t + 2].kind === "ident" &&
            tokText(t + 2) === "new" &&
            toks[t + 3].kind === "lParen" &&
            toks[t + 4].kind === "string") {
            const strTok = toks[t + 4];
            const extracted = extractStringLiteralContents(source, strTok.start, strTok.end);
            if (!extracted)
                continue;
            const callLoc = offsetToLineColFast(toks[t].start);
            const startLoc = offsetToLineColFast(extracted.contentStart);
            let owner = null;
            if (t >= 2 && toks[t - 1].kind === "eq") {
                if (t >= 4 &&
                    toks[t - 4].kind === "ident" &&
                    tokText(t - 4) === "self" &&
                    toks[t - 3].kind === "dot" &&
                    toks[t - 2].kind === "ident") {
                    owner = `self.${tokText(t - 2)}`;
                }
                else if (toks[t - 2].kind === "ident") {
                    owner = tokText(t - 2);
                }
            }
            let after = t + 4;
            let newDepth = 1;
            while (after < toks.length && newDepth > 0) {
                if (toks[after].kind === "lParen")
                    newDepth += 1;
                else if (toks[after].kind === "rParen")
                    newDepth -= 1;
                after += 1;
            }
            const uniforms = [];
            const buffers = [];
            const textures = [];
            while (after + 2 < toks.length &&
                toks[after].kind === "dot" &&
                toks[after + 1].kind === "ident" &&
                toks[after + 2].kind === "lParen") {
                const method = tokText(after + 1);
                if (method !== "uniform" &&
                    method !== "buffer" &&
                    method !== "buffer_read" &&
                    method !== "texture" &&
                    method !== "texture_read" &&
                    method !== "highlight") {
                    break;
                }
                const callOffset = toks[after].start;
                let p = after + 3;
                let depth = 1;
                const argStart = p;
                let commaPos = -1;
                let callEnd = toks.length;
                while (p < toks.length && depth > 0) {
                    if (toks[p].kind === "lParen")
                        depth += 1;
                    else if (toks[p].kind === "rParen") {
                        depth -= 1;
                        if (depth === 0) {
                            callEnd = p;
                            break;
                        }
                    }
                    else if (toks[p].kind === "comma" && depth === 1 && commaPos === -1) {
                        commaPos = p;
                    }
                    p += 1;
                }
                if (method !== "highlight" && argStart < callEnd && toks[argStart].kind === "string") {
                    const bNameInfo = extractStringLiteralContents(source, toks[argStart].start, toks[argStart].end);
                    if (bNameInfo && bNameInfo.text.length > 0) {
                        const expr = commaPos !== -1 && commaPos + 1 < callEnd
                            ? source.slice(toks[commaPos + 1].start, toks[callEnd - 1].end)
                            : "";
                        if (method === "uniform") {
                            const wgslType = inferUniformWgslType(expr, callOffset, structs, implSpans, locals, fns);
                            if (!uniforms.some((u) => u.name === bNameInfo.text)) {
                                uniforms.push({ name: bNameInfo.text, wgslType });
                            }
                        }
                        else if (method === "buffer" || method === "buffer_read") {
                            const writable = shaderKind === "compute" && method === "buffer";
                            const elemType = inferBufferElemWgslType(expr, locals, bufferElemTypes);
                            if (!buffers.some((b) => b.name === bNameInfo.text)) {
                                buffers.push({ name: bNameInfo.text, elemType, writable });
                            }
                        }
                        else if (method === "texture" || method === "texture_read") {
                            const writable = method === "texture";
                            if (!textures.some((tx) => tx.name === bNameInfo.text)) {
                                textures.push({ name: bNameInfo.text, writable });
                            }
                        }
                    }
                }
                after = callEnd < toks.length ? callEnd + 1 : toks.length;
            }
            wgslBlocks.push({
                kind: shaderKind,
                contentStart: extracted.contentStart,
                contentEnd: extracted.contentEnd,
                startLine: startLoc.line,
                startCol: startLoc.col,
                callLine: callLoc.line,
                callCol: callLoc.col,
                isRaw: extracted.isRaw,
                wgslSource: extracted.text,
                uniforms,
                buffers,
                textures,
            });
            blockOwners.push(owner);
        }
    }
    // Attach imperative `.add_uniform` / `.add_buffer` / `.add_buffer_read` /
    // `.add_texture` / `.add_texture_read` calls
    if (wgslBlocks.length > 0) {
        for (let k = 0; k + 4 < toks.length; k++) {
            if (toks[k].kind === "dot" &&
                toks[k + 1].kind === "ident" &&
                toks[k + 2].kind === "lParen" &&
                toks[k + 3].kind === "string") {
                const method = tokText(k + 1);
                if (method !== "add_uniform" &&
                    method !== "add_buffer" &&
                    method !== "add_buffer_read" &&
                    method !== "add_texture" &&
                    method !== "add_texture_read") {
                    continue;
                }
                let receiver = null;
                if (k >= 3 &&
                    toks[k - 3].kind === "ident" &&
                    tokText(k - 3) === "self" &&
                    toks[k - 2].kind === "dot" &&
                    toks[k - 1].kind === "ident") {
                    receiver = `self.${tokText(k - 1)}`;
                }
                else if (k >= 1 && toks[k - 1].kind === "ident") {
                    receiver = tokText(k - 1);
                }
                let targetIdx = receiver !== null ? blockOwners.indexOf(receiver) : -1;
                if (targetIdx === -1 && wgslBlocks.length === 1)
                    targetIdx = 0;
                if (targetIdx === -1)
                    continue;
                const callOffset = toks[k].start;
                let p = k + 3;
                let depth = 1;
                let commaPos = -1;
                let callEnd = toks.length;
                while (p < toks.length && depth > 0) {
                    if (toks[p].kind === "lParen")
                        depth += 1;
                    else if (toks[p].kind === "rParen") {
                        depth -= 1;
                        if (depth === 0) {
                            callEnd = p;
                            break;
                        }
                    }
                    else if (toks[p].kind === "comma" && depth === 1 && commaPos === -1) {
                        commaPos = p;
                    }
                    p += 1;
                }
                const bNameInfo = extractStringLiteralContents(source, toks[k + 3].start, toks[k + 3].end);
                if (!bNameInfo || bNameInfo.text.length === 0)
                    continue;
                const expr = commaPos !== -1 && commaPos + 1 < callEnd
                    ? source.slice(toks[commaPos + 1].start, toks[callEnd - 1].end)
                    : "";
                const targetBlock = wgslBlocks[targetIdx];
                if (method === "add_uniform") {
                    const wgslType = inferUniformWgslType(expr, callOffset, structs, implSpans, locals, fns);
                    if (!targetBlock.uniforms.some((u) => u.name === bNameInfo.text)) {
                        targetBlock.uniforms.push({ name: bNameInfo.text, wgslType });
                    }
                }
                else if (method === "add_buffer" || method === "add_buffer_read") {
                    const writable = targetBlock.kind === "compute" && method === "add_buffer";
                    const elemType = inferBufferElemWgslType(expr, locals, bufferElemTypes);
                    if (!targetBlock.buffers.some((b) => b.name === bNameInfo.text)) {
                        targetBlock.buffers.push({ name: bNameInfo.text, elemType, writable });
                    }
                }
                else if (method === "add_texture" || method === "add_texture_read") {
                    const writable = method === "add_texture";
                    if (!targetBlock.textures.some((tx) => tx.name === bNameInfo.text)) {
                        targetBlock.textures.push({ name: bNameInfo.text, writable });
                    }
                }
            }
        }
    }
    return {
        wgslBlocks,
        rustNonCodeRanges,
        structs,
        implSpans,
        thingStructs,
        enums,
        fns,
        locals,
        bufferElemTypes,
    };
}
export function extractWgslBlocks(source) {
    return scanBuffer(source).wgslBlocks;
}
function trailingIdent(s) {
    let start = s.length;
    while (start > 0 && isAsciiAlnumOrUnderscore(s.charCodeAt(start - 1))) {
        start -= 1;
    }
    if (start < s.length && isAsciiDigit(s.charCodeAt(start))) {
        return { start: s.length, text: "" };
    }
    return { start, text: s.slice(start) };
}
function isInsideWgslComment(wgslBefore) {
    const len = wgslBefore.length;
    let i = 0;
    let blockDepth = 0;
    while (i < len) {
        if (blockDepth > 0) {
            if (i + 1 < len && wgslBefore.charCodeAt(i) === 47 && wgslBefore.charCodeAt(i + 1) === 42) {
                blockDepth += 1;
                i += 2;
            }
            else if (i + 1 < len && wgslBefore.charCodeAt(i) === 42 && wgslBefore.charCodeAt(i + 1) === 47) {
                blockDepth -= 1;
                i += 2;
            }
            else {
                i += 1;
            }
        }
        else if (i + 1 < len && wgslBefore.charCodeAt(i) === 47 && wgslBefore.charCodeAt(i + 1) === 47) {
            i += 2;
            while (i < len && wgslBefore.charCodeAt(i) !== 10)
                i += 1;
            if (i === len)
                return true;
        }
        else if (i + 1 < len && wgslBefore.charCodeAt(i) === 47 && wgslBefore.charCodeAt(i + 1) === 42) {
            blockDepth = 1;
            i += 2;
        }
        else {
            i += 1;
        }
    }
    return blockDepth > 0;
}
function scanWgslLocals(wgsl) {
    const out = [];
    const seen = new Set();
    for (const rawLine of wgsl.split("\n")) {
        const t = rawLine.trim();
        if (t.startsWith("//"))
            continue;
        const letMatch = /^(?:let|var)\s+([a-zA-Z_][a-zA-Z0-9_]*)/.exec(t);
        if (letMatch && !seen.has(letMatch[1])) {
            seen.add(letMatch[1]);
            out.push({
                label: letMatch[1],
                insert: letMatch[1],
                kind: "var",
                signature: t.replace(/;$/, ""),
                doc: "Local WGSL binding in this shader.",
                details: t,
                category: "WGSL local",
            });
            continue;
        }
        const fnMatch = /^fn\s+([a-zA-Z_][a-zA-Z0-9_]*)/.exec(t);
        if (fnMatch &&
            fnMatch[1] !== "shade" &&
            fnMatch[1] !== "vertex" &&
            fnMatch[1] !== "fragment" &&
            fnMatch[1] !== "main" &&
            !seen.has(fnMatch[1])) {
            seen.add(fnMatch[1]);
            const sig = t.replace(/\{.*$/, "").trim();
            out.push({
                label: fnMatch[1],
                insert: fnMatch[1],
                kind: "wgsl_fn",
                signature: sig,
                doc: "Helper function defined in this shader.",
                details: sig,
                category: "WGSL local",
            });
        }
    }
    return out;
}
function matchesWordInitials(labelLower, prefixLower) {
    if (prefixLower.length < 2)
        return false;
    const initials = labelLower
        .split("_")
        .filter((p) => p.length > 0)
        .map((p) => p[0])
        .join("");
    return initials.startsWith(prefixLower);
}
function kindPriority(kind) {
    switch (kind) {
        case "field":
        case "uniform":
        case "variant":
            return 0;
        case "snippet":
        case "fn":
        case "method":
        case "wgsl_fn":
            return 1;
        case "enum":
        case "struct":
        case "trait":
        case "type":
        case "macro":
        case "const":
            return 2;
        case "var":
            return 3;
        case "wgsl_type":
        case "wgsl_builtin":
            return 4;
        case "keyword":
            return 5;
    }
}
function filterAndRank(candidates, prefix) {
    const prefixLower = prefix.toLowerCase();
    const scored = [];
    for (const item of candidates) {
        const label = item.label;
        const labelLower = label.toLowerCase();
        let tier = -1;
        if (prefix.length === 0 || label.startsWith(prefix))
            tier = 0;
        else if (labelLower.startsWith(prefixLower))
            tier = 1;
        else if (matchesWordInitials(labelLower, prefixLower))
            tier = 2;
        else if (prefix.length >= 2 && labelLower.includes(prefixLower))
            tier = 3;
        if (tier === -1)
            continue;
        scored.push({ tier, kindTier: kindPriority(item.kind), item });
    }
    scored.sort((a, b) => a.tier - b.tier ||
        a.kindTier - b.kindTier ||
        a.item.label.localeCompare(b.item.label));
    return scored.slice(0, MAX_COMPLETION_ITEMS).map((s) => s.item);
}
function activeStructName(cursorOffset, scan) {
    const imp = scan.implSpans.find((s) => cursorOffset >= s.start && cursorOffset <= s.end);
    if (imp)
        return imp.targetStruct;
    if (scan.structs.length === 1)
        return scan.structs[0].name;
    return null;
}
function membersForSelf(cursorOffset, scan) {
    const out = [];
    const target = activeStructName(cursorOffset, scan);
    for (const st of scan.structs) {
        if (target !== null && target !== st.name)
            continue;
        for (const f of st.fields) {
            out.push({
                label: f.name,
                insert: f.name,
                kind: "field",
                signature: `self.${f.name}: ${f.ty}`,
                doc: `Field \`${f.name}\` on \`${st.name}\`.`,
                details: `Field \`${f.name}: ${f.ty}\` on \`struct ${st.name}\`.`,
                category: "Field",
            });
        }
    }
    for (const f of scan.fns) {
        if (f.owner !== null && (target === null || target === f.owner)) {
            if (!out.some((c) => c.label === f.name)) {
                out.push({
                    label: f.name,
                    insert: f.name,
                    kind: "method",
                    signature: f.signature,
                    doc: `Method on \`${f.owner}\`.`,
                    details: f.signature,
                    category: "Method",
                });
            }
        }
    }
    return out;
}
function findSelfField(fieldName, cursorOffset, scan) {
    const target = activeStructName(cursorOffset, scan);
    for (const st of scan.structs) {
        if (target !== null && target !== st.name)
            continue;
        const hit = st.fields.find((f) => f.name === fieldName);
        if (hit)
            return hit;
    }
    for (const st of scan.structs) {
        const hit = st.fields.find((f) => f.name === fieldName);
        if (hit)
            return hit;
    }
    return null;
}
function methodsForReceiver(receiver, scan) {
    const out = [];
    const owners = receiver === "ThingList" ? ["ThingList", "List"] : [receiver];
    for (const owner of owners) {
        for (const sc of RUST_METHOD_ITEMS) {
            if (sc.owner === owner && !out.some((c) => c.label === sc.label)) {
                out.push(fromStatic(sc));
            }
        }
    }
    const st = scan.structs.find((s) => s.name === receiver);
    if (st) {
        for (const f of st.fields) {
            if (!out.some((c) => c.label === f.name)) {
                out.push({
                    label: f.name,
                    insert: f.name,
                    kind: "field",
                    signature: `${st.name}.${f.name}: ${f.ty}`,
                    doc: `Field \`${f.name}\` on \`${st.name}\`.`,
                    details: `Field \`${f.name}: ${f.ty}\` on \`struct ${st.name}\`.`,
                    category: "Field",
                });
            }
        }
    }
    for (const f of scan.fns) {
        if (f.owner === receiver && !out.some((c) => c.label === f.name)) {
            out.push({
                label: f.name,
                insert: f.name,
                kind: "method",
                signature: f.signature,
                doc: `Method on \`${receiver}\`.`,
                details: f.signature,
                category: "Method",
            });
        }
    }
    if (scan.thingStructs.has(receiver)) {
        for (const sc of RUST_METHOD_ITEMS) {
            if (sc.owner === "Thing" && !out.some((c) => c.label === sc.label)) {
                out.push(fromStatic(sc));
            }
        }
    }
    return out;
}
function resolveDotMembers(beforeDot, cursorOffset, scan) {
    const trimmed = beforeDot.trimEnd();
    if (trimmed.endsWith(")")) {
        const stmtStart = Math.max(trimmed.lastIndexOf(";"), trimmed.lastIndexOf("{")) + 1;
        const stmt = trimmed.slice(stmtStart);
        let bestPos = -1;
        let bestRecv = null;
        const ctorHints = [
            ["ComputeShader::new", "ComputeShader"],
            ["RenderShader::new", "RenderShader"],
            ["PixelShader::new", "PixelShader"],
            ["Texture::new", "Texture"],
            ["Texture::from_image", "Texture"],
            ["canvas_to_texture", "Texture"],
            ["Buffer::new", "Buffer"],
            ["Buffer::from_slice", "Buffer"],
        ];
        for (const [needle, recv] of ctorHints) {
            const pos = stmt.lastIndexOf(needle);
            if (pos > bestPos) {
                bestPos = pos;
                bestRecv = recv;
            }
        }
        if (bestRecv !== null) {
            return methodsForReceiver(bestRecv, scan);
        }
        if (stmt.includes(".buffer_read(") ||
            stmt.includes(".texture(") ||
            stmt.includes(".texture_read(")) {
            return methodsForReceiver("ComputeShader", scan);
        }
        if (stmt.includes(".highlight(")) {
            return methodsForReceiver("RenderShader", scan);
        }
        if ([".linear()", ".nearest()", ".repeat()", ".clamp()"].some((s) => stmt.endsWith(s))) {
            return methodsForReceiver("Texture", scan);
        }
        if (stmt.includes(".uniform(")) {
            return methodsForReceiver("PixelShader", scan);
        }
        return [];
    }
    const ident = trailingIdent(trimmed);
    if (!ident.text)
        return [];
    const beforeIdent = trimmed.slice(0, ident.start);
    if (ident.text === "self" && !beforeIdent.endsWith(".")) {
        return membersForSelf(cursorOffset, scan);
    }
    if (beforeIdent.endsWith(".")) {
        const owner = trailingIdent(beforeIdent.slice(0, -1));
        if (owner.text === "self") {
            const field = findSelfField(ident.text, cursorOffset, scan);
            if (field?.receiverKind) {
                return methodsForReceiver(field.receiverKind, scan);
            }
            return [];
        }
    }
    const loc = scan.locals.find((l) => l.name === ident.text);
    if (loc?.receiverKind) {
        return methodsForReceiver(loc.receiverKind, scan);
    }
    return [];
}
function wgslStaticItemAppliesToKind(item, kind) {
    switch (item.label) {
        case "canvas":
        case "shade":
            return kind === "pixel";
        case "vertex":
        case "fragment":
        case "Varyings":
        case "Vertex":
            return kind === "render";
        case "main":
            return kind === "compute";
        default:
            return true;
    }
}
/**
 * Query completions at `cursorOffset` in `code`.
 */
export function queryCompletions(code, cursorOffset, manual) {
    const clamped = Math.max(0, Math.min(cursorOffset, code.length));
    const scan = scanBuffer(code);
    // 1. Inside a PixelShader / RenderShader / ComputeShader WGSL string?
    const wgslBlock = scan.wgslBlocks.find((b) => clamped >= b.contentStart && clamped <= b.contentEnd);
    if (wgslBlock) {
        const relCursor = Math.min(clamped - wgslBlock.contentStart, wgslBlock.wgslSource.length);
        const wgslBefore = wgslBlock.wgslSource.slice(0, relCursor);
        if (isInsideWgslComment(wgslBefore))
            return null;
        const pref = trailingIdent(wgslBefore);
        const beforePrefix = wgslBefore.slice(0, pref.start);
        const replaceStart = clamped - pref.text.length;
        if (beforePrefix.endsWith(".")) {
            const beforeDot = beforePrefix.slice(0, -1);
            const owner = trailingIdent(beforeDot);
            if (owner.text === "u" && !beforeDot.slice(0, owner.start).endsWith(".")) {
                const candidates = WGSL_UNIFORMS.map(fromStatic);
                for (const u of wgslBlock.uniforms) {
                    if (u.wgslType === "texture_2d<f32>")
                        continue;
                    if (!candidates.some((c) => c.label === u.name)) {
                        candidates.push({
                            label: u.name,
                            insert: u.name,
                            kind: "uniform",
                            signature: `u.${u.name}: ${u.wgslType}`,
                            doc: `Custom uniform declared with .uniform("${u.name}", ...).`,
                            details: `Custom uniform declared with .uniform("${u.name}", ...).`,
                            category: "Custom uniform",
                        });
                    }
                }
                return {
                    replaceStart,
                    replaceEnd: clamped,
                    prefix: pref.text,
                    items: filterAndRank(candidates, pref.text),
                };
            }
            return null;
        }
        if (!manual && pref.text.length < 2)
            return null;
        const candidates = WGSL_ITEMS.filter((item) => wgslStaticItemAppliesToKind(item, wgslBlock.kind)).map(fromStatic);
        for (const b of wgslBlock.buffers) {
            if (!candidates.some((c) => c.label === b.name)) {
                const access = b.writable ? "read_write" : "read";
                const decl = b.writable ? "buffer" : "buffer_read";
                candidates.push({
                    label: b.name,
                    insert: b.name,
                    kind: "uniform",
                    signature: `var<storage, ${access}> ${b.name}: array<${b.elemType}>`,
                    doc: `Bound storage buffer declared with .${decl}("${b.name}", &buf).`,
                    details: `Bound storage buffer declared with .${decl}("${b.name}", &buf).`,
                    category: "Bound buffer",
                });
            }
        }
        for (const u of wgslBlock.uniforms) {
            if (u.wgslType !== "texture_2d<f32>")
                continue;
            if (!candidates.some((c) => c.label === u.name)) {
                candidates.push({
                    label: u.name,
                    insert: u.name,
                    kind: "uniform",
                    signature: `var ${u.name}: texture_2d<f32>`,
                    doc: `Bound texture declared with .uniform("${u.name}", &texture).`,
                    details: `Bound texture declared with .uniform("${u.name}", &texture).`,
                    category: "Bound texture",
                });
            }
            const sampler = `${u.name}_sampler`;
            if (!candidates.some((c) => c.label === sampler)) {
                candidates.push({
                    label: sampler,
                    insert: sampler,
                    kind: "uniform",
                    signature: `var ${sampler}: sampler`,
                    doc: `Sampler automatically created for texture "${u.name}".`,
                    details: `Sampler automatically created for texture "${u.name}".`,
                    category: "Bound texture",
                });
            }
        }
        for (const t of wgslBlock.textures) {
            const method = t.writable ? "texture" : "texture_read";
            if (!candidates.some((c) => c.label === t.name)) {
                candidates.push({
                    label: t.name,
                    insert: t.name,
                    kind: "uniform",
                    signature: `var ${t.name}: texture_2d<f32>`,
                    doc: `Bound texture declared with .${method}("${t.name}", &texture).`,
                    details: `Bound texture declared with .${method}("${t.name}", &texture).`,
                    category: "Bound texture",
                });
            }
            const sampler = `${t.name}_sampler`;
            if (!candidates.some((c) => c.label === sampler)) {
                candidates.push({
                    label: sampler,
                    insert: sampler,
                    kind: "uniform",
                    signature: `var ${sampler}: sampler`,
                    doc: `Sampler automatically created for texture "${t.name}".`,
                    details: `Sampler automatically created for texture "${t.name}".`,
                    category: "Bound texture",
                });
            }
            if (t.writable) {
                const writer = `write_${t.name}`;
                if (!candidates.some((c) => c.label === writer)) {
                    candidates.push({
                        label: writer,
                        insert: writer,
                        kind: "wgsl_fn",
                        signature: `fn ${writer}(coord: vec2u, gray: f32, highlighted: bool)`,
                        doc: `Write a quantized 128-level grey + highlight pixel to "${t.name}".`,
                        details: `Automatically generated for ComputeShader .texture("${t.name}", &tex).`,
                        category: "Bound texture",
                    });
                }
            }
        }
        for (const loc of scanWgslLocals(wgslBlock.wgslSource)) {
            if (!candidates.some((c) => c.label === loc.label))
                candidates.push(loc);
        }
        return {
            replaceStart,
            replaceEnd: clamped,
            prefix: pref.text,
            items: filterAndRank(candidates, pref.text),
        };
    }
    // 2. Suppress inside Rust comments or regular strings
    for (const [s, e] of scan.rustNonCodeRanges) {
        const isLineComment = code.startsWith("//", s);
        if (isLineComment ? clamped > s && clamped <= e : clamped > s && clamped < e) {
            return null;
        }
    }
    const before = code.slice(0, clamped);
    const pref = trailingIdent(before);
    const beforePrefix = before.slice(0, pref.start);
    const replaceStart = clamped - pref.text.length;
    // Case A: Qualifier::prefix
    if (beforePrefix.endsWith("::")) {
        const qualifier = trailingIdent(beforePrefix.slice(0, -2)).text;
        if (!qualifier)
            return null;
        const candidates = RUST_PATH_ITEMS.filter((sc) => sc.owner === qualifier).map(fromStatic);
        for (const ue of scan.enums) {
            if (ue.name === qualifier) {
                for (const v of ue.variants) {
                    if (!candidates.some((c) => c.label === v)) {
                        candidates.push({
                            label: v,
                            insert: v,
                            kind: "variant",
                            signature: `${qualifier}::${v}`,
                            doc: `Variant of ${qualifier}.`,
                            details: `Variant of ${qualifier}.`,
                            category: "Local enum",
                        });
                    }
                }
            }
        }
        const items = filterAndRank(candidates, pref.text);
        return items.length > 0
            ? { replaceStart, replaceEnd: clamped, prefix: pref.text, items }
            : null;
    }
    // Case B & C: receiver.prefix
    if (beforePrefix.endsWith(".") && !beforePrefix.endsWith("..")) {
        const candidates = resolveDotMembers(beforePrefix.slice(0, -1), clamped, scan);
        const items = filterAndRank(candidates, pref.text);
        return items.length > 0
            ? { replaceStart, replaceEnd: clamped, prefix: pref.text, items }
            : null;
    }
    // Case D: Top-level Rust identifier
    if (!manual && pref.text.length < 2)
        return null;
    const candidates = RUST_ITEMS.map(fromStatic);
    for (const loc of scan.locals) {
        if (!candidates.some((c) => c.label === loc.name)) {
            const sig = loc.ty ? `let ${loc.name}: ${loc.ty}` : `let ${loc.name}`;
            candidates.push({
                label: loc.name,
                insert: loc.name,
                kind: "var",
                signature: sig,
                doc: "Local variable in current sketch.",
                details: sig,
                category: "Local",
            });
        }
    }
    for (const f of scan.fns) {
        if (f.owner === null && !candidates.some((c) => c.label === f.name)) {
            candidates.push({
                label: f.name,
                insert: f.name,
                kind: "fn",
                signature: f.signature,
                doc: "Function defined in current sketch.",
                details: f.signature,
                category: "Local fn",
            });
        }
    }
    for (const st of scan.structs) {
        if (!candidates.some((c) => c.label === st.name)) {
            candidates.push({
                label: st.name,
                insert: st.name,
                kind: "struct",
                signature: `struct ${st.name}`,
                doc: "Struct defined in current sketch.",
                details: `struct ${st.name}`,
                category: "Local struct",
            });
        }
    }
    for (const en of scan.enums) {
        if (!candidates.some((c) => c.label === en.name)) {
            candidates.push({
                label: en.name,
                insert: en.name,
                kind: "enum",
                signature: `enum ${en.name}`,
                doc: "Enum defined in current sketch.",
                details: `enum ${en.name}`,
                category: "Local enum",
            });
        }
    }
    return {
        replaceStart,
        replaceEnd: clamped,
        prefix: pref.text,
        items: filterAndRank(candidates, pref.text),
    };
}
function identRangeAt(code, offset) {
    const len = code.length;
    if (len === 0)
        return null;
    let pos = Math.max(0, Math.min(offset, len));
    if (pos === len || !isAsciiAlnumOrUnderscore(code.charCodeAt(pos))) {
        if (pos > 0 && isAsciiAlnumOrUnderscore(code.charCodeAt(pos - 1))) {
            pos -= 1;
        }
        else {
            return null;
        }
    }
    let start = pos;
    while (start > 0 && isAsciiAlnumOrUnderscore(code.charCodeAt(start - 1)))
        start -= 1;
    let end = pos + 1;
    while (end < len && isAsciiAlnumOrUnderscore(code.charCodeAt(end)))
        end += 1;
    if (isAsciiDigit(code.charCodeAt(start)))
        return null;
    return [start, end];
}
/**
 * Look up documentation for the symbol at `cursorOffset` (hover or `F2`).
 */
export function lookupDocAtCursor(code, cursorOffset) {
    const range = identRangeAt(code, cursorOffset);
    if (!range)
        return null;
    const [wordStart, wordEnd] = range;
    const word = code.slice(wordStart, wordEnd);
    const withBang = code[wordEnd] === "!" ? `${word}!` : word;
    const scan = scanBuffer(code);
    // 1. Inside WGSL block
    const block = scan.wgslBlocks.find((b) => cursorOffset >= b.contentStart && cursorOffset <= b.contentEnd);
    if (block) {
        const before = code.slice(block.contentStart, wordStart);
        if (before.endsWith(".")) {
            const owner = trailingIdent(before.slice(0, -1)).text;
            if (owner === "u") {
                const builtinU = WGSL_UNIFORMS.find((u) => u.label === word);
                if (builtinU)
                    return fromStatic(builtinU);
                const customU = block.uniforms.find((u) => u.name === word && u.wgslType !== "texture_2d<f32>");
                if (customU) {
                    return {
                        label: customU.name,
                        insert: customU.name,
                        kind: "uniform",
                        signature: `u.${customU.name}: ${customU.wgslType}`,
                        doc: `Custom uniform declared with .uniform("${customU.name}", ...).`,
                        details: `Custom uniform declared with .uniform("${customU.name}", ...).`,
                        category: "Custom uniform",
                    };
                }
            }
        }
        for (const b of block.buffers) {
            if (b.name === word) {
                const access = b.writable ? "read_write" : "read";
                const decl = b.writable ? "buffer" : "buffer_read";
                return {
                    label: b.name,
                    insert: b.name,
                    kind: "uniform",
                    signature: `var<storage, ${access}> ${b.name}: array<${b.elemType}>`,
                    doc: `Bound storage buffer declared with .${decl}("${b.name}", &buf).`,
                    details: `Bound storage buffer declared with .${decl}("${b.name}", &buf).`,
                    category: "Bound buffer",
                };
            }
        }
        for (const u of block.uniforms) {
            if (u.wgslType !== "texture_2d<f32>")
                continue;
            if (u.name === word) {
                return {
                    label: u.name,
                    insert: u.name,
                    kind: "uniform",
                    signature: `var ${u.name}: texture_2d<f32>`,
                    doc: `Bound texture declared with .uniform("${u.name}", &texture).`,
                    details: `Bound texture declared with .uniform("${u.name}", &texture).`,
                    category: "Bound texture",
                };
            }
            const sampler = `${u.name}_sampler`;
            if (sampler === word) {
                return {
                    label: sampler,
                    insert: sampler,
                    kind: "uniform",
                    signature: `var ${sampler}: sampler`,
                    doc: `Sampler automatically created for texture "${u.name}".`,
                    details: `Sampler automatically created for texture "${u.name}".`,
                    category: "Bound texture",
                };
            }
        }
        for (const t of block.textures) {
            const method = t.writable ? "texture" : "texture_read";
            if (t.name === word) {
                return {
                    label: t.name,
                    insert: t.name,
                    kind: "uniform",
                    signature: `var ${t.name}: texture_2d<f32>`,
                    doc: `Bound texture declared with .${method}("${t.name}", &texture).`,
                    details: `Bound texture declared with .${method}("${t.name}", &texture).`,
                    category: "Bound texture",
                };
            }
            const sampler = `${t.name}_sampler`;
            if (sampler === word) {
                return {
                    label: sampler,
                    insert: sampler,
                    kind: "uniform",
                    signature: `var ${sampler}: sampler`,
                    doc: `Sampler automatically created for texture "${t.name}".`,
                    details: `Sampler automatically created for texture "${t.name}".`,
                    category: "Bound texture",
                };
            }
            if (t.writable && `write_${t.name}` === word) {
                const writer = `write_${t.name}`;
                return {
                    label: writer,
                    insert: writer,
                    kind: "wgsl_fn",
                    signature: `fn ${writer}(coord: vec2u, gray: f32, highlighted: bool)`,
                    doc: `Write a quantized 128-level grey + highlight pixel to "${t.name}".`,
                    details: `Automatically generated for ComputeShader .texture("${t.name}", &tex).`,
                    category: "Bound texture",
                };
            }
        }
        const w = WGSL_ITEMS.find((item) => item.label === word);
        return w ? fromStatic(w) : null;
    }
    // 2. Rust Qualifier::Item
    const before = code.slice(0, wordStart);
    if (before.endsWith("::")) {
        const qualifier = trailingIdent(before.slice(0, -2)).text;
        const hit = RUST_PATH_ITEMS.find((sc) => sc.owner === qualifier && sc.label === word);
        if (hit)
            return fromStatic(hit);
    }
    // 3. Rust .member
    if (before.endsWith(".") && !before.endsWith("..")) {
        const members = resolveDotMembers(before.slice(0, -1), cursorOffset, scan);
        const hit = members.find((m) => m.label === word);
        if (hit)
            return hit;
        const fallback = RUST_METHOD_ITEMS.find((sc) => sc.label === word);
        if (fallback)
            return fromStatic(fallback);
    }
    // 4. Rust prelude / macro / keyword
    const rustHit = RUST_ITEMS.find((r) => r.label === withBang || r.label === word);
    if (rustHit)
        return fromStatic(rustHit);
    // 5. Buffer locals / fns
    const loc = scan.locals.find((l) => l.name === word);
    if (loc) {
        const sig = loc.ty ? `let ${loc.name}: ${loc.ty}` : `let ${loc.name}`;
        return {
            label: loc.name,
            insert: loc.name,
            kind: "var",
            signature: sig,
            doc: "Local variable in current sketch.",
            details: sig,
            category: "Local",
        };
    }
    const fnHit = scan.fns.find((f) => f.name === word);
    if (fnHit) {
        return {
            label: fnHit.name,
            insert: fnHit.name,
            kind: "fn",
            signature: fnHit.signature,
            doc: "Function defined in current sketch.",
            details: fnHit.signature,
            category: "Local fn",
        };
    }
    return null;
}
/**
 * Splice an accepted completion into `code`, preserving line indentation for
 * multi-line snippets (like `shade`).
 */
export function applyCompletionInsert(code, replaceStart, replaceEnd, insertText) {
    let finalInsert = insertText;
    if (insertText.includes("\n")) {
        const lastNl = code.lastIndexOf("\n", Math.max(0, replaceStart - 1));
        const lineStart = lastNl === -1 ? 0 : lastNl + 1;
        let indent = "";
        for (let i = lineStart; i < replaceStart; i++) {
            const ch = code[i];
            if (ch === " " || ch === "\t")
                indent += ch;
            else
                break;
        }
        if (indent.length > 0) {
            finalInsert = insertText.replace(/\n/g, `\n${indent}`);
        }
    }
    const nextCode = code.slice(0, replaceStart) + finalInsert + code.slice(replaceEnd);
    return { nextCode, nextCursor: replaceStart + finalInsert.length };
}
/**
 * Map a 1-based `(wgslLine, wgslCol)` reported by `naga` inside `block` back
 * to a 1-based `(line, col)` in the enclosing Rust source file.
 */
export function mapWgslErrorToRustLineCol(block, wgslLine, wgslCol) {
    if (wgslLine === 1) {
        const col = block.startCol + Math.max(0, (wgslCol ?? 1) - 1);
        return { line: block.startLine, col: Math.max(1, col) };
    }
    if (wgslLine !== undefined && wgslLine > 1) {
        return { line: block.startLine + (wgslLine - 1), col: Math.max(1, wgslCol ?? 1) };
    }
    return { line: Math.max(1, block.callLine), col: Math.max(1, block.callCol) };
}
function computeTokenSpanEnd(rustLines, line1, col1) {
    const line = rustLines[line1 - 1];
    if (!line)
        return col1 + 1;
    const startIdx = Math.min(Math.max(0, col1 - 1), line.length);
    if (startIdx >= line.length)
        return col1 + 1;
    let endIdx = startIdx + 1;
    if (isAsciiAlnumOrUnderscore(line.charCodeAt(startIdx))) {
        while (endIdx < line.length && isAsciiAlnumOrUnderscore(line.charCodeAt(endIdx))) {
            endIdx += 1;
        }
    }
    return Math.max(col1 + 1, endIdx + 1);
}
/**
 * Validate all `PixelShader::new(...)`, `RenderShader::new(...)`, and
 * `ComputeShader::new(...)` blocks in `code` using `validateFn` (backed by
 * `hipparchia-wasm`) and return structured diagnostics mapped to the Rust
 * file's 1-based lines & columns.
 */
export function buildWgslDiagnostics(code, filename, validateFn) {
    const blocks = extractWgslBlocks(code);
    if (blocks.length === 0)
        return [];
    const rustLines = code.split("\n");
    const diags = [];
    for (const block of blocks) {
        if (block.wgslSource.trim().length === 0)
            continue;
        const uniformsSpec = block.uniforms.map((u) => `${u.name}:${u.wgslType}`).join("\n");
        const buffersSpec = block.buffers
            .map((b) => `${b.name}:${b.elemType}:${b.writable ? "rw" : "r"}`)
            .join("\n");
        const texturesSpec = block.textures
            .map((t) => `${t.name}:${t.writable ? "rw" : "r"}`)
            .join("\n");
        const err = validateFn(block.wgslSource, uniformsSpec, {
            kind: block.kind,
            buffersSpec,
            texturesSpec,
        });
        if (!err)
            continue;
        const mapped = mapWgslErrorToRustLineCol(block, err.line, err.column);
        const colEnd = computeTokenSpanEnd(rustLines, mapped.line, mapped.col);
        diags.push({
            severity: "error",
            code: "WGSL",
            message: err.message,
            label: null,
            file: filename,
            line: mapped.line,
            col: mapped.col,
            colEnd,
        });
    }
    return diags;
}
/**
 * Merge rustc compiler diagnostics and live WGSL diagnostics in desktop order
 * (errors ahead of warnings, then line & column).
 */
export function mergeDiagnostics(compilerDiags, wgslDiags) {
    const out = [...compilerDiags, ...wgslDiags];
    out.sort((a, b) => {
        const sevA = a.severity === "error" ? 0 : 1;
        const sevB = b.severity === "error" ? 0 : 1;
        if (sevA !== sevB)
            return sevA - sevB;
        if (a.line !== b.line)
            return a.line - b.line;
        return a.col - b.col;
    });
    return out;
}
