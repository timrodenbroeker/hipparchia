#!/usr/bin/env node
// Single build-time completion catalogue generator for both the desktop editor
// (`crates/hipparchia-editor/src/completion_catalogue.rs`) and the web editor
// (`web/editor/src/completion_catalogue.ts`).
//
// Sources of truth:
//   - crates/hipparchia-sketch/src/lib.rs   (prelude signatures, docstrings, enums, traits, structs)
//   - docs/content/reference/*.md           (YAML front matter: category, description, arguments + WGSL tables)
//   - crates/hipparchia-core/src/shader.rs  (BUILTIN_HELPER_NAMES, BUILTIN_UNIFORM_FIELDS, _HpUniforms, canvas)
//   - crates/hipparchia-core/src/shader_lib.wgsl (all built-in WGSL helper signatures)
//
// Usage:
//   node scripts/generate-completions.mjs          # regenerate both files if changed
//   node scripts/generate-completions.mjs --check  # exit non-zero if either file is out of sync

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

const SKETCH_LIB_PATH = path.join(REPO_ROOT, "crates", "hipparchia-sketch", "src", "lib.rs");
const REFERENCE_DIR = path.join(REPO_ROOT, "docs", "content", "reference");
const SHADER_RS_PATH = path.join(REPO_ROOT, "crates", "hipparchia-core", "src", "shader.rs");
const SHADER_LIB_WGSL_PATH = path.join(REPO_ROOT, "crates", "hipparchia-core", "src", "shader_lib.wgsl");

const RUST_OUTPUT_PATH = path.join(
  REPO_ROOT,
  "crates",
  "hipparchia-editor",
  "src",
  "completion_catalogue.rs",
);
const TS_OUTPUT_PATH = path.join(
  REPO_ROOT,
  "web",
  "editor",
  "src",
  "completion_catalogue.ts",
);
const RUST_COACH_OUTPUT_PATH = path.join(
  REPO_ROOT,
  "crates",
  "hipparchia-editor",
  "src",
  "coach_catalogue.rs",
);
const TS_COACH_OUTPUT_PATH = path.join(
  REPO_ROOT,
  "web",
  "editor",
  "src",
  "coach_catalogue.ts",
);
const DOCS_REFERENCE_BASE_URL = "https://timrodenbroeker.github.io/hipparchia/reference/";

function normalizeNewlines(s) {
  return s.replace(/\r\n/g, "\n");
}

function cleanDocText(raw) {
  return raw
    .replace(/\[`([^`]+)`\]/g, "`$1`")
    .replace(/\s+/g, " ")
    .trim();
}

function firstSentence(text) {
  const cleaned = cleanDocText(text);
  if (!cleaned) return "";
  // Split at first sentence-ending period followed by space/end, avoiding abbreviations or ranges like `0..=127`
  const match = /^(.+?[.!?])(?:\s|$)/.exec(cleaned);
  if (match && match[1].length >= 16) {
    return match[1];
  }
  return cleaned;
}

function unquoteYaml(val) {
  const t = val.trim();
  if (t.length >= 2 && ((t.startsWith('"') && t.endsWith('"')) || (t.startsWith("'") && t.endsWith("'")))) {
    if (t.startsWith('"')) {
      try {
        return JSON.parse(t);
      } catch {
        return t.slice(1, -1);
      }
    }
    return t.slice(1, -1);
  }
  return t;
}

export function parseReferenceFrontMatter(markdown) {
  const normalized = normalizeNewlines(markdown);
  const fmMatch = /^---\n([\s\S]*?)\n---/.exec(normalized);
  if (!fmMatch) return null;
  const fm = fmMatch[1];

  const entry = {
    title: "",
    category: "",
    description: "",
    arguments: [],
  };

  const lines = fm.split("\n");
  let inArgs = false;
  let currentArg = null;

  for (const line of lines) {
    if (inArgs) {
      const itemMatch = /^\s*-\s+([a-zA-Z0-9_]+):\s*(.*)$/.exec(line);
      if (itemMatch) {
        if (currentArg) entry.arguments.push(currentArg);
        currentArg = { name: "", typ: "", desc: "" };
        currentArg[itemMatch[1]] = unquoteYaml(itemMatch[2]);
        continue;
      }
      const fieldMatch = /^\s{4,}([a-zA-Z0-9_]+):\s*(.*)$/.exec(line);
      if (fieldMatch && currentArg) {
        currentArg[fieldMatch[1]] = unquoteYaml(fieldMatch[2]);
        continue;
      }
      if (/^\S/.test(line)) {
        if (currentArg) {
          entry.arguments.push(currentArg);
          currentArg = null;
        }
        inArgs = false;
      } else {
        continue;
      }
    }

    const kv = /^([a-zA-Z0-9_]+):\s*(.*)$/.exec(line);
    if (!kv) continue;
    const [, key, rawVal] = kv;
    if (key === "arguments") {
      inArgs = true;
      continue;
    }
    if (key === "title" || key === "category" || key === "description") {
      entry[key] = unquoteYaml(rawVal);
    }
  }
  if (currentArg) {
    entry.arguments.push(currentArg);
  }
  return entry;
}

export function parseReferenceBody(markdown) {
  const normalized = normalizeNewlines(markdown);
  const body = normalized.replace(/^---\n[\s\S]*?\n---\s*/, "").trim();
  if (!body) return "";
  // Keep a concise excerpt (max ~520 chars) for BM25 indexing & prompt grounding
  // without bloating the embedded corpus with long tables already on the API card.
  const compact = body.replace(/\n{3,}/g, "\n\n").trim();
  if (compact.length <= 520) return compact;
  const cut = compact.slice(0, 520);
  const lastBreak = Math.max(cut.lastIndexOf("\n\n"), cut.lastIndexOf("\n"), cut.lastIndexOf(" "));
  return (lastBreak > 240 ? cut.slice(0, lastBreak) : cut).trimEnd() + "...";
}

export function parseReferenceDocs(referenceDir = REFERENCE_DIR) {
  const byTitle = new Map();
  const refPages = [];
  let pixelShaderMd = "";
  for (const fname of fs.readdirSync(referenceDir).sort()) {
    if (!fname.endsWith(".md") || fname === "_index.md") continue;
    const full = path.join(referenceDir, fname);
    const content = fs.readFileSync(full, "utf8");
    if (fname === "pixel_shader.md") {
      pixelShaderMd = content;
    }
    const parsed = parseReferenceFrontMatter(content);
    if (parsed && parsed.title) {
      byTitle.set(parsed.title, parsed);
      const slug = fname.slice(0, -3);
      const argSummary = parsed.arguments
        .map((a) => {
          const typPart = a.typ ? `: ${a.typ}` : "";
          const descPart = a.desc ? ` (${cleanDocText(a.desc)})` : "";
          return `${a.name}${typPart}${descPart}`;
        })
        .join(", ");
      refPages.push({
        slug,
        title: parsed.title,
        category: parsed.category || "Reference",
        description: cleanDocText(parsed.description || ""),
        arguments: argSummary,
        body: parseReferenceBody(content),
        url: `${DOCS_REFERENCE_BASE_URL}${slug}/`,
      });
    }
  }

  // Parse WGSL helper & uniform descriptions from pixel_shader.md tables
  const wgslDocs = new Map();
  const uniformDocs = new Map();
  if (pixelShaderMd) {
    const lines = normalizeNewlines(pixelShaderMd).split("\n");
    let currentCategory = "WGSL";
    for (const line of lines) {
      const h3 = /^###\s+(.+)$/.exec(line);
      if (h3) {
        currentCategory = h3[1].trim();
        continue;
      }
      const h2 = /^##\s+(.+)$/.exec(line);
      if (h2) {
        currentCategory = h2[1].trim();
        continue;
      }
      // Uniform row: | `u.resolution` | `vec2f` | Description |
      const uMatch = /^\|\s*`u\.([a-zA-Z0-9_]+)`\s*\|\s*`([^`]+)`\s*\|\s*(.+?)\s*\|$/.exec(line);
      if (uMatch) {
        uniformDocs.set(uMatch[1], {
          type: uMatch[2].trim(),
          doc: cleanDocText(uMatch[3]),
        });
        continue;
      }
      // Helper row: | `fn_name(...) -> ...` | Description |
      const hMatch = /^\|\s*`([a-zA-Z0-9_]+)\([^`]*\)[^`]*`\s*\|\s*(.+?)\s*\|$/.exec(line);
      if (hMatch) {
        wgslDocs.set(hMatch[1], {
          category: simplifyWgslCategory(currentCategory),
          doc: cleanDocText(hMatch[2]),
        });
      }
    }
  }

  return { byTitle, refPages, wgslDocs, uniformDocs };
}

function simplifyWgslCategory(heading) {
  const lower = heading.toLowerCase();
  if (lower.includes("canvas")) return "WGSL canvas";
  if (lower.includes("texture")) return "WGSL texture";
  if (lower.includes("hash")) return "WGSL hash";
  if (lower.includes("fractal") || lower.includes("loop")) return "WGSL fractal";
  if (lower.includes("noise")) return "WGSL noise";
  if (lower.includes("boolean")) return "WGSL SDF ops";
  if (lower.includes("space")) return "WGSL SDF space";
  if (lower.includes("signed distance") || lower.includes("sdf")) return "WGSL SDF";
  if (lower.includes("math") || lower.includes("easing")) return "WGSL math";
  return "WGSL";
}

function collectPrecedingDoc(lines, declLineIdx) {
  const docLines = [];
  let i = declLineIdx - 1;
  while (i >= 0) {
    const trimmed = lines[i].trim();
    if (trimmed.startsWith("///")) {
      docLines.push(trimmed.slice(3).trim());
      i -= 1;
    } else if (trimmed.startsWith("#[")) {
      i -= 1;
    } else {
      break;
    }
  }
  docLines.reverse();
  return cleanDocText(docLines.join(" "));
}

function findMatchingBrace(lines, startLineIdx) {
  let depth = 0;
  let started = false;
  for (let i = startLineIdx; i < lines.length; i++) {
    for (const ch of lines[i]) {
      if (ch === "{") {
        depth += 1;
        started = true;
      } else if (ch === "}") {
        depth -= 1;
        if (started && depth === 0) {
          return i;
        }
      }
    }
  }
  return lines.length - 1;
}

function readFnSignature(lines, startLineIdx) {
  let combined = "";
  for (let i = startLineIdx; i < lines.length; i++) {
    const line = lines[i].trim();
    combined += (combined ? " " : "") + line;
    if (line.includes("{") || line.endsWith(";")) {
      break;
    }
  }
  // Strip body `{ ...` or trailing `;` and `where ...` clause
  let sig = combined.replace(/\{[\s\S]*$/, "").replace(/;$/, "").trim();
  sig = sig.replace(/^pub\s+/, "");
  sig = sig.replace(/\s+where\s+[\s\S]*$/, "").trim();
  sig = sig.replace(/\s+/g, " ");
  sig = sig.replace(/\(\s+/g, "(").replace(/\s+\)/g, ")").replace(/,\s*\)/g, ")");
  return sig;
}

export function parseSketchLib(source) {
  const normalized = normalizeNewlines(source);
  const lines = normalized.split("\n");

  // 1. Extract prelude symbol names
  const preludeMatch = /pub mod prelude\s*\{([\s\S]*?)\n\}/.exec(normalized);
  if (!preludeMatch) {
    throw new Error("Could not find `pub mod prelude { ... }` in hipparchia-sketch/src/lib.rs");
  }
  const preludeNames = new Set();
  for (const stmt of preludeMatch[1].split(";")) {
    const trimmed = stmt.trim();
    if (!trimmed.startsWith("pub use ")) continue;
    const braceStart = trimmed.indexOf("{");
    const braceEnd = trimmed.lastIndexOf("}");
    if (braceStart !== -1 && braceEnd !== -1) {
      for (const item of trimmed.slice(braceStart + 1, braceEnd).split(",")) {
        const name = item.trim();
        if (name) preludeNames.add(name);
      }
    }
  }

  const symbols = new Map();
  const enumVariants = [];
  const methods = [];

  let braceDepth = 0;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();

    if (braceDepth === 0) {
      // pub const NAME: TYPE = VAL;
      const constMatch = /^pub const ([A-Z0-9_]+):\s*([^=]+?)\s*=\s*([^;]+);/.exec(trimmed);
      if (constMatch) {
        const [, name, ty, val] = constMatch;
        symbols.set(name, {
          label: name,
          kind: "const",
          signature: `const ${name}: ${ty.trim()} = ${val.trim()}`,
          doc: collectPrecedingDoc(lines, i),
        });
      }

      // pub type List<T> = Vec<T>;
      const typeMatch = /^pub type ([A-Za-z0-9_]+)(<[^>]+>)?\s*=\s*([^;]+);/.exec(trimmed);
      if (typeMatch) {
        const [, name, generics = "", rhs] = typeMatch;
        symbols.set(name, {
          label: name,
          kind: "type",
          signature: `type ${name}${generics} = ${rhs.trim()}`,
          doc: collectPrecedingDoc(lines, i),
        });
      }

      // pub fn name(...)
      const fnMatch = /^pub fn ([a-zA-Z0-9_]+)/.exec(trimmed);
      if (fnMatch) {
        const name = fnMatch[1];
        symbols.set(name, {
          label: name,
          kind: "fn",
          signature: readFnSignature(lines, i),
          doc: collectPrecedingDoc(lines, i),
        });
      }

      // macro_rules! name
      const macroMatch = /^macro_rules!\s+([a-zA-Z0-9_]+)/.exec(trimmed);
      if (macroMatch) {
        const name = macroMatch[1];
        const sig =
          name === "sketch"
            ? "sketch!(Name); | sketch!(fn draw);"
            : name === "list"
              ? "list![item1, item2, ...]"
              : `${name}!(...)`;
        symbols.set(name, {
          label: `${name}!`,
          preludeName: name,
          kind: "macro",
          signature: sig,
          doc: collectPrecedingDoc(lines, i),
        });
      }

      // pub enum Name { ... }
      const enumMatch = /^pub enum ([A-Za-z0-9_]+)/.exec(trimmed);
      if (enumMatch) {
        const enumName = enumMatch[1];
        const enumDoc = collectPrecedingDoc(lines, i);
        symbols.set(enumName, {
          label: enumName,
          kind: "enum",
          signature: `enum ${enumName}`,
          doc: enumDoc,
        });
        const endIdx = findMatchingBrace(lines, i);
        for (let j = i + 1; j < endIdx; j++) {
          const vLine = lines[j].trim();
          if (!vLine || vLine.startsWith("//")) continue;
          const vMatch = /^([A-Z][A-Za-z0-9_]*)(\([^)]*\))?(?:\s*=\s*[^,]+)?,/.exec(vLine);
          if (vMatch) {
            const [, vName, tupleArgs = ""] = vMatch;
            const vDoc = collectPrecedingDoc(lines, j);
            enumVariants.push({
              owner: enumName,
              label: vName,
              kind: "variant",
              signature: `${enumName}::${vName}${tupleArgs}`,
              doc: vDoc || `Variant of ${enumName}.`,
            });
          }
        }
      }

      // pub struct Name
      const structMatch = /^pub struct ([A-Za-z0-9_]+)/.exec(trimmed);
      if (structMatch) {
        const structName = structMatch[1];
        symbols.set(structName, {
          label: structName,
          kind: "struct",
          signature: `struct ${structName}`,
          doc: collectPrecedingDoc(lines, i),
        });
      }

      // impl PixelShader { ... }
      const implMatch = /^impl\s+([A-Z][A-Za-z0-9_]*)\s*\{/.exec(trimmed);
      if (implMatch) {
        const owner = implMatch[1];
        const endIdx = findMatchingBrace(lines, i);
        for (let j = i + 1; j < endIdx; j++) {
          const mLine = lines[j].trim();
          const mMatch = /^pub fn ([a-zA-Z0-9_]+)/.exec(mLine);
          if (mMatch) {
            const mName = mMatch[1];
            const sig = readFnSignature(lines, j);
            const isStatic = !/\(&?(?:mut\s+)?self\b/.test(sig);
            methods.push({
              owner,
              label: mName,
              kind: isStatic ? "fn" : "method",
              isStatic,
              signature: isStatic ? `${owner}::${sig.replace(/^fn\s+/, "")}` : sig,
              doc: collectPrecedingDoc(lines, j),
            });
          }
        }
      }

      // pub trait Name { ... }
      const traitMatch = /^pub trait ([A-Za-z0-9_]+)(<[^>]+>)?/.exec(trimmed);
      if (traitMatch) {
        const traitName = traitMatch[1];
        const generics = traitMatch[2] || "";
        symbols.set(traitName, {
          label: traitName,
          kind: "trait",
          signature: `trait ${traitName}${generics}`,
          doc: collectPrecedingDoc(lines, i),
        });
        const endIdx = findMatchingBrace(lines, i);
        for (let j = i + 1; j < endIdx; j++) {
          const mLine = lines[j].trim();
          const mMatch = /^fn ([a-zA-Z0-9_]+)/.exec(mLine);
          if (mMatch) {
            const mName = mMatch[1];
            const sig = readFnSignature(lines, j);
            const owner =
              traitName === "ListExt"
                ? "List"
                : traitName === "ThingListExt"
                  ? "ThingList"
                  : traitName;
            methods.push({
              owner,
              label: mName,
              kind: "method",
              isStatic: false,
              signature: sig,
              doc: collectPrecedingDoc(lines, j),
            });
          }
        }
      }
    }

    // Track top-level brace depth (ignoring strings/comments crudely is fine for sketch lib.rs)
    for (const ch of line) {
      if (ch === "{") braceDepth += 1;
      else if (ch === "}") braceDepth = Math.max(0, braceDepth - 1);
    }
  }

  // Shader, buffer, and value types derive Default
  const defaultTypes = [
    ["PixelShader", "Empty pass-through placeholder shader (for #[derive(Default)] sketch fields)."],
    ["RenderShader", "Empty placeholder render shader (for #[derive(Default)] sketch fields)."],
    ["ComputeShader", "Empty placeholder compute shader (for #[derive(Default)] sketch fields)."],
    ["Buffer", "Empty placeholder GPU storage buffer (for #[derive(Default)] sketch fields)."],
    ["Texture", "Empty placeholder GPU texture (for #[derive(Default)] sketch fields)."],
    ["Float", "Zero scalar Float(0.0)."],
    ["Float2", "Zero 2D vector (0.0, 0.0)."],
    ["Float3", "Zero 3D vector (0.0, 0.0, 0.0)."],
    ["Float4", "Zero 4D vector (0.0, 0.0, 0.0, 0.0)."],
    ["Matrix2", "Zero 2x2 matrix."],
    ["Matrix3", "Zero 3x3 matrix."],
    ["Matrix4", "Zero 4x4 matrix."],
  ];
  for (const [owner, doc] of defaultTypes) {
    methods.push({
      owner,
      label: "default",
      kind: "fn",
      isStatic: true,
      signature: `${owner}::default() -> ${owner}`,
      doc,
    });
  }

  // Verify every prelude symbol was extracted
  const missing = [...preludeNames].filter((name) => !symbols.has(name));
  if (missing.length > 0) {
    throw new Error(`Prelude symbols missing from parser: ${missing.join(", ")}`);
  }

  return { preludeNames, symbols, enumVariants, methods };
}

export function parseShaderSources(shaderRs, shaderLibWgsl) {
  const rs = normalizeNewlines(shaderRs);
  const wgsl = normalizeNewlines(shaderLibWgsl);

  // BUILTIN_HELPER_NAMES
  const helperBlock = /pub const BUILTIN_HELPER_NAMES:\s*&\[&str\]\s*=\s*&\[([\s\S]*?)\];/.exec(rs);
  if (!helperBlock) {
    throw new Error("Could not find BUILTIN_HELPER_NAMES in crates/hipparchia-core/src/shader.rs");
  }
  const helperNames = [];
  for (const m of helperBlock[1].matchAll(/"([a-zA-Z0-9_]+)"/g)) {
    helperNames.push(m[1]);
  }

  // BUILTIN_UNIFORM_FIELDS
  const uniformBlock = /const BUILTIN_UNIFORM_FIELDS:\s*&\[&str\]\s*=\s*&\[([\s\S]*?)\];/.exec(rs);
  if (!uniformBlock) {
    throw new Error("Could not find BUILTIN_UNIFORM_FIELDS in crates/hipparchia-core/src/shader.rs");
  }
  const uniformNames = [];
  for (const m of uniformBlock[1].matchAll(/"([a-zA-Z0-9_]+)"/g)) {
    uniformNames.push(m[1]);
  }

  // Extract uniform field types from wrap_wgsl
  const uniformTypes = new Map();
  for (const m of rs.matchAll(/code\.push_str\("\s+([a-zA-Z0-9_]+):\s*([a-zA-Z0-9_]+),\\n"\);/g)) {
    uniformTypes.set(m[1], m[2]);
  }

  // Extract canvas(...) signature from wrap_wgsl
  const wgslSignatures = new Map();
  const canvasMatch = /code\.push_str\("(fn canvas\([^)]*\)\s*->\s*[a-zA-Z0-9_]+)\s*\{\\n"\);/.exec(rs);
  if (canvasMatch) {
    wgslSignatures.set("canvas", canvasMatch[1]);
  }

  // Extract all fn signatures from shader_lib.wgsl
  for (const m of wgsl.matchAll(/^fn\s+([a-zA-Z0-9_]+)\(([^)]*)\)\s*->\s*([a-zA-Z0-9_]+)\s*\{/gm)) {
    const [, name, params, ret] = m;
    if (name.startsWith("_hp_")) continue;
    const cleanParams = params.replace(/\s+/g, " ").trim();
    wgslSignatures.set(name, `fn ${name}(${cleanParams}) -> ${ret}`);
  }

  // Verify every BUILTIN_HELPER_NAMES entry has a signature
  const missingHelpers = helperNames.filter((n) => !wgslSignatures.has(n));
  if (missingHelpers.length > 0) {
    throw new Error(`WGSL helpers missing signatures: ${missingHelpers.join(", ")}`);
  }

  const missingUniformTypes = uniformNames.filter((n) => !uniformTypes.has(n));
  if (missingUniformTypes.length > 0) {
    throw new Error(`WGSL uniforms missing types: ${missingUniformTypes.join(", ")}`);
  }

  return { helperNames, wgslSignatures, uniformNames, uniformTypes };
}

const STANDARD_VEC_METHODS = [
  { label: "iter", signature: "fn iter(&self) -> Iter<'_, T>", doc: "Iterate over shared references to items in the list." },
  { label: "iter_mut", signature: "fn iter_mut(&mut self) -> IterMut<'_, T>", doc: "Iterate over mutable references to items in the list." },
  { label: "len", signature: "fn len(&self) -> usize", doc: "Return the number of items in the list." },
  { label: "is_empty", signature: "fn is_empty(&self) -> bool", doc: "Return true if the list contains no items." },
  { label: "push", signature: "fn push(&mut self, value: T)", doc: "Append an item to the end of the list." },
  { label: "pop", signature: "fn pop(&mut self) -> Option<T>", doc: "Remove and return the last item, or None if empty." },
  { label: "clear", signature: "fn clear(&mut self)", doc: "Remove all items from the list." },
  { label: "retain", signature: "fn retain<F>(&mut self, f: F)", doc: "Keep only the items for which the predicate returns true." },
];

const RUST_KEYWORDS = [
  ["let", "let name = value;", "Bind an immutable local variable."],
  ["mut", "let mut name = value;", "Mark a variable or reference as mutable."],
  ["fn", "fn name(args) -> Ret { ... }", "Define a function or method."],
  ["for", "for item in iter { ... }", "Loop over a range or collection."],
  ["if", "if cond { ... }", "Conditional branch."],
  ["else", "else { ... }", "Alternative branch of an if expression."],
  ["match", "match value { ... }", "Pattern match on a value or enum."],
  ["while", "while cond { ... }", "Loop while a condition is true."],
  ["loop", "loop { ... }", "Infinite loop (exit with break)."],
  ["return", "return value;", "Return early from a function."],
  ["struct", "struct Name { field: Type }", "Define a custom data structure."],
  ["enum", "enum Name { VariantA, VariantB }", "Define an enumeration type."],
  ["impl", "impl Trait for Type { ... }", "Implement methods or a trait for a type."],
  ["use", "use hipparchia::prelude::*;", "Bring items into scope."],
  ["const", "const NAME: Type = value;", "Define a compile-time constant."],
  ["true", "true: bool", "Boolean true literal."],
  ["false", "false: bool", "Boolean false literal."],
  ["self", "self", "The current Sketch or struct instance."],
  ["Self", "Self", "The implementing type inside an impl block."],
];

const WGSL_TYPES = [
  ["f32", "f32", "32-bit floating-point scalar."],
  ["i32", "i32", "32-bit signed integer scalar."],
  ["u32", "u32", "32-bit unsigned integer scalar."],
  ["bool", "bool", "Boolean scalar (true or false)."],
  ["vec2f", "vec2f(x: f32, y: f32)", "2-component f32 vector."],
  ["vec3f", "vec3f(x: f32, y: f32, z: f32)", "3-component f32 vector."],
  ["vec4f", "vec4f(x: f32, y: f32, z: f32, w: f32)", "4-component f32 vector (RGBA color or 3D clip-space position)."],
  ["vec2i", "vec2i(x: i32, y: i32)", "2-component i32 vector."],
  ["vec3i", "vec3i(x: i32, y: i32, z: i32)", "3-component i32 vector."],
  ["vec4i", "vec4i(x: i32, y: i32, z: i32, w: i32)", "4-component i32 vector."],
  ["vec2u", "vec2u(x: u32, y: u32)", "2-component u32 vector."],
  ["vec3u", "vec3u(x: u32, y: u32, z: u32)", "3-component u32 vector (used for ComputeShader `id: vec3u`)."],
  ["vec4u", "vec4u(x: u32, y: u32, z: u32, w: u32)", "4-component u32 vector."],
  ["mat2x2f", "mat2x2f", "2x2 f32 matrix."],
  ["mat3x3f", "mat3x3f", "3x3 f32 matrix."],
  ["mat4x4f", "mat4x4f", "4x4 f32 matrix."],
  ["Vertex", "Vertex(pos[, Varyings(...)])", "Return type of RenderShader `fn vertex(index: u32, instance: u32) -> Vertex` (`vec2f` canvas pixels or `vec4f` 3D clip space)."],
];

const WGSL_BUILTINS = [
  ["smoothstep", "fn smoothstep(low: T, high: T, x: T) -> T", "Smooth Hermite interpolation in [0, 1] between low and high."],
  ["mix", "fn mix(a: T, b: T, t: T) -> T", "Linear interpolation between a and b by t."],
  ["clamp", "fn clamp(x: T, low: T, high: T) -> T", "Restrict x to the range [low, high]."],
  ["step", "fn step(edge: T, x: T) -> T", "Return 0.0 if x < edge, else 1.0."],
  ["fract", "fn fract(x: T) -> T", "Fractional part of x: x - floor(x)."],
  ["floor", "fn floor(x: T) -> T", "Largest integer less than or equal to x."],
  ["ceil", "fn ceil(x: T) -> T", "Smallest integer greater than or equal to x."],
  ["round", "fn round(x: T) -> T", "Round x to the nearest integer."],
  ["abs", "fn abs(x: T) -> T", "Absolute value of x."],
  ["sign", "fn sign(x: T) -> T", "Sign of x (-1.0, 0.0, or 1.0)."],
  ["min", "fn min(a: T, b: T) -> T", "Component-wise minimum of a and b."],
  ["max", "fn max(a: T, b: T) -> T", "Component-wise maximum of a and b."],
  ["dot", "fn dot(a: vecN<f32>, b: vecN<f32>) -> f32", "Dot product of two vectors."],
  ["cross", "fn cross(a: vec3f, b: vec3f) -> vec3f", "Cross product of two 3D vectors."],
  ["length", "fn length(v: vecN<f32>) -> f32", "Euclidean length of vector v."],
  ["distance", "fn distance(a: vecN<f32>, b: vecN<f32>) -> f32", "Euclidean distance between points a and b."],
  ["normalize", "fn normalize(v: vecN<f32>) -> vecN<f32>", "Unit-length vector in the direction of v."],
  ["reflect", "fn reflect(i: vecN<f32>, n: vecN<f32>) -> vecN<f32>", "Reflection of incident vector i across normal n."],
  ["sin", "fn sin(x: T) -> T", "Sine of x in radians."],
  ["cos", "fn cos(x: T) -> T", "Cosine of x in radians."],
  ["tan", "fn tan(x: T) -> T", "Tangent of x in radians."],
  ["asin", "fn asin(x: T) -> T", "Arc sine of x in radians."],
  ["acos", "fn acos(x: T) -> T", "Arc cosine of x in radians."],
  ["atan", "fn atan(x: T) -> T", "Arc tangent of x in radians."],
  ["atan2", "fn atan2(y: T, x: T) -> T", "Two-argument arc tangent of y/x in radians."],
  ["pow", "fn pow(x: T, y: T) -> T", "Raise x to the power y."],
  ["sqrt", "fn sqrt(x: T) -> T", "Square root of x."],
  ["exp", "fn exp(x: T) -> T", "Natural exponential e^x."],
  ["exp2", "fn exp2(x: T) -> T", "Base-2 exponential 2^x."],
  ["log", "fn log(x: T) -> T", "Natural logarithm ln(x)."],
  ["log2", "fn log2(x: T) -> T", "Base-2 logarithm of x."],
  ["select", "fn select(f: T, t: T, cond: bool) -> T", "Return t when cond is true, otherwise f."],
  ["saturate", "fn saturate(x: T) -> T", "Clamp x to [0.0, 1.0]."],
  ["degrees", "fn degrees(rad: T) -> T", "Convert radians to degrees."],
  ["radians", "fn radians(deg: T) -> T", "Convert degrees to radians."],
  ["fma", "fn fma(a: T, b: T, c: T) -> T", "Fused multiply-add: a * b + c."],
];

const WGSL_KEYWORDS = [
  ["fn", "fn name(params) -> Ret { ... }", "Declare a WGSL function."],
  ["let", "let name = expr;", "Immutable WGSL value binding."],
  ["var", "var name: f32 = 0.0;", "Mutable WGSL variable."],
  ["const", "const NAME: f32 = 1.0;", "Compile-time WGSL constant."],
  ["return", "return expr;", "Return a value from a WGSL function."],
  ["if", "if (cond) { ... }", "WGSL conditional branch."],
  ["else", "else { ... }", "WGSL alternative branch."],
  ["for", "for (var i: i32 = 0; i < n; i = i + 1) { ... }", "WGSL for loop."],
  ["while", "while (cond) { ... }", "WGSL while loop."],
  ["loop", "loop { ... }", "WGSL loop statement."],
  ["struct", "struct Name { field: f32 }", "Declare a WGSL struct type."],
  ["true", "true: bool", "WGSL boolean true literal."],
  ["false", "false: bool", "WGSL boolean false literal."],
];

const REF_DOC_ALIAS = new Map([
  ["Float2", "Vec2"],
  ["Float3", "Vec3"],
  ["Float4", "Vec4"],
  ["Float2x2", "Matrix2"],
  ["Float3x3", "Matrix3"],
  ["Float4x4", "Matrix4"],
]);

function lookupRefDoc(byTitle, name) {
  return byTitle.get(name) || byTitle.get(REF_DOC_ALIAS.get(name));
}

function formatArgDetails(refDoc) {
  if (!refDoc) return "";
  const parts = [];
  if (refDoc.description) {
    parts.push(cleanDocText(refDoc.description));
  }
  if (refDoc.arguments && refDoc.arguments.length > 0) {
    const argLines = refDoc.arguments.map((a) => {
      const typPart = a.typ ? `: ${a.typ}` : "";
      const descPart = a.desc ? ` - ${cleanDocText(a.desc)}` : "";
      return `  ${a.name}${typPart}${descPart}`;
    });
    parts.push(`Arguments:\n${argLines.join("\n")}`);
  }
  return parts.join("\n");
}

export function buildCatalogue() {
  const sketchSrc = fs.readFileSync(SKETCH_LIB_PATH, "utf8");
  const shaderRs = fs.readFileSync(SHADER_RS_PATH, "utf8");
  const shaderLibWgsl = fs.readFileSync(SHADER_LIB_WGSL_PATH, "utf8");

  const { preludeNames, symbols, enumVariants, methods } = parseSketchLib(sketchSrc);
  const { byTitle, refPages, wgslDocs, uniformDocs } = parseReferenceDocs(REFERENCE_DIR);
  const { helperNames, wgslSignatures, uniformNames, uniformTypes } = parseShaderSources(
    shaderRs,
    shaderLibWgsl,
  );

  // 1. Rust top-level prelude items
  const rustItems = [];
  const sortedPrelude = [...preludeNames].sort();
  for (const name of sortedPrelude) {
    const sym = symbols.get(name);
    const refDoc = lookupRefDoc(byTitle, sym.label) || lookupRefDoc(byTitle, name);
    const doc = firstSentence(sym.doc || refDoc?.description || "");
    const fullDetails = formatArgDetails(refDoc) || cleanDocText(sym.doc || "");
    const details = fullDetails === doc ? "" : fullDetails;
    const category = refDoc?.category || "Prelude";
    rustItems.push({
      label: sym.label,
      insert: sym.label,
      kind: sym.kind,
      signature: sym.signature,
      doc,
      details,
      category,
    });
  }

  for (const [kw, sig, doc] of RUST_KEYWORDS) {
    rustItems.push({
      label: kw,
      insert: kw,
      kind: "keyword",
      signature: sig,
      doc,
      details: "",
      category: "Rust",
    });
  }

  // 2. Rust `::` static / enum variant items (owner -> items)
  const rustPathItems = [];
  for (const v of enumVariants) {
    const refDoc = lookupRefDoc(byTitle, v.owner);
    const doc = firstSentence(v.doc);
    const fullDetails = cleanDocText(v.doc);
    rustPathItems.push({
      owner: v.owner,
      label: v.label,
      insert: v.label,
      kind: "variant",
      signature: v.signature,
      doc,
      details: fullDetails === doc ? "" : fullDetails,
      category: refDoc?.category || "Enum",
    });
  }
  for (const m of methods.filter((m) => m.isStatic)) {
    const refDoc = lookupRefDoc(byTitle, m.owner);
    const doc = firstSentence(m.doc);
    const fullDetails = cleanDocText(m.doc);
    rustPathItems.push({
      owner: m.owner,
      label: m.label,
      insert: m.label,
      kind: "fn",
      signature: m.signature,
      doc,
      details: fullDetails === doc ? "" : fullDetails,
      category: refDoc?.category || m.owner,
    });
  }
  rustPathItems.sort((a, b) => a.owner.localeCompare(b.owner) || a.label.localeCompare(b.label));

  // 3. Rust `.` receiver methods (owner -> methods)
  const rustMethodItems = [];
  for (const m of methods.filter((m) => !m.isStatic)) {
    const refDoc = lookupRefDoc(byTitle, m.owner === "ThingList" ? "Thing" : m.owner);
    const doc = firstSentence(m.doc);
    const fullDetails = cleanDocText(m.doc);
    rustMethodItems.push({
      owner: m.owner,
      label: m.label,
      insert: m.label,
      kind: "method",
      signature: m.signature,
      doc,
      details: fullDetails === doc ? "" : fullDetails,
      category: refDoc?.category || m.owner,
    });
  }
  for (const vm of STANDARD_VEC_METHODS) {
    rustMethodItems.push({
      owner: "List",
      label: vm.label,
      insert: vm.label,
      kind: "method",
      signature: vm.signature,
      doc: vm.doc,
      details: "",
      category: "Lists",
    });
  }
  rustMethodItems.sort((a, b) => a.owner.localeCompare(b.owner) || a.label.localeCompare(b.label));

  // 4. WGSL items (entry-point snippets + built-in helpers + WGSL types + WGSL builtins + keywords)
  const wgslItems = [
    {
      label: "shade",
      insert: "fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    return color;\n}",
      kind: "snippet",
      signature: "fn shade(uv: vec2f, color: vec4f) -> vec4f",
      doc: "Entry-point fragment function required by every PixelShader.",
      details:
        "Entry-point fragment function called for every pixel. `uv` is normalized (0..1), `color` is the current canvas pixel.",
      category: "WGSL entry",
    },
    {
      label: "vertex",
      insert: "fn vertex(index: u32, instance: u32) -> Vertex {\n    return Vertex(vec2f(64.0, 64.0));\n}",
      kind: "snippet",
      signature: "fn vertex(index: u32, instance: u32) -> Vertex",
      doc: "Vertex entry-point function required by every RenderShader.",
      details:
        "Return `Vertex(vec2f)` for 2D canvas pixels or `Vertex(vec4f)` for 3D clip space with automatic depth testing; pass `Varyings(...)` as a second argument when `struct Varyings` is declared.",
      category: "WGSL entry",
    },
    {
      label: "fragment",
      insert: "fn fragment(v: Varyings) -> vec4f {\n    return vec4f(1.0);\n}",
      kind: "snippet",
      signature: "fn fragment(v: Varyings) -> vec4f",
      doc: "Fragment entry-point function required by every RenderShader.",
      details:
        "Takes `v: Varyings` when `struct Varyings` is declared, or zero arguments (`fn fragment() -> vec4f`) otherwise. Output RGB is quantized to 128-level greyscale.",
      category: "WGSL entry",
    },
    {
      label: "Varyings",
      insert: "struct Varyings {\n    bright: f32,\n}",
      kind: "snippet",
      signature: "struct Varyings { ... }",
      doc: "Optional inter-stage struct passed from `vertex` to `fragment` in a RenderShader.",
      details:
        "Supports up to 8 scalar/vector fields (`f32`, `i32`, `u32`, `vec2f/3f/4f`, `vec2i/3i/4i`, `vec2u/3u/4u`); integer fields automatically receive `@interpolate(flat)`.",
      category: "WGSL entry",
    },
    {
      label: "main",
      insert: "fn main(id: vec3u) {\n    \n}",
      kind: "snippet",
      signature: "fn main(id: vec3u)",
      doc: "Entry-point compute function required by every ComputeShader.",
      details:
        "Called for every dispatched invocation (`id.x`, `id.y`, `id.z` within the counts passed to `dispatch` / `dispatch_2d` / `dispatch_3d`). Hipparchia supplies `@compute`, workgroup size, and bounds checks automatically.",
      category: "WGSL entry",
    },
  ];

  for (const name of helperNames) {
    const sig = wgslSignatures.get(name);
    const info = wgslDocs.get(name);
    const fullDetails = cleanDocText(info?.doc || `Built-in Hipparchia WGSL helper \`${name}\`.`);
    const doc = firstSentence(fullDetails);
    wgslItems.push({
      label: name,
      insert: name,
      kind: "wgsl_fn",
      signature: sig,
      doc,
      details: fullDetails === doc ? "" : fullDetails,
      category: info?.category || "WGSL",
    });
  }

  for (const [name, sig, doc] of WGSL_TYPES) {
    wgslItems.push({
      label: name,
      insert: name,
      kind: "wgsl_type",
      signature: sig,
      doc,
      details: "",
      category: "WGSL type",
    });
  }

  for (const [name, sig, doc] of WGSL_BUILTINS) {
    wgslItems.push({
      label: name,
      insert: name,
      kind: "wgsl_builtin",
      signature: sig,
      doc,
      details: "",
      category: "WGSL builtin",
    });
  }

  for (const [name, sig, doc] of WGSL_KEYWORDS) {
    wgslItems.push({
      label: name,
      insert: name,
      kind: "keyword",
      signature: sig,
      doc,
      details: "",
      category: "WGSL",
    });
  }

  // 5. WGSL built-in `u.*` uniforms (6 fields)
  const wgslUniforms = uniformNames.map((name) => {
    const ty = uniformTypes.get(name);
    const info = uniformDocs.get(name);
    const fullDetails = cleanDocText(info?.doc || `Built-in shader uniform \`u.${name}\`.`);
    const doc = firstSentence(fullDetails);
    return {
      label: name,
      insert: name,
      kind: "uniform",
      signature: `u.${name}: ${ty}`,
      doc,
      details: fullDetails === doc ? "" : fullDetails,
      category: "Uniform",
    };
  });

  return {
    rustItems,
    rustPathItems,
    rustMethodItems,
    wgslItems,
    wgslUniforms,
    refPages,
  };
}

export function buildCoachApiCard(cat) {
  const lines = [
    "Hipparchia API Card (Rust + WGSL, offline creative coding framework):",
    "Rules: canvas max 128x128; gray 0..=127 (u8) + 1 HighlightColor (`highlight()` sets the fill to the spot color, and calling `fill()` afterward overrides it back to gray); 128 KB GIF budget; `use hipparchia::prelude::*;`; stateful sketches use `#[derive(Default)] struct Name { ... } impl Sketch for Name { fn setup(&mut self) {} fn draw(&mut self) {} } sketch!(Name);` or stateless `fn draw() {} sketch!(fn draw);`; coordinates/sizes are `f32`; trig (`sin`/`cos`/`tan`/`rotate`) uses degrees; shaders use WGSL (not GLSL): `PixelShader` (`fn shade`), `RenderShader` (`fn vertex`/`fn fragment`), `ComputeShader` (`fn main`).",
    "",
    "Rust prelude:",
  ];

  const preludeItems = cat.rustItems.filter(
    (item) =>
      item.kind !== "keyword" &&
      item.kind !== "enum" &&
      item.kind !== "struct" &&
      item.kind !== "trait",
  );
  for (const item of preludeItems) {
    const entry =
      item.label === "highlight"
        ? `${item.signature} // sets fill to spot color; calling fill() afterward overrides it back to gray`
        : item.signature;
    lines.push(`- ${entry}`);
  }

  lines.push("", "Enums & constructors:");
  const pathGroups = new Map();
  for (const p of cat.rustPathItems) {
    if (!pathGroups.has(p.owner)) pathGroups.set(p.owner, []);
    pathGroups.get(p.owner).push(p.kind === "variant" ? p.label : p.signature);
  }
  for (const [owner, entries] of pathGroups) {
    lines.push(`- ${owner}: ${entries.join(", ")}`);
  }

  lines.push("", "Methods (List<T>, Thing, shaders, Buffer, Texture, values):");
  const methodGroups = new Map();
  for (const m of cat.rustMethodItems) {
    if (!methodGroups.has(m.owner)) methodGroups.set(m.owner, []);
    methodGroups.get(m.owner).push(m.signature.replace(/^fn /, ""));
  }
  for (const [owner, entries] of methodGroups) {
    lines.push(`- ${owner}: ${entries.join("; ")}`);
  }

  lines.push(
    "",
    "WGSL shader contract (no `@vertex`/`@fragment`/`@compute`/`@group`/`@binding` attributes):",
    "- PixelShader: `fn shade(uv: vec2f, color: vec4f) -> vec4f`; `canvas(uv)` is PixelShader-only; `.uniform(name, val)` adds `u.<name>` or top-level `<name>` + `<name>_sampler` for `&Texture`.",
    "- RenderShader: optional `struct Varyings { ... }` (<=8 fields, ints auto-flat); `fn vertex(index: u32, instance: u32) -> Vertex` returning `Vertex(vec2f[, Varyings(...)])` for 2D canvas pixels or `Vertex(vec4f[, Varyings(...)])` for 3D clip space (Z in `[0, 1]`, auto depth buffer, `clear_depth()`); `fn fragment([v: Varyings]) -> vec4f`; `.buffer(name, &buf)` binds `var<storage, read> name: array<T>`; `.highlight(HighlightColor::X)` outputs spot color; draw via `draw_points`/`draw_lines`/`draw_triangles`/`draw_quads` (+ `_instanced`).",
    "- ComputeShader: `fn main(id: vec3u)` (invocation count via `dispatch`/`dispatch_2d`/`dispatch_3d`, no barriers/atomics/`var<workgroup>`); `.buffer(name, &buf)` (`read_write`) / `.buffer_read(name, &buf)` (`read`); `.texture(name, &tex)` exposes `name`, `name_sampler`, and `write_<name>(coord: vec2u, gray: f32, highlighted: bool)`; copy result with `texture_to_canvas(&tex)`.",
  );

  lines.push("", "WGSL uniforms (`u`):");
  lines.push(`- ${cat.wgslUniforms.map((u) => u.signature).join(", ")}`);

  lines.push(
    "",
    "WGSL helpers (auto-available in all shaders; `canvas(uv)` is PixelShader-only; `write_<name>(coord: vec2u, gray: f32, highlighted: bool)` is generated for ComputeShader `.texture(name, &tex)`):",
  );
  const wgslGroups = new Map();
  for (const h of cat.wgslItems.filter((item) => item.kind === "wgsl_fn")) {
    const grp = h.category || "WGSL";
    if (!wgslGroups.has(grp)) wgslGroups.set(grp, []);
    wgslGroups.get(grp).push(h.signature.replace(/^fn /, ""));
  }
  for (const [grp, sigs] of wgslGroups) {
    lines.push(`- ${grp}: ${sigs.join("; ")}`);
  }

  return lines.join("\n");
}

export function generateRustCoachCatalogue(cat) {
  const apiCard = buildCoachApiCard(cat);
  const lines = [
    "// @generated by scripts/generate-completions.mjs from:",
    "//   - crates/hipparchia-sketch/src/lib.rs",
    "//   - docs/content/reference/*.md",
    "//   - crates/hipparchia-core/src/shader.rs",
    "//   - crates/hipparchia-core/src/shader_lib.wgsl",
    "// Do not edit by hand; run `node scripts/generate-completions.mjs`.",
    "",
    "/// Compact signature-only Hipparchia API card (~1.3K tokens) for local Coach grounding.",
    `pub const COACH_API_CARD: &str = ${rustStr(apiCard)};`,
    "",
    "/// Reference page entry extracted from `docs/content/reference/*.md` for BM25 retrieval.",
    "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
    "pub struct CoachRefDoc {",
    "    pub slug: &'static str,",
    "    pub title: &'static str,",
    "    pub category: &'static str,",
    "    pub description: &'static str,",
    "    pub arguments: &'static str,",
    "    pub body: &'static str,",
    "    pub url: &'static str,",
    "}",
    "",
    "pub const COACH_REFERENCE_DOCS: &[CoachRefDoc] = &[",
  ];

  for (const doc of cat.refPages) {
    lines.push("    CoachRefDoc {");
    lines.push(`        slug: ${rustStr(doc.slug)},`);
    lines.push(`        title: ${rustStr(doc.title)},`);
    lines.push(`        category: ${rustStr(doc.category)},`);
    lines.push(`        description: ${rustStr(doc.description)},`);
    lines.push(`        arguments: ${rustStr(doc.arguments)},`);
    lines.push(`        body: ${rustStr(doc.body)},`);
    lines.push(`        url: ${rustStr(doc.url)},`);
    lines.push("    },");
  }
  lines.push("];", "");
  return lines.join("\n");
}

export function generateTsCoachCatalogue(cat) {
  const apiCard = buildCoachApiCard(cat);
  const lines = [
    "// @generated by scripts/generate-completions.mjs from:",
    "//   - crates/hipparchia-sketch/src/lib.rs",
    "//   - docs/content/reference/*.md",
    "//   - crates/hipparchia-core/src/shader.rs",
    "//   - crates/hipparchia-core/src/shader_lib.wgsl",
    "// Do not edit by hand; run `node scripts/generate-completions.mjs`.",
    "",
    `export const COACH_API_CARD: string = ${JSON.stringify(apiCard)};`,
    "",
    "export interface CoachRefDoc {",
    "  readonly slug: string;",
    "  readonly title: string;",
    "  readonly category: string;",
    "  readonly description: string;",
    "  readonly arguments: string;",
    "  readonly body: string;",
    "  readonly url: string;",
    "}",
    "",
    `export const COACH_REFERENCE_DOCS: ReadonlyArray<CoachRefDoc> = ${JSON.stringify(cat.refPages, null, 2)};`,
    "",
  ];
  return lines.join("\n");
}

function rustStr(s) {
  return JSON.stringify(s);
}

function rustKindVariant(kind) {
  switch (kind) {
    case "fn":
      return "CompletionKind::Fn";
    case "method":
      return "CompletionKind::Method";
    case "enum":
      return "CompletionKind::Enum";
    case "variant":
      return "CompletionKind::Variant";
    case "struct":
      return "CompletionKind::Struct";
    case "trait":
      return "CompletionKind::Trait";
    case "type":
      return "CompletionKind::Type";
    case "macro":
      return "CompletionKind::Macro";
    case "const":
      return "CompletionKind::Const";
    case "keyword":
      return "CompletionKind::Keyword";
    case "uniform":
      return "CompletionKind::Uniform";
    case "wgsl_fn":
      return "CompletionKind::WgslFn";
    case "wgsl_builtin":
      return "CompletionKind::WgslBuiltin";
    case "wgsl_type":
      return "CompletionKind::WgslType";
    case "snippet":
      return "CompletionKind::Snippet";
    default:
      throw new Error(`Unknown completion kind: ${kind}`);
  }
}

export function generateRustCatalogue(cat) {
  const lines = [
    "// @generated by scripts/generate-completions.mjs from:",
    "//   - crates/hipparchia-sketch/src/lib.rs",
    "//   - docs/content/reference/*.md",
    "//   - crates/hipparchia-core/src/shader.rs",
    "//   - crates/hipparchia-core/src/shader_lib.wgsl",
    "// Do not edit by hand; run `node scripts/generate-completions.mjs`.",
    "",
    "/// Category tag for a completion or documentation entry.",
    "#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]",
    "pub enum CompletionKind {",
    "    Fn,",
    "    Method,",
    "    Enum,",
    "    Variant,",
    "    Struct,",
    "    Trait,",
    "    Type,",
    "    Macro,",
    "    Const,",
    "    Keyword,",
    "    Field,",
    "    Var,",
    "    Uniform,",
    "    WgslFn,",
    "    WgslBuiltin,",
    "    WgslType,",
    "    Snippet,",
    "}",
    "",
    "impl CompletionKind {",
    "    pub const fn badge(self) -> &'static str {",
    "        match self {",
    '            Self::Fn => "fn",',
    '            Self::Method => "meth",',
    '            Self::Enum => "enum",',
    '            Self::Variant => "var",',
    '            Self::Struct => "struct",',
    '            Self::Trait => "trait",',
    '            Self::Type => "type",',
    '            Self::Macro => "macro",',
    '            Self::Const => "const",',
    '            Self::Keyword => "kw",',
    '            Self::Field => "field",',
    '            Self::Var => "let",',
    '            Self::Uniform => "unif",',
    '            Self::WgslFn => "wgsl",',
    '            Self::WgslBuiltin => "std",',
    '            Self::WgslType => "type",',
    '            Self::Snippet => "snip",',
    "        }",
    "    }",
    "}",
    "",
    "/// Static completion catalogue entry embedded at compile time.",
    "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
    "pub struct StaticCompletion {",
    "    pub label: &'static str,",
    "    pub insert: &'static str,",
    "    pub kind: CompletionKind,",
    "    pub signature: &'static str,",
    "    pub doc: &'static str,",
    "    pub details: &'static str,",
    "    pub category: &'static str,",
    "}",
    "",
    "/// Static scoped completion entry (for `Owner::item` paths or `receiver.method`).",
    "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
    "pub struct ScopedCompletion {",
    "    pub owner: &'static str,",
    "    pub item: StaticCompletion,",
    "}",
    "",
  ];

  const emitStatic = (entry, indent = "    ") => [
    `${indent}StaticCompletion {`,
    `${indent}    label: ${rustStr(entry.label)},`,
    `${indent}    insert: ${rustStr(entry.insert)},`,
    `${indent}    kind: ${rustKindVariant(entry.kind)},`,
    `${indent}    signature: ${rustStr(entry.signature)},`,
    `${indent}    doc: ${rustStr(entry.doc)},`,
    `${indent}    details: ${rustStr(entry.details)},`,
    `${indent}    category: ${rustStr(entry.category)},`,
    `${indent}},`,
  ];

  lines.push("pub const RUST_ITEMS: &[StaticCompletion] = &[");
  for (const e of cat.rustItems) {
    lines.push(...emitStatic(e));
  }
  lines.push("];", "");

  lines.push("pub const RUST_PATH_ITEMS: &[ScopedCompletion] = &[");
  for (const e of cat.rustPathItems) {
    lines.push("    ScopedCompletion {");
    lines.push(`        owner: ${rustStr(e.owner)},`);
    lines.push("        item: StaticCompletion {");
    lines.push(`            label: ${rustStr(e.label)},`);
    lines.push(`            insert: ${rustStr(e.insert)},`);
    lines.push(`            kind: ${rustKindVariant(e.kind)},`);
    lines.push(`            signature: ${rustStr(e.signature)},`);
    lines.push(`            doc: ${rustStr(e.doc)},`);
    lines.push(`            details: ${rustStr(e.details)},`);
    lines.push(`            category: ${rustStr(e.category)},`);
    lines.push("        },");
    lines.push("    },");
  }
  lines.push("];", "");

  lines.push("pub const RUST_METHOD_ITEMS: &[ScopedCompletion] = &[");
  for (const e of cat.rustMethodItems) {
    lines.push("    ScopedCompletion {");
    lines.push(`        owner: ${rustStr(e.owner)},`);
    lines.push("        item: StaticCompletion {");
    lines.push(`            label: ${rustStr(e.label)},`);
    lines.push(`            insert: ${rustStr(e.insert)},`);
    lines.push(`            kind: ${rustKindVariant(e.kind)},`);
    lines.push(`            signature: ${rustStr(e.signature)},`);
    lines.push(`            doc: ${rustStr(e.doc)},`);
    lines.push(`            details: ${rustStr(e.details)},`);
    lines.push(`            category: ${rustStr(e.category)},`);
    lines.push("        },");
    lines.push("    },");
  }
  lines.push("];", "");

  lines.push("pub const WGSL_ITEMS: &[StaticCompletion] = &[");
  for (const e of cat.wgslItems) {
    lines.push(...emitStatic(e));
  }
  lines.push("];", "");

  lines.push("pub const WGSL_UNIFORMS: &[StaticCompletion] = &[");
  for (const e of cat.wgslUniforms) {
    lines.push(...emitStatic(e));
  }
  lines.push("];", "");

  return lines.join("\n");
}

export function generateTsCatalogue(cat) {
  const lines = [
    "// @generated by scripts/generate-completions.mjs from:",
    "//   - crates/hipparchia-sketch/src/lib.rs",
    "//   - docs/content/reference/*.md",
    "//   - crates/hipparchia-core/src/shader.rs",
    "//   - crates/hipparchia-core/src/shader_lib.wgsl",
    "// Do not edit by hand; run `node scripts/generate-completions.mjs`.",
    "",
    "export type CompletionKind =",
    '  | "fn"',
    '  | "method"',
    '  | "enum"',
    '  | "variant"',
    '  | "struct"',
    '  | "trait"',
    '  | "type"',
    '  | "macro"',
    '  | "const"',
    '  | "keyword"',
    '  | "field"',
    '  | "var"',
    '  | "uniform"',
    '  | "wgsl_fn"',
    '  | "wgsl_builtin"',
    '  | "wgsl_type"',
    '  | "snippet";',
    "",
    "export interface StaticCompletion {",
    "  readonly label: string;",
    "  readonly insert: string;",
    "  readonly kind: CompletionKind;",
    "  readonly signature: string;",
    "  readonly doc: string;",
    "  readonly details: string;",
    "  readonly category: string;",
    "}",
    "",
    "export interface ScopedCompletion extends StaticCompletion {",
    "  readonly owner: string;",
    "}",
    "",
    `export const RUST_ITEMS: ReadonlyArray<StaticCompletion> = ${JSON.stringify(cat.rustItems, null, 2)};`,
    "",
    `export const RUST_PATH_ITEMS: ReadonlyArray<ScopedCompletion> = ${JSON.stringify(cat.rustPathItems, null, 2)};`,
    "",
    `export const RUST_METHOD_ITEMS: ReadonlyArray<ScopedCompletion> = ${JSON.stringify(cat.rustMethodItems, null, 2)};`,
    "",
    `export const WGSL_ITEMS: ReadonlyArray<StaticCompletion> = ${JSON.stringify(cat.wgslItems, null, 2)};`,
    "",
    `export const WGSL_UNIFORMS: ReadonlyArray<StaticCompletion> = ${JSON.stringify(cat.wgslUniforms, null, 2)};`,
    "",
  ];
  return lines.join("\n");
}

function main() {
  const checkOnly = process.argv.includes("--check");
  const catalogue = buildCatalogue();
  const rustOut = generateRustCatalogue(catalogue);
  const tsOut = generateTsCatalogue(catalogue);
  const rustCoachOut = generateRustCoachCatalogue(catalogue);
  const tsCoachOut = generateTsCoachCatalogue(catalogue);

  const outputs = [
    [RUST_OUTPUT_PATH, rustOut],
    [TS_OUTPUT_PATH, tsOut],
    [RUST_COACH_OUTPUT_PATH, rustCoachOut],
    [TS_COACH_OUTPUT_PATH, tsCoachOut],
  ];

  if (checkOnly) {
    let failed = false;
    for (const [outPath, expected] of outputs) {
      const existing = fs.existsSync(outPath) ? fs.readFileSync(outPath, "utf8") : null;
      if (existing !== expected) {
        console.error(
          `${path.relative(REPO_ROOT, outPath)} is out of sync with Hipparchia API/docs/shader sources.\n` +
            "Run: node scripts/generate-completions.mjs",
        );
        failed = true;
      }
    }
    if (failed) {
      process.exit(1);
    }
    return;
  }

  for (const [outPath, content] of outputs) {
    const existing = fs.existsSync(outPath) ? fs.readFileSync(outPath, "utf8") : null;
    if (existing !== content) {
      fs.writeFileSync(outPath, content, "utf8");
    }
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
