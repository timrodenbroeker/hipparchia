import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  extractStarterSource,
  generateTemplatesTs,
  parseBoilerplates,
} from "./sync-templates.mjs";
import {
  buildCatalogue,
  generateRustCatalogue,
  generateRustCoachCatalogue,
  generateTsCatalogue,
  generateTsCoachCatalogue,
} from "../../scripts/generate-completions.mjs";
import {
  assembleCoachPrompt,
  buildCfAccessHeadersForHost,
  buildCodeFixCandidates,
  buildCustomWebLlmModelRecords,
  buildWebLlmAppConfig,
  COACH_FREQUENCY_PENALTY,
  COACH_MODES_LEGEND,
  COACH_SHARED_INTRO,
  COACH_WEB_MODELS,
  coachIntroCopy,
  computeLineDiff,
  defaultCoachModel,
  detectStreamingRepeat,
  estimateTokens,
  FakeCoachBackend,
  findCoachModel,
  findFirstClosedCodeBlockEnd,
  RETIRED_COACH_WEB_MODELS,
  resolveInitialCoachModel,
  formatCoachError,
  formatCodeDiffSummary,
  formatCodeRationale,
  formatExplainResponse,
  formatHintResponse,
  formatHistoryUserText,
  formatUserTurnLabel,
  getAvailableCoachModels,
  getRustOnlyApiCard,
  isLocalhostHostname,
  isLoopbackHostname,
  isThinkingCapableModel,
  isWebLlmRuntimeLoaded,
  modeExampleReply,
  modeSystemInstruction,
  parseAiPolicy,
  parseCoachMarkdown,
  parseTrustedRemoteHosts,
  promptTokenBudget,
  RemoteCoachBackend,
  remoteHostNoticeMessage,
  renderCoachMarkdownToHtml,
  reservedOutputTokens,
  resetWebLlmRuntimeStateForTest,
  resolveSelfHostedWebLlmBaseUrl,
  resolveTargetContextWindow,
  retrieveReferenceDocs,
  SELF_HOSTED_WEBLLM_BASE_URL,
  serializeTrustedRemoteHosts,
  setCoachWorkerFactoryForTest,
  setWebLlmImporterForTest,
  splitThinkingOutput,
  stripCodeBlocksForExplain,
  stripLongCodeBlocksForHint,
  validateWebRemoteEndpoint,
  verifyCodeFixWith,
  WebLlmCoachBackend,
} from "./dist/coach.js";
import {
  COACH_WORKER_PREFILL_CHUNK_CAP,
  createAsyncSemaphore,
  patchLoadedPipelinesForResponsivePrefill,
} from "./dist/coach_worker.js";
import { COACH_API_CARD, COACH_REFERENCE_DOCS } from "./dist/coach_catalogue.js";
import {
  applyCompletionInsert,
  buildWgslDiagnostics,
  lookupDocAtCursor,
  mergeDiagnostics,
  queryCompletions,
} from "./dist/autocomplete.js";
import {
  RUST_ITEMS,
  RUST_METHOD_ITEMS,
  RUST_PATH_ITEMS,
  WGSL_ITEMS,
  WGSL_UNIFORMS,
} from "./dist/completion_catalogue.js";
import {
  computeOutputDimensions,
  computeOutputFrameCount,
  defaultGifDelayCs,
  defaultGifOptimizeOptions,
  delayCsForSpeed,
  effectiveSpeedMultiplier,
  isDefaultGifOptimizeOptions,
  normalizeGifOptimizeOptions,
  parseTargetSizeKb,
  scaleDelayCsForFrameSkip,
} from "./dist/gif_optimize.js";
import {
  appendSketchMacro,
  detectMissingSketchMacro,
  hasMissingMainError,
  parseRustcDiagnostics,
} from "./dist/diagnostics.js";
import { createTokenizerState, tokenizeRustLine } from "./dist/syntax.js";
import {
  applyEdit,
  computeClosingCharDedent,
  computeEnterIndent,
} from "./dist/indent.js";
import {
  buildExampleUrl,
  buildShareUrl,
  classifyShareUrlLength,
  createShareLink,
  decodeBase64Url,
  decodeSharedSketchFromHash,
  decodeSketchToken,
  encodeBase64Url,
  encodeSketchToken,
  findExampleByQuery,
  parseExampleParam,
  parseSketchFragment,
  resolveInitialDocument,
  SHARE_FORMAT_VERSION_DEFLATE,
  SHARE_FORMAT_VERSION_RAW,
  SHARE_MAX_DECODED_BYTES,
  SHARE_URL_MAX_LENGTH,
  SHARE_URL_WARN_LENGTH,
  SHARED_SKETCH_BANNER,
} from "./dist/deeplink.js";
import {
  CanvasMouseTracker,
  clampToCanvas,
  mapClientToCanvas,
} from "./dist/mouse.js";
import {
  BUNDLED_TEMPLATES,
  DEFAULT_SKETCH_SOURCE,
} from "./dist/templates.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");

test("templates.ts and compiled templates.js match starter.rs and boilerplates.md verbatim", () => {
  const starterRs = fs.readFileSync(
    path.join(REPO_ROOT, "crates", "hipparchia-editor", "src", "starter.rs"),
    "utf8",
  );
  const boilerplatesMd = fs.readFileSync(
    path.join(REPO_ROOT, "docs", "content", "boilerplates.md"),
    "utf8",
  );
  const templatesTs = fs.readFileSync(
    path.join(__dirname, "src", "templates.ts"),
    "utf8",
  );

  const expectedStarter = extractStarterSource(starterRs);
  const expectedTemplates = parseBoilerplates(boilerplatesMd);
  assert.equal(expectedTemplates.length, 5);
  assert.equal(
    templatesTs,
    generateTemplatesTs(expectedStarter, expectedTemplates),
    "web/editor/src/templates.ts is out of sync; run `node web/editor/sync-templates.mjs`",
  );

  assert.equal(DEFAULT_SKETCH_SOURCE, expectedStarter);
  assert.equal(BUNDLED_TEMPLATES.length, expectedTemplates.length);
  for (let i = 0; i < expectedTemplates.length; i++) {
    assert.deepEqual(BUNDLED_TEMPLATES[i], expectedTemplates[i]);
  }
});

test("parseRustcDiagnostics + hasMissingMainError recognize rustc E0601 output", () => {
  const stderr = [
    "error[E0601]: `main` function not found in crate `sketch`",
    "  --> /work/sketch.rs:8:2",
    "   |",
    "8  | }",
    "   |  ^ consider adding a `main` function to `/work/sketch.rs`",
    "",
    "error: aborting due to 1 previous error",
  ].join("\n");

  const diags = parseRustcDiagnostics(stderr);
  assert.equal(diags.length, 1);
  assert.equal(diags[0].severity, "error");
  assert.equal(diags[0].code, "E0601");
  assert.equal(diags[0].line, 8);
  assert.equal(diags[0].col, 2);
  assert.equal(hasMissingMainError(diags), true);

  const otherErr = [
    "error[E0308]: mismatched types",
    " --> /work/sketch.rs:5:16",
    "  |",
    '5 |     background("bad");',
    "  |                ^^^^^ expected `u8`, found `&str`",
  ].join("\n");
  assert.equal(hasMissingMainError(parseRustcDiagnostics(otherErr)), false);
});

test("detectMissingSketchMacro matches desktop rules for impl Sketch, fn draw, comments, strings, and ambiguity", () => {
  const single = `
use hipparchia::prelude::*;

#[derive(Default)]
struct Rain;

// impl Sketch for FakeInComment {}
/* outer /* impl Sketch for NestedComment {} */ still comment */
const S: &str = "impl Sketch for InString {}";
const R: &str = r#"impl Sketch for InRawString {}"#;

impl Sketch for Rain {
    fn draw(&mut self) {
        background(0);
    }
}
`;
  assert.equal(detectMissingSketchMacro(single), "sketch!(Rain);");

  const qualified = `
#[derive(Default)]
struct Orbit;
impl hipparchia::Sketch for Orbit {
    fn draw(&mut self) {}
}
`;
  assert.equal(detectMissingSketchMacro(qualified), "sketch!(Orbit);");

  const ambiguous = `
struct A;
impl Sketch for A {}
struct B;
impl Sketch for B {}
`;
  assert.equal(detectMissingSketchMacro(ambiguous), null);

  assert.equal(detectMissingSketchMacro("struct Helper { x: f32 }\n"), null);

  const drawOnly = `
use hipparchia::prelude::*;

fn draw() {
    background(0);
    circle(64.0, 64.0, 40.0);
}
`;
  assert.equal(detectMissingSketchMacro(drawOnly), "sketch!(fn draw);");

  assert.equal(detectMissingSketchMacro("fn draw(x: f32) {}\n"), null);
  assert.equal(detectMissingSketchMacro("// fn draw() {}\n"), null);

  const drawInsideImpl = `
struct Foo;
impl Foo {
    fn draw() {}
}
`;
  assert.equal(detectMissingSketchMacro(drawInsideImpl), null);
});

test("appendSketchMacro formats trailing newlines cleanly", () => {
  assert.equal(
    appendSketchMacro("impl Sketch for A {}", "sketch!(A);"),
    "impl Sketch for A {}\n\nsketch!(A);\n",
  );
  assert.equal(
    appendSketchMacro("impl Sketch for A {}\n", "sketch!(A);"),
    "impl Sketch for A {}\n\nsketch!(A);\n",
  );
  assert.equal(
    appendSketchMacro("impl Sketch for A {}\n\n", "sketch!(A);"),
    "impl Sketch for A {}\n\nsketch!(A);\n",
  );
  assert.equal(appendSketchMacro("   \n", "sketch!(fn draw);"), "sketch!(fn draw);\n");
});

const SAMPLE_EXAMPLES = [
  { id: "dither", filename: "dither.rs", source: "// dither original" },
  { id: "gradient", filename: "gradient.rs", source: "// gradient original" },
  { id: "rectangle", filename: "rectangle.rs", source: "// rectangle original" },
];

function testAllocateFilename(baseStem, takenLower) {
  const first = `${baseStem}.rs`;
  if (!takenLower.has(first.toLowerCase())) return first;
  let idx = 2;
  while (takenLower.has(`${baseStem}_${idx}.rs`.toLowerCase())) {
    idx += 1;
  }
  return `${baseStem}_${idx}.rs`;
}

test("parseExampleParam and findExampleByQuery handle exact, .rs, case, and empty queries", () => {
  assert.equal(parseExampleParam(""), null);
  assert.equal(parseExampleParam("?other=1"), null);
  assert.equal(parseExampleParam("?example="), null);
  assert.equal(parseExampleParam("?example=%20%20"), null);
  assert.equal(parseExampleParam("?example=dither"), "dither");
  assert.equal(parseExampleParam("?foo=1&example=dither.rs"), "dither.rs");

  assert.equal(findExampleByQuery(SAMPLE_EXAMPLES, "dither")?.id, "dither");
  assert.equal(findExampleByQuery(SAMPLE_EXAMPLES, "dither.rs")?.id, "dither");
  assert.equal(findExampleByQuery(SAMPLE_EXAMPLES, "DITHER")?.id, "dither");
  assert.equal(findExampleByQuery(SAMPLE_EXAMPLES, "image_wave"), null);
  assert.equal(findExampleByQuery(SAMPLE_EXAMPLES, "unknown"), null);
});

test("buildExampleUrl sets, updates, and removes example param while keeping other params and hash", () => {
  assert.equal(
    buildExampleUrl("https://timrodenbroeker.github.io/hipparchia/web-editor/", "dither"),
    "https://timrodenbroeker.github.io/hipparchia/web-editor/?example=dither",
  );
  assert.equal(
    buildExampleUrl("https://example.com/web-editor/?example=dither&foo=bar#top", "gradient"),
    "https://example.com/web-editor/?example=gradient&foo=bar#top",
  );
  assert.equal(
    buildExampleUrl("https://example.com/web-editor/?example=dither&foo=bar#top", null),
    "https://example.com/web-editor/?foo=bar#top",
  );
  assert.equal(
    buildExampleUrl("https://example.com/web-editor/?example=dither", null),
    "https://example.com/web-editor/",
  );
});

test("resolveInitialDocument opens valid deep link cleanly when no unsaved work exists", () => {
  const res = resolveInitialDocument({
    search: "?example=dither",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [],
    savedActiveDoc: "example:rectangle",
    savedActiveExample: "rectangle",
    getSavedExampleCode: () => null,
    allocateFilename: testAllocateFilename,
  });

  assert.deepEqual(res.target, {
    kind: "example",
    exampleId: "dither",
    source: "// dither original",
  });
  assert.deepEqual(res.sketchesToSave, []);
  assert.deepEqual(res.clearExampleCodeIds, []);
  assert.equal(res.recoverableSketch, null);
  assert.equal(res.notice, null);
  assert.equal(res.urlExampleId, "dither");
});

test("resolveInitialDocument falls back to default example with notice for unknown names", () => {
  const res = resolveInitialDocument({
    search: "?example=image_wave",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [],
    savedActiveDoc: null,
    savedActiveExample: null,
    getSavedExampleCode: () => null,
    allocateFilename: testAllocateFilename,
  });

  assert.deepEqual(res.target, {
    kind: "example",
    exampleId: "rectangle",
    source: "// rectangle original",
  });
  assert.equal(res.urlExampleId, "rectangle");
  assert.match(res.notice ?? "", /UNKNOWN EXAMPLE "image_wave"/);
  assert.match(res.notice ?? "", /rectangle\.rs/);
});

test("resolveInitialDocument preserves unsaved edits to previous example in MY SKETCHES", () => {
  const savedCodes = { rectangle: "// my unsaved rectangle edits" };
  const res = resolveInitialDocument({
    search: "?example=dither",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [],
    savedActiveDoc: "example:rectangle",
    savedActiveExample: "rectangle",
    getSavedExampleCode: (id) => savedCodes[id] ?? null,
    allocateFilename: testAllocateFilename,
  });

  assert.deepEqual(res.target, {
    kind: "example",
    exampleId: "dither",
    source: "// dither original",
  });
  assert.deepEqual(res.sketchesToSave, [
    { filename: "rectangle.rs", source: "// my unsaved rectangle edits" },
  ]);
  assert.deepEqual(res.clearExampleCodeIds, ["rectangle"]);
  assert.deepEqual(res.recoverableSketch, {
    existingUserSketchId: null,
    filename: "rectangle.rs",
  });
  assert.match(res.notice ?? "", /rectangle\.rs/);
  assert.match(res.notice ?? "", /MY SKETCHES/);
});

test("resolveInitialDocument preserves unsaved edits to the same example on fresh deep-link navigation", () => {
  const savedCodes = { dither: "// my custom dither draft" };
  const res = resolveInitialDocument({
    search: "?example=dither",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [{ id: "sk_1", filename: "dither.rs", source: "// older copy" }],
    savedActiveDoc: "example:dither",
    savedActiveExample: "dither",
    getSavedExampleCode: (id) => savedCodes[id] ?? null,
    allocateFilename: testAllocateFilename,
  });

  assert.deepEqual(res.target, {
    kind: "example",
    exampleId: "dither",
    source: "// dither original",
  });
  assert.deepEqual(res.sketchesToSave, [
    { filename: "dither_2.rs", source: "// my custom dither draft" },
  ]);
  assert.deepEqual(res.clearExampleCodeIds, ["dither"]);
  assert.deepEqual(res.recoverableSketch, {
    existingUserSketchId: null,
    filename: "dither_2.rs",
  });
});

test("resolveInitialDocument keeps in-progress edits on page reload of same deep-linked example", () => {
  const savedCodes = { dither: "// live draft on reload" };
  const res = resolveInitialDocument({
    search: "?example=dither",
    isReload: true,
    examples: SAMPLE_EXAMPLES,
    userSketches: [],
    savedActiveDoc: "example:dither",
    savedActiveExample: "dither",
    getSavedExampleCode: (id) => savedCodes[id] ?? null,
    allocateFilename: testAllocateFilename,
  });

  assert.deepEqual(res.target, {
    kind: "example",
    exampleId: "dither",
    source: "// live draft on reload",
  });
  assert.deepEqual(res.sketchesToSave, []);
  assert.deepEqual(res.clearExampleCodeIds, []);
  assert.equal(res.notice, null);
});

test("resolveInitialDocument keeps active user sketch in MY SKETCHES without duplicating it", () => {
  const res = resolveInitialDocument({
    search: "?example=dither",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [{ id: "sk_mine", filename: "my_art.rs", source: "// custom art" }],
    savedActiveDoc: "user:sk_mine",
    savedActiveExample: "rectangle",
    getSavedExampleCode: () => null,
    allocateFilename: testAllocateFilename,
  });

  assert.deepEqual(res.target, {
    kind: "example",
    exampleId: "dither",
    source: "// dither original",
  });
  assert.deepEqual(res.sketchesToSave, []);
  assert.deepEqual(res.recoverableSketch, {
    existingUserSketchId: "sk_mine",
    filename: "my_art.rs",
  });
  assert.match(res.notice ?? "", /my_art\.rs/);
  assert.match(res.notice ?? "", /MY SKETCHES/);
});

test("resolveInitialDocument without ?example restores saved active doc and leaves URL unchanged", () => {
  const res = resolveInitialDocument({
    search: "",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [{ id: "sk_mine", filename: "my_art.rs", source: "// custom art" }],
    savedActiveDoc: "user:sk_mine",
    savedActiveExample: "rectangle",
    getSavedExampleCode: () => null,
    allocateFilename: testAllocateFilename,
  });

  assert.deepEqual(res.target, {
    kind: "user",
    sketchId: "sk_mine",
    source: "// custom art",
  });
  assert.equal(res.urlExampleId, undefined);
  assert.equal(res.notice, null);
});

test("completion_catalogue.rs and completion_catalogue.ts match generator verbatim", () => {
  const catalogue = buildCatalogue();
  const rustActual = fs.readFileSync(
    path.join(REPO_ROOT, "crates", "hipparchia-editor", "src", "completion_catalogue.rs"),
    "utf8",
  );
  const tsActual = fs.readFileSync(
    path.join(__dirname, "src", "completion_catalogue.ts"),
    "utf8",
  );
  assert.equal(
    rustActual,
    generateRustCatalogue(catalogue),
    "completion_catalogue.rs is out of sync; run `node scripts/generate-completions.mjs`",
  );
  assert.equal(
    tsActual,
    generateTsCatalogue(catalogue),
    "completion_catalogue.ts is out of sync; run `node scripts/generate-completions.mjs`",
  );

  // Spot-check prelude functions, enum variants, methods, 76 WGSL helpers, 6 uniforms
  for (const name of ["rect", "fill", "background", "dither", "dither_for", "dither_for_reset", "dither_offset", "no_dither_for", "draw_shader", "PixelShader", "list!", "sketch!"]) {
    assert.ok(RUST_ITEMS.some((i) => i.label === name), `missing Rust item ${name}`);
  }
  assert.ok(RUST_PATH_ITEMS.some((p) => p.owner === "HighlightColor" && p.label === "Red"));
  assert.ok(RUST_PATH_ITEMS.some((p) => p.owner === "DitherAlgorithm" && p.label === "Bayer"));
  assert.ok(RUST_PATH_ITEMS.some((p) => p.owner === "DitherAlgorithm" && p.label === "BlueNoise"));
  assert.ok(RUST_PATH_ITEMS.some((p) => p.owner === "PixelShader" && p.label === "new"));
  assert.ok(RUST_METHOD_ITEMS.some((m) => m.owner === "List" && m.label === "add"));
  assert.ok(RUST_METHOD_ITEMS.some((m) => m.owner === "ThingList" && m.label === "add_thing"));
  assert.ok(RUST_METHOD_ITEMS.some((m) => m.owner === "PixelShader" && m.label === "uniform"));

  const wgslHelpers = WGSL_ITEMS.filter((w) => w.kind === "wgsl_fn");
  assert.equal(wgslHelpers.length, 76, "expected all 76 built-in WGSL helpers");
  assert.ok(WGSL_ITEMS.some((w) => w.label === "shade" && w.kind === "snippet"));
  assert.equal(WGSL_UNIFORMS.length, 6, "expected 6 built-in u.* uniforms");
});

test("web syntax tokenizer tracks multi-line raw strings and highlights WGSL inside PixelShader::new", () => {
  const plainRaw = [
    'let s = r#"',
    'fn not_keyword "quoted"',
    '"#;',
    "let x: u32 = 42;",
  ];
  const st1 = createTokenizerState();
  const toks1 = plainRaw.map((line) => tokenizeRustLine(line, st1));
  assert.equal(toks1[1].length, 1);
  assert.equal(toks1[1][0].kind, "string");
  assert.ok(toks1[3].some((t) => t.kind === "type" && t.text === "u32"));
  assert.ok(toks1[3].some((t) => t.kind === "number" && t.text === "42"));

  const wgslLines = [
    "let sh = PixelShader::new(",
    '    r#"',
    "    // wgsl comment",
    "    fn shade(uv: vec2f, color: vec4f) -> vec4f {",
    "        return vec4f(uv, 0.5, 1.0);",
    "    }",
    '    "#,',
    ");",
  ];
  const st2 = createTokenizerState();
  const toks2 = wgslLines.map((line) => tokenizeRustLine(line, st2));
  assert.ok(toks2[1].some((t) => t.kind === "string" && t.text === 'r#"'));
  assert.ok(toks2[2].some((t) => t.kind === "comment" && t.text.includes("wgsl comment")));
  assert.ok(toks2[3].some((t) => t.kind === "type" && t.text === "vec2f"));
  assert.ok(toks2[4].some((t) => t.kind === "keyword" && t.text === "return"));
  assert.ok(toks2[4].some((t) => t.kind === "number" && t.text === "0.5"));
  assert.ok(toks2[6].some((t) => t.kind === "string" && t.text === '"#'));
});

test("web autocomplete scanner handles self., List/PixelShader methods, ::, WGSL, u., and suppression", () => {
  const code = [
    "use hipparchia::prelude::*;",
    "#[derive(Default)]",
    "struct Demo {",
    "    drops: List<f32>,",
    "    shader: PixelShader,",
    "}",
    "impl Sketch for Demo {",
    "    fn setup(&mut self) {",
    '        self.shader = PixelShader::new(r#"',
    "            fn shade(uv: vec2f, color: vec4f) -> vec4f {",
    "                let n = fbm_",
    "                let k = u.",
    "                return color;",
    "            }",
    '        "#).uniform("strength", 0.06).uniform("center", [0.5, 0.5]);',
    "        self.",
    "        self.drops.",
    "        self.shader.",
    "        highlight(HighlightColor::);",
    '        // rect',
    '        let txt = "back";',
    "    }",
    "}",
  ].join("\n");

  const qSelf = queryCompletions(code, code.indexOf("self.\n") + 5, false);
  assert.ok(qSelf && qSelf.items.some((i) => i.label === "drops"));
  assert.ok(qSelf.items.some((i) => i.label === "shader"));

  const qDrops = queryCompletions(code, code.indexOf("self.drops.") + "self.drops.".length, false);
  assert.ok(qDrops && qDrops.items.some((i) => i.label === "add"));
  assert.ok(qDrops.items.some((i) => i.label === "random_item"));

  const qShader = queryCompletions(code, code.indexOf("self.shader.") + "self.shader.".length, false);
  assert.ok(qShader && qShader.items.some((i) => i.label === "uniform"));
  assert.ok(qShader.items.some((i) => i.label === "set"));

  const qEnum = queryCompletions(code, code.indexOf("HighlightColor::") + "HighlightColor::".length, false);
  assert.ok(qEnum && qEnum.items.some((i) => i.label === "Red"));
  assert.ok(qEnum.items.some((i) => i.label === "Cyan"));

  const qWgsl = queryCompletions(code, code.indexOf("fbm_") + 4, false);
  assert.ok(qWgsl && qWgsl.items.some((i) => i.label === "fbm_loop2d"));
  assert.ok(!qWgsl.items.some((i) => i.label === "background"));

  const qU = queryCompletions(code, code.indexOf("u.\n") + 2, false);
  assert.ok(qU && qU.items.some((i) => i.label === "resolution"));
  assert.ok(qU.items.some((i) => i.label === "strength" && i.signature === "u.strength: f32"));
  assert.ok(qU.items.some((i) => i.label === "center" && i.signature === "u.center: vec2f"));

  // Suppress inside comments and regular strings
  assert.equal(queryCompletions(code, code.indexOf("// rect") + 7, false), null);
  assert.equal(queryCompletions(code, code.indexOf('"back"') + 5, false), null);

  // Doc lookup & snippet indentation
  const docRect = lookupDocAtCursor("rect(0.0, 0.0, 10.0, 10.0);", 2);
  assert.ok(docRect && docRect.signature.includes("fn rect("));
  const docCustomU = lookupDocAtCursor(
    'let s = PixelShader::new(r#"fn shade(uv: vec2f, color: vec4f) -> vec4f { return color * u.gain; }"#).uniform("gain", 0.5);',
    92,
  );
  assert.ok(docCustomU && docCustomU.signature === "u.gain: f32");

  const inserted = applyCompletionInsert("        sh", 8, 10, "fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    return color;\n}");
  assert.equal(
    inserted.nextCode,
    "        fn shade(uv: vec2f, color: vec4f) -> vec4f {\n            return color;\n        }",
  );
});

test("buildWgslDiagnostics maps WGSL errors to Rust lines and merges with rustc diagnostics", () => {
  const code = [
    "use hipparchia::prelude::*;", // line 1
    "fn setup() {", // line 2
    '    let _s = PixelShader::new(r#"', // line 3
    "        fn shade(uv: vec2f, color: vec4f) -> vec4f {", // line 4
    "            return unknown_ident;", // line 5
    "        }", // line 6
    '    "#).uniform("gain", 0.5);', // line 7
    "}", // line 8
  ].join("\n");

  let receivedUniforms = "";
  const wgslDiags = buildWgslDiagnostics(code, "sketch.rs", (_src, uniformsSpec) => {
    receivedUniforms = uniformsSpec;
    return { message: "no definition in scope for identifier: 'unknown_ident'", line: 3, column: 20 };
  });
  assert.equal(receivedUniforms, "gain:f32");
  assert.equal(wgslDiags.length, 1);
  assert.equal(wgslDiags[0].code, "WGSL");
  assert.equal(wgslDiags[0].line, 5);
  assert.equal(wgslDiags[0].col, 20);
  assert.equal(wgslDiags[0].colEnd, 20 + "unknown_ident".length);

  const merged = mergeDiagnostics(
    [{ severity: "warning", code: "dead_code", message: "unused", label: null, file: "sketch.rs", line: 2, col: 4, colEnd: 9 }],
    wgslDiags,
  );
  assert.equal(merged.length, 2);
  assert.equal(merged[0].code, "WGSL"); // errors sorted ahead of warnings
  assert.equal(merged[1].code, "dead_code");
});

test("generated coach catalogues stay in sync with generate-completions.mjs", () => {
  const cat = buildCatalogue();
  const rustCoach = fs.readFileSync(
    path.join(REPO_ROOT, "crates", "hipparchia-editor", "src", "coach_catalogue.rs"),
    "utf8",
  );
  const tsCoach = fs.readFileSync(
    path.join(__dirname, "src", "coach_catalogue.ts"),
    "utf8",
  );
  assert.equal(rustCoach, generateRustCoachCatalogue(cat));
  assert.equal(tsCoach, generateTsCoachCatalogue(cat));
  assert.ok(COACH_API_CARD.includes("fn rect(x: f32, y: f32, w: f32, h: f32)"));
  assert.ok(COACH_API_CARD.includes("u.resolution: vec2f"));
  assert.ok(COACH_REFERENCE_DOCS.length >= 55);
});

test("coach prompt assembly includes API card, mode instructions, diagnostics, and no model-specific tokens", () => {
  const sketch = [
    "use hipparchia::prelude::*;",
    "fn draw() {",
    "    background(0);",
    "    rect(10, 20, 30, 40);",
    "}",
    "sketch!(fn draw);",
  ].join("\n");
  const rectDiag = {
    severity: "error",
    code: "E0308",
    message: "mismatched types",
    label: "expected `f32`, found integer",
    file: "sketch.rs",
    line: 4,
    col: 10,
    colEnd: 12,
  };

  for (const mode of ["hint", "explain", "code"]) {
    const prompt = assembleCoachPrompt({
      mode,
      question: "",
      sketchSource: sketch,
      diagnostics: [rectDiag],
      focusedDiagnostic: rectDiag,
    });
    assert.ok(prompt.systemPrompt.includes("Hipparchia API Card"));
    assert.ok(prompt.systemPrompt.includes("fn rect(x: f32, y: f32, w: f32, h: f32)"));
    assert.ok(prompt.systemPrompt.includes(modeSystemInstruction(mode)));
    assert.ok(!prompt.systemPrompt.includes("<|im_start|>"));
    assert.ok(!prompt.userPrompt.includes("<|im_start|>"));
    assert.ok(prompt.userPrompt.includes("E0308"));
    assert.ok(prompt.userPrompt.includes("rect(10, 20, 30, 40);"));
    assert.ok(prompt.retrievedDocs.length > 0);
    assert.equal(prompt.retrievedDocs[0].slug, "rect");
  }

  const hintPrompt = assembleCoachPrompt({
    mode: "hint",
    question: "",
    sketchSource: sketch,
    diagnostics: [rectDiag],
    focusedDiagnostic: rectDiag,
  });
  assert.ok(hintPrompt.systemPrompt.includes("Do not write the fixed line or a code block"));
  assert.ok(hintPrompt.exampleIncluded);
});

test("BM25 reference retrieval picks the right page for known errors", () => {
  const rectHits = retrieveReferenceDocs("E0308 mismatched types expected f32 rect(10, 20, 30, 40)", 3);
  assert.equal(rectHits[0]?.slug, "rect");

  const sketchHits = retrieveReferenceDocs("E0601 `main` function not found in crate", 3);
  assert.ok(sketchHits.some((d) => d.slug === "sketch"));

  const shaderHits = retrieveReferenceDocs("WGSL PixelShader fn shade u.time draw_shader", 3);
  assert.ok(shaderHits.some((d) => d.slug === "pixel_shader"));

  const ditherHits = retrieveReferenceDocs("dither(DitherAlgorithm::Floyd, 3)", 3);
  assert.ok(ditherHits.some((d) => d.slug === "dither"));
});

test("CODE compile gate allows APPLY only when fake model fix compiles", async () => {
  const fakeModel = new FakeCoachBackend(() => [
    "Use floats:\n```rust\n",
    "use hipparchia::prelude::*;\nfn draw() { rect(10.0, 20.0, 30.0, 40.0); }\nsketch!(fn draw);\n",
    "```\n",
  ]);
  const model = defaultCoachModel();
  await fakeModel.loadModel(model.id, () => {});
  const prompt = assembleCoachPrompt({
    mode: "code",
    question: "fix rect",
    sketchSource: "rect(10, 20, 30, 40);",
    diagnostics: [],
    focusedDiagnostic: null,
  });
  const reply = await fakeModel.streamChat({
    modelId: model.id,
    prompt,
    signal: new AbortController().signal,
    onDelta: () => {},
  });

  const ok = await verifyCodeFixWith(reply, async (src) => ({
    ok: src.includes("rect(10.0, 20.0, 30.0, 40.0)"),
    error: "still broken",
  }));
  assert.equal(ok.ok, true);

  const fail = await verifyCodeFixWith("```rust\nlet x: u32 = \"bad\";\n```", async () => ({
    ok: false,
    error: "line 1: [E0308] mismatched types",
  }));
  assert.equal(fail.ok, false);

  const noBlock = await verifyCodeFixWith("Try passing float literals like 10.0.", async () => ({
    ok: true,
  }));
  assert.equal(noBlock.ok, false);
});

test("teacher off switches (?ai=off and saved ai=off) disable coach", () => {
  assert.equal(parseAiPolicy("", null), "allowed");
  assert.equal(parseAiPolicy("?example=dither", null), "allowed");
  assert.equal(parseAiPolicy("?ai=off", null), "off");
  assert.equal(parseAiPolicy("?example=dither&ai=OFF", null), "off");
  assert.equal(parseAiPolicy("?ai=0", null), "off");
  assert.equal(parseAiPolicy("", "off"), "off");
});

test("WebLLM is never loaded when Coach is off and loads lazily only after opt-in", async () => {
  resetWebLlmRuntimeStateForTest();
  let importCalls = 0;
  let createCalls = 0;
  let deletedModel = null;

  setWebLlmImporterForTest(async () => {
    importCalls += 1;
    return {
      async CreateMLCEngine(modelId, opts) {
        createCalls += 1;
        opts?.initProgressCallback?.({ progress: 1, text: `loaded ${modelId}` });
        return {
          chat: {
            completions: {
              async create() {
                return (async function* () {
                  yield { choices: [{ delta: { content: "hi" } }] };
                })();
              },
            },
          },
          interruptGenerate() {},
          async unload() {},
        };
      },
      async hasModelInCache() {
        return false;
      },
      async deleteModelAllInfoInCache(modelId) {
        deletedModel = modelId;
      },
    };
  });

  try {
    const backend = new WebLlmCoachBackend();
    assert.equal(isWebLlmRuntimeLoaded(), false);
    assert.equal(await backend.hasModelCached(defaultCoachModel().id), false);
    assert.equal(importCalls, 0, "hasModelCached before opt-in must NOT load WebLLM");

    // Opt-in triggers lazy load
    await backend.loadModel(defaultCoachModel().id, () => {});
    assert.equal(importCalls, 1);
    assert.equal(createCalls, 1);
    assert.equal(isWebLlmRuntimeLoaded(), true);

    // Removing model unloads and clears cached runtime state
    await backend.removeModel(defaultCoachModel().id);
    assert.equal(deletedModel, defaultCoachModel().id);
    assert.equal(isWebLlmRuntimeLoaded(), false);
  } finally {
    resetWebLlmRuntimeStateForTest();
  }

  // Service worker must never precache WebLLM or model weights.
  const swSrc = fs.readFileSync(path.join(__dirname, "sw.js"), "utf8");
  assert.ok(!swSrc.includes("web-llm"));
  assert.ok(!swSrc.includes("mlc-ai"));
  assert.ok(COACH_WEB_MODELS.length >= 3);
  assert.ok(COACH_WEB_MODELS.some((m) => !m.id.toLowerCase().includes("qwen")));
});

function enterAtMarker(marked) {
  const pos = marked.indexOf("|");
  assert.ok(pos !== -1, "missing cursor marker |");
  const code = marked.slice(0, pos) + marked.slice(pos + 1);
  const op = computeEnterIndent(code, pos, pos);
  const res = applyEdit(code, op);
  return `${res.code.slice(0, res.cursor)}|${res.code.slice(res.cursor)}`;
}

test("web auto-indent keeps leading whitespace and indents after {, (, [ ignoring spaces/comments", () => {
  assert.equal(enterAtMarker("    let x = 1;|"), "    let x = 1;\n    |");
  assert.equal(enterAtMarker("        background(0);|"), "        background(0);\n        |");
  assert.equal(enterAtMarker("|    let x = 1;"), "\n|    let x = 1;");

  assert.equal(enterAtMarker("fn draw() {|"), "fn draw() {\n    |");
  assert.equal(enterAtMarker("    if x > 0 {   |"), "    if x > 0 {   \n        |");
  assert.equal(
    enterAtMarker("    fn draw() { // render frame|"),
    "    fn draw() { // render frame\n        |",
  );
  assert.equal(
    enterAtMarker("    fn draw() { /* block */  |"),
    "    fn draw() { /* block */  \n        |",
  );
  assert.equal(enterAtMarker("    rect(|"), "    rect(\n        |");
  assert.equal(enterAtMarker("    let pts = [|"), "    let pts = [\n        |");

  // Comment ending in `{` must not add indent, while string containing `//` before `{` must.
  assert.equal(enterAtMarker("    // note: {|"), "    // note: {\n    |");
  assert.equal(enterAtMarker('    if s == "//" {|'), '    if s == "//" {\n        |');
  assert.equal(
    enterAtMarker("    fn f<'a>(c: char) { // '\"'|"),
    "    fn f<'a>(c: char) { // '\"'\n        |",
  );
});

test("web auto-indent splits between matching braces/brackets/parens and dedents closing delimiters", () => {
  assert.equal(enterAtMarker("fn draw() {|}"), "fn draw() {\n    |\n}");
  assert.equal(enterAtMarker("    if true {|}"), "    if true {\n        |\n    }");
  assert.equal(enterAtMarker("    if true { | }"), "    if true {\n        |\n    }");
  assert.equal(
    enterAtMarker("    PixelShader::new(|);"),
    "    PixelShader::new(\n        |\n    );",
  );
  assert.equal(enterAtMarker("    let a = [|];"), "    let a = [\n        |\n    ];");

  for (const closer of ["}", ")", "]"]) {
    const src = "fn draw() {\n    if true {\n        ";
    const op = computeClosingCharDedent(src, src.length, src.length, closer);
    assert.ok(op, `expected dedent for ${closer}`);
    const res = applyEdit(src, op);
    assert.equal(
      `${res.code.slice(0, res.cursor)}|${res.code.slice(res.cursor)}`,
      `fn draw() {\n    if true {\n    ${closer}|`,
    );
  }

  // Dedent from 4 spaces to col 0; no dedent at col 0 or after non-blank text.
  const four = "fn draw() {\n    ";
  const op4 = computeClosingCharDedent(four, four.length, four.length, "}");
  assert.ok(op4);
  const res4 = applyEdit(four, op4);
  assert.equal(res4.code, "fn draw() {\n}");
  assert.equal(res4.cursor, "fn draw() {\n}".length);

  assert.equal(computeClosingCharDedent("", 0, 0, "}"), null);
  assert.equal(computeClosingCharDedent("    foo", 7, 7, "}"), null);
});

test("web auto-indent handles multi-line raw strings (WGSL) and suppresses rules in comments/normal strings", () => {
  assert.equal(
    enterAtMarker('        self.shader = PixelShader::new(\n            r#"|'),
    '        self.shader = PixelShader::new(\n            r#"\n            |',
  );
  assert.equal(
    enterAtMarker(
      '        let s = PixelShader::new(r#"\n            fn shade(uv: vec2f, color: vec4f) -> vec4f {|',
    ),
    '        let s = PixelShader::new(r#"\n            fn shade(uv: vec2f, color: vec4f) -> vec4f {\n                |',
  );
  assert.equal(
    enterAtMarker(
      '        let s = PixelShader::new(r#"\n            fn shade(uv: vec2f, color: vec4f) -> vec4f {\n                let c = color;|',
    ),
    '        let s = PixelShader::new(r#"\n            fn shade(uv: vec2f, color: vec4f) -> vec4f {\n                let c = color;\n                |',
  );
  assert.equal(
    enterAtMarker(
      '        let s = PixelShader::new(r#"\n            fn shade(uv: vec2f, color: vec4f) -> vec4f {|}',
    ),
    '        let s = PixelShader::new(r#"\n            fn shade(uv: vec2f, color: vec4f) -> vec4f {\n                |\n            }',
  );
  assert.equal(
    enterAtMarker('        let s = PixelShader::new(r#"\n            // wgsl comment {|'),
    '        let s = PixelShader::new(r#"\n            // wgsl comment {\n            |',
  );

  const wgslDedentSrc =
    '        let s = PixelShader::new(r#"\n            fn shade(uv: vec2f, color: vec4f) -> vec4f {\n                ';
  const wgslOp = computeClosingCharDedent(
    wgslDedentSrc,
    wgslDedentSrc.length,
    wgslDedentSrc.length,
    "}",
  );
  assert.ok(wgslOp);
  const wgslRes = applyEdit(wgslDedentSrc, wgslOp);
  assert.equal(
    `${wgslRes.code.slice(0, wgslRes.cursor)}|${wgslRes.code.slice(wgslRes.cursor)}`,
    '        let s = PixelShader::new(r#"\n            fn shade(uv: vec2f, color: vec4f) -> vec4f {\n            }|',
  );

  // Normal strings and block comments do not trigger brace rules or closing-char dedent.
  assert.equal(enterAtMarker('    let s = "hello {|'), '    let s = "hello {\n    |');
  assert.equal(enterAtMarker('    let s = "{|}'), '    let s = "{\n    |}');
  assert.equal(enterAtMarker("    /*\n        note {|"), "    /*\n        note {\n        |");
  const inBlock = "    /*\n        ";
  assert.equal(computeClosingCharDedent(inBlock, inBlock.length, inBlock.length, "}"), null);
  const inStr = '    let s = "\n        ';
  assert.equal(computeClosingCharDedent(inStr, inStr.length, inStr.length, "}"), null);
});

function makeLargeSketch(totalLines, errorLine) {
  const lines = [
    "use hipparchia::prelude::*;",
    "#[derive(Default)]",
    "struct BigSketch {",
    "    phase: f32,",
    "}",
    "impl Sketch for BigSketch {",
    "    fn setup(&mut self) {",
    "        size(128, 128);",
    "    }",
    "    fn draw(&mut self) {",
    "        background(0);",
    "        fill(120);",
  ];
  while (lines.length < totalLines - 3) {
    const lineNum = lines.length + 1;
    if (lineNum === errorLine) {
      lines.push("        rect(10, 20, 30, 40); // intentional type mismatch");
    } else {
      lines.push(`        let step_${lineNum} = (${lineNum} as f32 * 0.25 + self.phase).sin();`);
    }
  }
  lines.push("    }");
  lines.push("}");
  lines.push("sketch!(BigSketch);");
  return lines.join("\n");
}

test("coach prompt budget never exceeds context window for 400-line sketches in every mode", () => {
  const sketch400 = makeLargeSketch(400, 210);
  const diag = {
    severity: "error",
    code: "E0308",
    message: "mismatched types",
    label: "expected `f32`, found integer",
    file: "sketch.rs",
    line: 210,
    col: 14,
    colEnd: 16,
  };

  for (const contextWindow of [4096, 8192]) {
    for (const mode of ["hint", "explain", "code"]) {
      const prompt = assembleCoachPrompt({
        mode,
        question: "Fix the type error in draw",
        sketchSource: sketch400,
        diagnostics: [diag],
        focusedDiagnostic: diag,
        contextWindow,
      });

      const budget = promptTokenBudget(contextWindow, mode);
      const actualEst = estimateTokens(prompt.systemPrompt) + estimateTokens(prompt.userPrompt);
      assert.ok(
        actualEst <= budget,
        `mode=${mode} ctx=${contextWindow}: estimated ${actualEst} > budget ${budget}`,
      );
      assert.ok(
        actualEst + reservedOutputTokens(mode) <= contextWindow,
        `mode=${mode} ctx=${contextWindow}: prompt + output reserve exceeds context window`,
      );
      assert.equal(prompt.estimatedTokens, actualEst);

      // Diagnostics and error line + structural signatures are always preserved.
      assert.ok(prompt.userPrompt.includes("E0308"), "diagnostic must be kept");
      assert.ok(
        prompt.userPrompt.includes("rect(10, 20, 30, 40);"),
        "error region line 210 must be kept",
      );
      assert.ok(prompt.userPrompt.includes("struct BigSketch"), "struct signature must be kept");
      assert.ok(prompt.userPrompt.includes("fn draw(&mut self)"), "fn draw signature must be kept");
      assert.ok(prompt.userPrompt.includes("sketch!(BigSketch);"), "sketch! macro must be kept");
      if (contextWindow === 4096) {
        assert.equal(prompt.sketchTrimmed, true);
        assert.ok(prompt.userPrompt.includes("trimmed to fit context"));
        assert.ok(prompt.userPrompt.includes("omitted)"));
      }
    }
  }
});

test("coach priority order keeps diagnostics and error region while trimming docs first and API card to relevant identifiers", () => {
  const sketch400 = makeLargeSketch(400, 210);
  const diag = {
    severity: "error",
    code: "E0308",
    message: "mismatched types",
    label: "expected `f32`, found integer",
    file: "sketch.rs",
    line: 210,
    col: 14,
    colEnd: 16,
  };

  // Tight budget where full API card + ref docs cannot all fit alongside trimmed sketch
  const tight = assembleCoachPrompt({
    mode: "code",
    question: "",
    sketchSource: sketch400,
    diagnostics: [diag],
    focusedDiagnostic: diag,
    contextWindow: 4096,
  });

  // Reference docs are lowest priority and trimmed first
  assert.ok(tight.retrievedDocs.length < 3, "docs should be trimmed first when tight");
  // API card trims to relevant symbols (keeps rect/background/fill, drops unrelated WGSL helpers)
  assert.equal(tight.apiCardTrimmed, true);
  assert.ok(tight.systemPrompt.includes("fn rect(x: f32, y: f32, w: f32, h: f32)"));
  assert.ok(!tight.systemPrompt.includes("sdf_smooth_union_exp"), "unused WGSL helpers should be dropped");
  // Diagnostics and error region remain intact
  assert.ok(tight.userPrompt.includes("E0308"));
  assert.ok(tight.userPrompt.includes("rect(10, 20, 30, 40);"));
});

test("COACH_WEB_MODELS records context windows and WebLlmCoachBackend passes context_window_size with 4K fallback", async () => {
  const availableUnset = getAvailableCoachModels("");
  assert.deepEqual(
    availableUnset.map((m) => m.id),
    [
      "Qwen3.5-4B-q4f16_1-MLC",
      "Qwen3-4B-q4f16_1-MLC",
      "Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC",
    ],
    "when self-hosted URL is unset, prebuilt web models stay ordered best-first and Gemma 4 entries stay hidden",
  );
  const qwen35 = availableUnset[0];
  const qwen3 = availableUnset[1];
  const ministral = availableUnset[2];
  assert.ok(qwen35 && qwen35.contextWindow === 8192 && qwen35.maxContextWindow >= 262144);
  assert.equal(qwen35.supportsThinking, true);
  assert.equal(defaultCoachModel("").id, qwen35.id, "Qwen3.5 4B stays default while hosting URL is unset");
  assert.ok(qwen3 && qwen3.contextWindow === 8192 && qwen3.supportsThinking === true);
  assert.ok(
    ministral &&
      ministral.license === "Apache-2.0" &&
      ministral.note === "lighter" &&
      ministral.contextWindow === 4096 &&
      ministral.maxContextWindow >= 131072,
  );
  assert.ok(
    !COACH_WEB_MODELS.some((m) => m.id.toLowerCase().includes("codestral")),
    "Codestral must not be in web COACH_WEB_MODELS",
  );
  assert.ok(
    !availableUnset.some((m) => m.id.toLowerCase().includes("gemma")),
    "self-hosted Gemma 4 entries must stay hidden while hosting URL is unset",
  );

  // Existing users with a retired model keep it working when opted in; fresh setups get the active default.
  assert.equal(
    resolveInitialCoachModel("Qwen2.5-Coder-1.5B-Instruct-q4f16_1-MLC", true).id,
    "Qwen2.5-Coder-1.5B-Instruct-q4f16_1-MLC",
  );
  assert.equal(
    resolveInitialCoachModel("Qwen2.5-Coder-1.5B-Instruct-q4f16_1-MLC", true).retired,
    true,
  );
  assert.equal(
    resolveInitialCoachModel("Qwen2.5-Coder-1.5B-Instruct-q4f16_1-MLC", false).id,
    "gemma-4-E4B-it-q4f16_1-MLC",
  );
  assert.equal(resolveInitialCoachModel(null, false).id, "gemma-4-E4B-it-q4f16_1-MLC");
  assert.equal(
    resolveInitialCoachModel("Qwen2.5-Coder-1.5B-Instruct-q4f16_1-MLC", false, "").id,
    qwen35.id,
  );
  assert.equal(resolveInitialCoachModel(null, false, "").id, qwen35.id);
  assert.ok(
    RETIRED_COACH_WEB_MODELS.every((m) => m.retired && m.note === "no longer offered"),
  );

  // Low-RAM device falls back to 4096 for 4B model
  assert.equal(resolveTargetContextWindow(qwen35, 8), 4096);
  assert.equal(resolveTargetContextWindow(qwen35, 16), 8192);

  resetWebLlmRuntimeStateForTest();
  const seenChatOpts = [];
  let attempt = 0;

  setWebLlmImporterForTest(async () => ({
    async CreateMLCEngine(_modelId, _opts, chatOpts) {
      attempt += 1;
      seenChatOpts.push(chatOpts);
      if (attempt === 1) {
        const err = new Error("GPU device lost: out of memory");
        err.name = "DeviceLostError";
        throw err;
      }
      return {
        chat: {
          completions: {
            async create() {
              return (async function* () {
                yield { choices: [{ delta: { content: "ok" } }] };
              })();
            },
          },
        },
        interruptGenerate() {},
        async unload() {},
      };
    },
    async hasModelInCache() {
      return false;
    },
    async deleteModelAllInfoInCache() {},
  }));

  try {
    const backend = new WebLlmCoachBackend();
    await backend.loadModel(qwen35.id, () => {});
    assert.equal(seenChatOpts.length, 2);
    assert.equal(seenChatOpts[0]?.context_window_size, 8192);
    assert.equal(seenChatOpts[1]?.context_window_size, 4096);
    assert.equal(backend.activeContextWindow(qwen35.id), 4096);
  } finally {
    resetWebLlmRuntimeStateForTest();
  }
});

test("formatCoachError maps raw engine errors to short plain messages while keeping details", () => {
  const ctxErr = formatCoachError(
    new Error(
      "ContextWindowSizeExceededError: Prompt tokens exceed context window size: number of prompt tokens: 4647; context window size: 4096",
    ),
  );
  assert.ok(ctxErr.summary.toLowerCase().includes("context window"));
  assert.ok(!ctxErr.summary.includes("ContextWindowSizeExceededError"));
  assert.ok(ctxErr.details.includes("4647"));

  const oomErr = formatCoachError(new Error("DeviceLostError: WebGPU device lost (out of memory)"));
  assert.ok(oomErr.summary.toLowerCase().includes("memory"));
  assert.ok(oomErr.details.includes("DeviceLostError"));

  const gpuErr = formatCoachError(new Error("FeatureSupportError: shader-f16 not supported"));
  assert.ok(gpuErr.summary.toLowerCase().includes("webgpu"));
  assert.ok(gpuErr.details.includes("shader-f16"));

  const netErr = formatCoachError(new Error("TypeError: Failed to fetch model weights"));
  assert.ok(netErr.summary.toLowerCase().includes("download"));
  assert.ok(netErr.details.includes("Failed to fetch"));

  const genericErr = formatCoachError("weird internal failure");
  assert.ok(genericErr.summary.length > 0 && !genericErr.summary.includes("weird internal failure"));
  assert.equal(genericErr.details, "weird internal failure");
});

test("EXPLAIN mode forbids code blocks and strips fenced code blocks while keeping prose and inline identifiers", () => {
  const instr = modeSystemInstruction("explain", true);
  assert.ok(instr.includes("plain prose"));
  assert.ok(instr.includes("No code blocks"));

  const mixed = [
    "In Hipparchia, `rect()` expects `f32` arguments instead of integers. Here's the corrected line:",
    "",
    "```rust",
    "rect(10.0, 20.0, 30.0, 40.0);",
    "```",
    "",
    "Example:",
    "```rust",
    "circle(64.0, 64.0, 20.0);",
    "```",
    "",
    "See https://timrodenbroeker.github.io/hipparchia/reference/rect/ for details.",
  ].join("\n");
  const stripped = stripCodeBlocksForExplain(mixed);
  assert.ok(stripped.includes("`rect()` expects `f32` arguments instead of integers."));
  assert.ok(!stripped.includes("Here's the corrected line:"), "dangling lead-in sentence must be dropped");
  assert.ok(!stripped.includes("Example:"), "standalone lead-in line must be dropped");
  assert.ok(stripped.includes("reference/rect/"));
  assert.ok(!stripped.includes("```"));
  assert.ok(!stripped.includes("rect(10.0, 20.0, 30.0, 40.0);"));

  // Unclosed trailing fence during streaming is also suppressed
  const streaming = "Explanation here. Try this:\n```rust\nfn draw() {";
  assert.equal(formatExplainResponse(streaming, false), "Explanation here.");

  // Code-only reply gets a clean fallback note once finished
  const codeOnly = "```rust\nfn draw() {}\n```";
  assert.match(formatExplainResponse(codeOnly, true), /code block instead of an explanation/i);
});

test("CODE mode splices REPLACE, function, and error-line snippets and hides full listings on failure", async () => {
  const original = [
    "use hipparchia::prelude::*;",
    "fn draw() {",
    "    background(0);",
    "    fill(127);",
    "    circle(64, 64, 40);",
    "}",
    "sketch!(fn draw);",
  ].join("\n");

  const replaceReply = [
    "Pass `f32` literals to `circle()`.",
    "REPLACE 5..5",
    "```rust",
    "circle(64.0, 64.0, 40.0);",
    "```",
  ].join("\n");

  const verified = await verifyCodeFixWith(
    replaceReply,
    async (src) => ({
      ok:
        src.includes("use hipparchia::prelude::*;") &&
        src.includes("    circle(64.0, 64.0, 40.0);") &&
        src.includes("sketch!(fn draw);"),
    }),
    { originalSource: original, errorLine: 5 },
  );
  assert.equal(verified.ok, true);
  if (verified.ok) {
    const diff = formatCodeDiffSummary(replaceReply, original, verified.code, 2);
    assert.equal(diff.prose, "Pass `f32` literals to `circle()`.");
    assert.ok(!diff.prose.includes("REPLACE"));
    assert.ok(diff.diffText.includes("-    circle(64, 64, 40);"));
    assert.ok(diff.diffText.includes("+    circle(64.0, 64.0, 40.0);"));
  }

  // Inline REPLACE with :col and `...` before ```rust also splices cleanly
  const inlineReplace = "REPLACE 5:9 ... 5:9 ```rust\ncircle(64.0, 64.0, 40.0);\n```";
  const inlineCands = buildCodeFixCandidates(inlineReplace, { originalSource: original, errorLine: 5 });
  assert.ok(inlineCands[0]?.includes("    circle(64.0, 64.0, 40.0);"));
  assert.equal(formatCodeRationale(inlineReplace), "");

  // Single-line snippet without REPLACE still splices cleanly at errorLine
  const singleLineReply = "Use floats:\n```rust\ncircle(64.0, 64.0, 40.0);\n```";
  const cands = buildCodeFixCandidates(singleLineReply, { originalSource: original, errorLine: 5 });
  assert.ok(cands.some((c) => c.includes("    circle(64.0, 64.0, 40.0);") && c.includes("sketch!(fn draw);")));

  // Inline backtick statement fallback when a tiny model omits triple backticks
  const backtickReply = "The fixed line is `circle(64.0, 64.0, 40.0);`.";
  const btCands = buildCodeFixCandidates(backtickReply, { originalSource: original, errorLine: 5 });
  assert.ok(btCands[0]?.includes("    circle(64.0, 64.0, 40.0);"));

  // Failed CODE rationale strips whole-file listings and REPLACE headers
  const verboseFailed = [
    "Convert the coordinates to `f32`. Here's the corrected sketch:",
    "```rust",
    "  1 | use hipparchia::prelude::*;",
    "  2 | fn draw() { circle(64, 64, 40); }",
    "```",
  ].join("\n");
  const rationale = formatCodeRationale(verboseFailed);
  assert.equal(rationale, "Convert the coordinates to `f32`.");
  assert.ok(!rationale.includes("1 | use hipparchia"));
});

test("CODE mode line diff shows only changed hunks with context lines and +/- markers", () => {
  const original = [
    "use hipparchia::prelude::*;",
    "",
    "fn draw() {",
    "    background(0);",
    "    fill(127);",
    "    rect(10, 20, 30, 40);",
    "    circle(64.0, 64.0, 20.0);",
    "    line(0.0, 0.0, 10.0, 10.0);",
    "    square(5.0, 5.0, 12.0);",
    "}",
    "",
    "sketch!(fn draw);",
  ].join("\n");

  const updated = original.replace("rect(10, 20, 30, 40);", "rect(10.0, 20.0, 30.0, 40.0);");
  const hunks = computeLineDiff(original, updated, 2);
  assert.equal(hunks.length, 1);
  assert.equal(hunks[0].header, "@@ -4,5 +4,5 @@");

  const summary = formatCodeDiffSummary(
    "Changed `rect()` arguments to `f32` floats.\n```rust\n" + updated + "\n```",
    original,
    updated,
    2,
  );
  assert.equal(summary.prose, "Changed `rect()` arguments to `f32` floats.");
  assert.ok(summary.diffText.includes("-    rect(10, 20, 30, 40);"));
  assert.ok(summary.diffText.includes("+    rect(10.0, 20.0, 30.0, 40.0);"));
  assert.ok(summary.diffText.includes("     fill(127);"), "includes 2 lines of context above");
  assert.ok(summary.diffText.includes("     circle(64.0, 64.0, 20.0);"), "includes context below");
  assert.ok(!summary.diffText.includes("sketch!(fn draw);"), "omits distant unchanged lines");
  assert.ok(!summary.diffText.includes("use hipparchia"), "omits distant top lines");

  const identical = formatCodeDiffSummary("No change", original, original, 2);
  assert.equal(identical.hunks.length, 0);
  assert.equal(identical.diffText, "(No lines changed.)");
});

test("CODE splice drops leading and trailing statements duplicating adjacent unchanged lines", async () => {
  const original = [
    "use hipparchia::prelude::*;",
    "fn draw() {",
    "    push();",
    "    fill(127);",
    "    circle(x, 64.0, 40);",
    "    pop();",
    "}",
    "sketch!(fn draw);",
  ].join("\n");

  // Same-line leading duplicate (`fill(127);` is already on line 4)
  const sameLineLead = "Fix line 5: `fill(127); circle(x, 64.0, 40.0);`.";
  const cands1 = buildCodeFixCandidates(sameLineLead, { originalSource: original, errorLine: 5 });
  assert.equal(cands1.length, 1);
  assert.equal((cands1[0].match(/fill\(127\);/g) || []).length, 1, "fill(127) must not duplicate");
  const diff1 = formatCodeDiffSummary(sameLineLead, original, cands1[0], 1);
  assert.ok(diff1.diffText.includes("-    circle(x, 64.0, 40);"));
  assert.ok(diff1.diffText.includes("+    circle(x, 64.0, 40.0);"));
  assert.ok(!diff1.diffText.includes("+    fill(127);"));

  // Multi-line leading & trailing duplicates with extra whitespace
  const multiLineOverlap = [
    "```rust",
    "  fill(127);  ",
    "  circle(x, 64.0, 40.0);",
    "  pop();",
    "```",
  ].join("\n");
  const cands2 = buildCodeFixCandidates(multiLineOverlap, { originalSource: original, errorLine: 5 });
  assert.equal((cands2[0].match(/fill\(127\);/g) || []).length, 1);
  assert.equal((cands2[0].match(/pop\(\);/g) || []).length, 1);
  assert.ok(cands2[0].includes("    circle(x, 64.0, 40.0);"));

  // Same-line trailing duplicate (`pop();` is already on line 6) via REPLACE 5..5
  const replaceTrail = [
    "REPLACE 5..5",
    "```rust",
    "circle(x, 64.0, 40.0);   pop();",
    "```",
  ].join("\n");
  const cands3 = buildCodeFixCandidates(replaceTrail, { originalSource: original, errorLine: 5 });
  assert.equal((cands3[0].match(/pop\(\);/g) || []).length, 1);
  const diff3 = formatCodeDiffSummary(replaceTrail, original, cands3[0], 1);
  assert.ok(diff3.diffText.includes("-    circle(x, 64.0, 40);"));
  assert.ok(diff3.diffText.includes("+    circle(x, 64.0, 40.0);"));
});

test("think-tag stripping handles complete, empty, streaming partial, nested, and unterminated blocks", () => {
  // Empty think block (reproduces Qwen3.5 2B screenshot)
  const empty = splitThinkingOutput("<think>\n\n</think>\n\nThe dithering works.", false);
  assert.equal(empty.answer, "The dithering works.");
  assert.equal(empty.thoughts, "");
  assert.equal(empty.isThinking, false);

  // Complete non-empty think block
  const complete = splitThinkingOutput(
    "<think>Check Floyd-Steinberg error diffusion.</think>\n\nUse **Floyd-Steinberg**.",
    false,
  );
  assert.equal(complete.answer, "Use **Floyd-Steinberg**.");
  assert.equal(complete.thoughts, "Check Floyd-Steinberg error diffusion.");
  assert.equal(complete.isThinking, false);

  // Open <think> while streaming -> hidden until closed
  const openStream = splitThinkingOutput("<think>still reasoning about dither", true);
  assert.equal(openStream.answer, "");
  assert.equal(openStream.thoughts, "");
  assert.equal(openStream.isThinking, true);

  // Partial opening tag prefix while streaming -> held back (no flicker)
  assert.equal(splitThinkingOutput("Answer<thi", true).answer, "Answer");
  assert.equal(splitThinkingOutput("Answer<", true).answer, "Answer");
  assert.equal(splitThinkingOutput("Answer<thi", false).answer, "Answer<thi");
  // Non-tag `<` in prose is NOT held back
  assert.equal(splitThinkingOutput("if x < 10", true).answer, "if x < 10");

  // Unterminated <think> when finished -> never leaks raw tags
  const unterm = splitThinkingOutput("<think>cut off mid thought", false);
  assert.equal(unterm.answer, "");
  assert.equal(unterm.thoughts, "cut off mid thought");
  assert.equal(unterm.isThinking, false);

  // Nested <think> and stray </think>
  const nested = splitThinkingOutput(
    "<think>outer <think>inner</think> tail</think>\nVisible answer.</think>",
    false,
  );
  assert.equal(nested.answer, "Visible answer.");
  assert.equal(nested.thoughts, "outer inner tail");
  assert.ok(!nested.answer.includes("<think>"));
  assert.ok(!nested.answer.includes("</think>"));

  // Case-insensitive & multiple blocks
  const multi = splitThinkingOutput("<THINK>one</THINK>Part A.<think>two</think> Part B.", false);
  assert.equal(multi.answer, "Part A. Part B.");
  assert.equal(multi.thoughts, "one\n\ntwo");

  // Think blocks are also stripped before EXPLAIN and CODE extraction
  assert.equal(
    formatExplainResponse("<think>plan</think>\n`rect()` takes `f32`.", true),
    "`rect()` takes `f32`.",
  );
  const codeWithThink =
    "<think>maybe `rect(1, 2, 3, 4);`</think>\nUse floats.\n```rust\nrect(1.0, 2.0, 3.0, 4.0);\n```";
  const cands = buildCodeFixCandidates(codeWithThink, {
    originalSource: "fn draw() {\n    rect(1, 2, 3, 4);\n}\nsketch!(fn draw);\n",
    errorLine: 2,
  });
  assert.ok(cands.some((c) => c.includes("rect(1.0, 2.0, 3.0, 4.0);")));
});

test("coach markdown subset renders formatting, syntax-highlighted code, links, and escapes raw HTML", () => {
  const md = [
    "## Dithering",
    "",
    "Uses **Floyd-Steinberg** and *error diffusion* via `dither(DitherAlgorithm::Floyd, 3)` and frame_count().",
    "",
    "- See [dither reference](https://timrodenbroeker.github.io/hipparchia/reference/dither/)",
    "- Bare link: https://example.com/guide.",
    "",
    "1. First step",
    "2. Second step",
    "",
    "```rust",
    "fn draw() { fill(127); }",
    "```",
    "",
    "```wgsl",
    "fn shade(uv: vec2f, color: vec4f) -> vec4f { return color; }",
    "```",
  ].join("\n");

  const blocks = parseCoachMarkdown(md);
  assert.equal(blocks.length, 6);
  assert.equal(blocks[0].kind, "heading");
  assert.equal(blocks[1].kind, "paragraph");
  assert.equal(blocks[2].kind, "bullet_list");
  assert.equal(blocks[3].kind, "ordered_list");
  assert.equal(blocks[4].kind, "code_block");
  assert.equal(blocks[5].kind, "code_block");

  const html = renderCoachMarkdownToHtml(md);
  assert.ok(html.includes('<div class="coach-md-heading"'));
  assert.ok(html.includes('<strong class="coach-md-bold">Floyd-Steinberg</strong>'));
  assert.ok(html.includes('<em class="coach-md-italic">error diffusion</em>'));
  assert.ok(html.includes('<code class="coach-md-code">dither(DitherAlgorithm::Floyd, 3)</code>'));
  assert.ok(html.includes("frame_count()"), "snake_case must not be italicized");
  assert.ok(!html.includes("<em class=\"coach-md-italic\">count</em>"));
  assert.ok(html.includes('<ul class="coach-md-list">'));
  assert.ok(html.includes('<ol class="coach-md-list coach-md-olist">'));
  assert.ok(html.includes('href="https://timrodenbroeker.github.io/hipparchia/reference/dither/"'));
  assert.ok(html.includes('href="https://example.com/guide"'));
  assert.ok(html.includes('class="tok-keyword">fn</span>'), "Rust fenced block uses syntax tokens");
  assert.ok(html.includes('class="tok-type">vec2f</span>'), "WGSL fenced block uses syntax tokens");

  // Strict HTML escaping & unsafe URL rejection
  const hostile = [
    '<script>alert("xss")</script> and <img src=x onerror=alert(1)>',
    "Try [bad](javascript:alert(1)) or `<svg onload=alert(1)>`.",
    "```rust",
    'let s = "<script>evil</script>";',
    "```",
  ].join("\n");
  const safeHtml = renderCoachMarkdownToHtml(hostile);
  assert.ok(!safeHtml.includes("<script>"));
  assert.ok(!safeHtml.includes("<img "));
  assert.ok(!safeHtml.includes("<svg "));
  assert.ok(!safeHtml.includes("<a "), "unsafe javascript: URL must not render as an <a> link");
  assert.ok(!safeHtml.includes('href="javascript:'));
  assert.ok(safeHtml.includes("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;"));

  // Unclosed fence while streaming renders cleanly as a code block without leaking ```
  const streamingFence = "Here is code:\n```rust\nfn draw() {";
  const streamBlocks = parseCoachMarkdown(streamingFence);
  assert.equal(streamBlocks.length, 2);
  assert.equal(streamBlocks[1].kind, "code_block");
  if (streamBlocks[1].kind === "code_block") {
    assert.equal(streamBlocks[1].closed, false);
    assert.equal(streamBlocks[1].code, "fn draw() {");
  }
});

test("coach prompt history preserves chronological order and drops oldest turns within token budget", () => {
  const sketch = "use hipparchia::prelude::*;\nfn draw() { circle(64.0, 64.0, 30.0); }\nsketch!(fn draw);\n";
  const manyTurns = [];
  for (let i = 1; i <= 25; i++) {
    manyTurns.push({
      user: `Question ${i}: explain detail ${i} about the gradient and circle.`,
      assistant: `<think>hidden ${i}</think>Answer ${i}: ` + "dither gradient circle detail ".repeat(25),
    });
  }

  for (const mode of ["hint", "explain", "code"]) {
    const prompt = assembleCoachPrompt({
      mode,
      question: "What about the circle?",
      sketchSource: sketch,
      diagnostics: [],
      focusedDiagnostic: null,
      contextWindow: 4096,
      history: manyTurns,
    });
    const budget = promptTokenBudget(4096, mode);
    assert.ok(
      prompt.estimatedTokens <= budget,
      `mode=${mode}: estimatedTokens ${prompt.estimatedTokens} > budget ${budget}`,
    );
    assert.ok(prompt.historyMessages.length >= 2, "must include recent exchange(s)");
    assert.equal(prompt.historyMessages.length % 2, 0, "history messages must be user/assistant pairs");
    assert.ok(prompt.historyMessages.length < manyTurns.length * 2, "oldest turns must be dropped");

    // Newest turn is at the end (chronological order), oldest dropped first
    const lastUser = prompt.historyMessages[prompt.historyMessages.length - 2];
    const lastAsst = prompt.historyMessages[prompt.historyMessages.length - 1];
    assert.equal(lastUser.role, "user");
    assert.equal(lastAsst.role, "assistant");
    assert.ok(lastUser.content.includes("Question 25:"));
    assert.ok(lastAsst.content.includes("Answer 25:"));
    assert.ok(!lastAsst.content.includes("<think>"), "history must strip <think> blocks");
    assert.ok(
      !prompt.historyMessages.some((m) => m.content.includes("Question 1:")),
      "oldest turn 1 must be dropped first",
    );
  }
});

test("WebLlmCoachBackend uses Web Worker, sends enable_thinking=false only for thinking models, and passes history", async () => {
  assert.equal(isThinkingCapableModel("Qwen3.5-2B-q4f16_1-MLC"), true);
  assert.equal(isThinkingCapableModel("qwen3-4b"), true);
  assert.equal(isThinkingCapableModel("Qwen2.5-Coder-1.5B-Instruct-q4f16_1-MLC"), false);
  assert.equal(isThinkingCapableModel("Llama-3.2-1B-Instruct-q4f16_1-MLC"), false);

  // User turn label formatting
  assert.equal(
    formatUserTurnLabel("hint", "How does dithering work?", null),
    "[HINT] How does dithering work?",
  );
  assert.equal(
    formatUserTurnLabel("explain", "", {
      severity: "error",
      code: "E0308",
      message: "mismatched types",
      label: null,
      file: "sketch.rs",
      line: 32,
      col: 5,
      colEnd: 8,
    }),
    "[EXPLAIN] line 32: E0308: mismatched types",
  );
  assert.equal(formatHistoryUserText("hint", "  What about the circle?  ", null), "What about the circle?");

  resetWebLlmRuntimeStateForTest();
  const capturedReqs = [];
  let workerEngineCalls = 0;
  let workerTerminated = 0;
  let paceCalls = 0;

  setCoachWorkerFactoryForTest(() => ({
    postMessage() {},
    terminate() {
      workerTerminated += 1;
    },
  }));

  setWebLlmImporterForTest(async () => ({
    async CreateMLCEngine() {
      throw new Error("should use CreateWebWorkerMLCEngine when worker is available");
    },
    async CreateWebWorkerMLCEngine(_worker, _modelId, opts) {
      workerEngineCalls += 1;
      opts?.initProgressCallback?.({ progress: 1, text: "ready" });
      return {
        chat: {
          completions: {
            async create(req) {
              capturedReqs.push(req);
              return (async function* () {
                yield { choices: [{ delta: { content: "Part 1 " } }] };
                yield { choices: [{ delta: { content: "Part 2" } }] };
              })();
            },
          },
        },
        interruptGenerate() {},
        async unload() {},
      };
    },
    async hasModelInCache() {
      return false;
    },
    async deleteModelAllInfoInCache() {},
  }));

  try {
    const backend = new WebLlmCoachBackend();
    const qwen35 = "Qwen3.5-4B-q4f16_1-MLC";
    await backend.loadModel(qwen35, () => {});
    assert.equal(workerEngineCalls, 1);

    const prompt = assembleCoachPrompt({
      mode: "hint",
      question: "What about the circle?",
      sketchSource: "fn draw() { circle(64.0, 64.0, 30.0); }",
      diagnostics: [],
      focusedDiagnostic: null,
      history: [{ user: "How does dithering work?", assistant: "It uses Floyd-Steinberg." }],
    });
    const out = await backend.streamChat({
      modelId: qwen35,
      prompt,
      signal: new AbortController().signal,
      onDelta: () => {},
      paceDecode: async () => {
        paceCalls += 1;
      },
    });
    assert.equal(out, "Part 1 Part 2");
    assert.equal(paceCalls, 2);
    assert.equal(capturedReqs[0].extra_body?.enable_thinking, false);
    assert.equal(capturedReqs[0].messages.length, 4); // system + prev user + prev assistant + current user
    assert.equal(capturedReqs[0].messages[1].role, "user");
    assert.equal(capturedReqs[0].messages[1].content, "How does dithering work?");
    assert.equal(capturedReqs[0].messages[2].role, "assistant");

    // Non-thinking model must NOT send extra_body.enable_thinking
    const ministral = "Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC";
    await backend.loadModel(ministral, () => {});
    assert.equal(workerTerminated, 1, "switching models must terminate previous worker");
    await backend.streamChat({
      modelId: ministral,
      prompt,
      signal: new AbortController().signal,
      onDelta: () => {},
    });
    assert.equal(capturedReqs[1].extra_body, undefined);

    await backend.removeModel(ministral);
    assert.equal(workerTerminated, 2, "removeModel must terminate active worker");
  } finally {
    resetWebLlmRuntimeStateForTest();
  }
});

test("estimateTokens stays above recorded real tokenizer counts", () => {
  // Empirical prompt_tokens recorded on 01_circle_int_literals (HINT, 9,708 bytes):
  // Gemma 4 = 4,049; Ministral 3 = 3,853; Qwen3.5 = 3,836; Qwen2.5 = 3,751.
  const est = estimateTokens("a".repeat(9708));
  for (const [model, real] of [
    ["Gemma 4", 4049],
    ["Ministral 3", 3853],
    ["Qwen3.5", 3836],
    ["Qwen2.5", 3751],
  ]) {
    assert.ok(est >= real, `estimateTokens (${est}) underestimated ${model} (${real})`);
  }
});

test("trimmed API card keeps snake_case APIs for Processing camelCase calls", () => {
  const sketch = [
    "use hipparchia::prelude::*;",
    "",
    "fn draw() {",
    "    background(0);",
    "    rectMode(CENTER);",
    "    noFill();",
    "    stroke(127);",
    "    strokeWeight(2.0);",
    "    rect(64.0, 64.0, 60.0, 40.0);",
    "}",
    "",
    "sketch!(fn draw);",
  ].join("\n");
  const diags = [
    {
      severity: "error",
      code: "E0425",
      message: "cannot find function `rectMode` in this scope",
      label: null,
      file: "sketch.rs",
      line: 5,
      col: 5,
      colEnd: 13,
    },
    {
      severity: "error",
      code: "E0425",
      message: "cannot find function `noFill` in this scope",
      label: null,
      file: "sketch.rs",
      line: 6,
      col: 5,
      colEnd: 11,
    },
    {
      severity: "error",
      code: "E0425",
      message: "cannot find function `strokeWeight` in this scope",
      label: null,
      file: "sketch.rs",
      line: 8,
      col: 5,
      colEnd: 17,
    },
  ];
  const prompt = assembleCoachPrompt({
    mode: "code",
    question: "",
    sketchSource: sketch,
    diagnostics: diags,
    focusedDiagnostic: diags[0],
    contextWindow: 4096,
  });
  assert.equal(prompt.apiCardTrimmed, true);
  assert.ok(prompt.systemPrompt.includes("fn rect_mode(mode: RectMode)"));
  assert.ok(prompt.systemPrompt.includes("fn no_fill()"));
  assert.ok(prompt.systemPrompt.includes("fn stroke_weight(w: f32)"));
});

test("COACH_API_CARD clarifies highlight() sets fill to spot color and fill() overrides it", () => {
  const lower = COACH_API_CARD.toLowerCase();
  assert.ok(
    lower.includes("highlight") &&
      lower.includes("spot color") &&
      lower.includes("fill()") &&
      lower.includes("override"),
  );
});

test("BM25 retrieval fixes circle/rotate/sketch bakeoff cases and reserves doc room in 4K CODE mode", () => {
  const circleDiag = {
    severity: "error",
    code: "E0308",
    message: "arguments to this function are incorrect",
    label: null,
    file: "sketch.rs",
    line: 6,
    col: 5,
    colEnd: 11,
  };
  const circlePrompt = assembleCoachPrompt({
    mode: "code",
    question: "",
    sketchSource:
      "use hipparchia::prelude::*;\n\nfn draw() {\n    background(0);\n    fill(127);\n    circle(64, 64, 40);\n}\n\nsketch!(fn draw);\n",
    diagnostics: [circleDiag],
    focusedDiagnostic: circleDiag,
    contextWindow: 4096,
  });
  assert.ok(circlePrompt.retrievedDocs.length >= 1, "4K CODE mode must reserve at least 1 ref page");
  assert.equal(circlePrompt.retrievedDocs[0].slug, "circle");

  const rotatePrompt = assembleCoachPrompt({
    mode: "hint",
    question: "Why is my square rotating so slowly?",
    sketchSource:
      "use hipparchia::prelude::*;\n\nfn draw() {\n    background(0);\n    rect_mode(RectMode::Center);\n    translate(64.0, 64.0);\n    let angle = frame_count() as f32 * 0.05;\n    rotate(angle);\n    fill(127);\n    square(0.0, 0.0, 48.0);\n}\n\nsketch!(fn draw);\n",
    diagnostics: [],
    focusedDiagnostic: null,
    contextWindow: 4096,
  });
  assert.equal(rotatePrompt.retrievedDocs[0]?.slug, "rotate");

  const e0601 = {
    severity: "error",
    code: "E0601",
    message: "`main` function not found in crate `hipparchia_user_sketch`",
    label: "consider adding a `main` function to `src/main.rs`",
    file: "sketch.rs",
    line: 7,
    col: 2,
    colEnd: 2,
  };
  const e0601Prompt = assembleCoachPrompt({
    mode: "code",
    question: "",
    sketchSource:
      "use hipparchia::prelude::*;\n\nfn draw() {\n    background(10);\n    fill(120);\n    circle(64.0, 64.0, 48.0);\n}\n",
    diagnostics: [e0601],
    focusedDiagnostic: e0601,
    contextWindow: 4096,
  });
  assert.equal(e0601Prompt.retrievedDocs[0]?.slug, "sketch");
});

test("web CODE gate validates WGSL via hipparchia_wasm::validate_wgsl_shader and surfaces naga root cause", async () => {
  const wasmJs = await import("../pkg/wasm/hipparchia_wasm.js");
  const wasmBytes = fs.readFileSync(
    path.join(REPO_ROOT, "web", "pkg", "wasm", "hipparchia_wasm_bg.wasm"),
  );
  wasmJs.initSync({ module: wasmBytes });
  const validateWgsl = (src, uniformsSpec) => {
    const err = wasmJs.validate_wgsl_shader(src, uniformsSpec);
    if (!err) return null;
    try {
      return { message: err.message, line: err.line, column: err.column };
    } finally {
      err.free();
    }
  };

  const brokenWgslReply = [
    "Here is the shader:",
    "```rust",
    "use hipparchia::prelude::*;",
    "#[derive(Default)] struct S { shader: PixelShader }",
    "impl Sketch for S {",
    "    fn setup(&mut self) {",
    '        self.shader = PixelShader::new(r#"',
    "            fn shade(uv: vec2f, color: vec4f) -> vec4f {",
    "                let g = uv.x;",
    "                return vec3f(g, g, g);",
    "            }",
    '        "#);',
    "    }",
    "    fn draw(&mut self) { draw_shader(&self.shader); }",
    "}",
    "sketch!(S);",
    "```",
  ].join("\n");

  const rejected = await verifyCodeFixWith(
    brokenWgslReply,
    async () => ({ ok: true }),
    undefined,
    validateWgsl,
  );
  assert.equal(rejected.ok, false);
  if (!rejected.ok) {
    assert.ok(rejected.reason.includes("[WGSL]"), `got: ${rejected.reason}`);
    assert.ok(
      rejected.reason.toLowerCase().includes("does not match"),
      `expected naga root cause in reason, got: ${rejected.reason}`,
    );
  }

  const fixedWgslReply = brokenWgslReply.replace(
    "return vec3f(g, g, g);",
    "return vec4f(g, g, g, 1.0);",
  );
  const accepted = await verifyCodeFixWith(
    fixedWgslReply,
    async () => ({ ok: true }),
    undefined,
    validateWgsl,
  );
  assert.equal(accepted.ok, true);
});

test("WebLlmCoachBackend ignores reasoning_content, errors if starved, and disables thinking for Gemma 4", async () => {
  assert.equal(isThinkingCapableModel("gemma-4-E2B-it-q4f16_1-MLC"), true);
  assert.equal(isThinkingCapableModel("gemma4:e4b"), true);
  assert.equal(isThinkingCapableModel("smollm3:3b"), true);

  resetWebLlmRuntimeStateForTest();
  let callIdx = 0;
  const seenReqs = [];
  setWebLlmImporterForTest(async () => ({
    async CreateMLCEngine() {
      return {
        chat: {
          completions: {
            async create(req) {
              seenReqs.push(req);
              const idx = callIdx++;
              return (async function* () {
                if (idx === 0) {
                  yield { choices: [{ delta: { reasoning_content: "hidden thinking" } }] };
                  yield { choices: [{ delta: { content: "Visible answer." } }] };
                } else {
                  yield { choices: [{ delta: { reasoning_content: "exhausted budget" } }] };
                }
              })();
            },
          },
        },
        interruptGenerate() {},
        async unload() {},
      };
    },
    async hasModelInCache() {
      return false;
    },
    async deleteModelAllInfoInCache() {},
  }));

  try {
    const backend = new WebLlmCoachBackend();
    await backend.loadModel("gemma-4-E2B-it-q4f16_1-MLC", () => {});
    const prompt = assembleCoachPrompt({
      mode: "hint",
      question: "help",
      sketchSource: "fn draw() { circle(64, 64, 40); }",
      diagnostics: [],
      focusedDiagnostic: null,
    });
    const text = await backend.streamChat({
      modelId: "gemma-4-E2B-it-q4f16_1-MLC",
      prompt,
      signal: new AbortController().signal,
      onDelta: () => {},
    });
    assert.equal(text, "Visible answer.");
    assert.equal(seenReqs[0].extra_body?.enable_thinking, false);

    await assert.rejects(
      () =>
        backend.streamChat({
          modelId: "gemma-4-E2B-it-q4f16_1-MLC",
          prompt,
          signal: new AbortController().signal,
          onDelta: () => {},
        }),
      /reasoning tokens/i,
    );
    const mapped = formatCoachError(new Error("The model returned only hidden reasoning tokens"));
    assert.ok(mapped.summary.toLowerCase().includes("reasoning"));
  } finally {
    resetWebLlmRuntimeStateForTest();
  }
});

test("ASK mode labels typed questions as [ASK] and states 0-error build status for bouncing-ball no-problem case", () => {
  const variablesSketch = fs.readFileSync(
    path.join(REPO_ROOT, "examples", "variables.rs"),
    "utf8",
  );
  const userMsg =
    "the canvas is white and the ball is bouncing correctly in black. that's the intended render, so there is no issues";

  assert.equal(formatUserTurnLabel("ask", userMsg, null), `[ASK] ${userMsg}`);

  const prompt = assembleCoachPrompt({
    mode: "ask",
    question: userMsg,
    sketchSource: variablesSketch,
    diagnostics: [],
    focusedDiagnostic: null,
    contextWindow: 8192,
  });
  assert.ok(prompt.systemPrompt.includes("Mode: ASK"));
  assert.ok(
    prompt.systemPrompt.includes("Trust their description of what they see on the canvas") &&
      prompt.systemPrompt.includes("do not look for one"),
  );
  assert.ok(
    prompt.userPrompt.toLowerCase().includes("the sketch compiles and runs with no errors"),
    `expected explicit clean-build status in userPrompt, got: ${prompt.userPrompt}`,
  );
  assert.ok(prompt.userPrompt.includes(userMsg));
});

test("HINT mode forbids and strips multi-line code blocks while allowing at most one concise snippet", () => {
  const instr = modeSystemInstruction("hint", true);
  assert.ok(instr.includes("Do not write the fixed line or a code block"));
  assert.ok(instr.includes("Give one short hint"));

  const fullDump = [
    "Check the order of calls. Here is the updated sketch:",
    "",
    "```rust",
    "use hipparchia::prelude::*;",
    "fn draw() {",
    "    background(120);",
    "    circle(64.0, 64.0, 16.0);",
    "}",
    "sketch!(fn draw);",
    "```",
    "",
    "See https://timrodenbroeker.github.io/hipparchia/reference/circle/.",
  ].join("\n");
  const stripped = formatHintResponse(fullDump, true);
  assert.ok(stripped.includes("Check the order of calls."));
  assert.ok(!stripped.includes("Here is the updated sketch:"));
  assert.ok(!stripped.includes("use hipparchia::prelude::*;"));
  assert.ok(!stripped.includes("sketch!(fn draw);"));
  assert.ok(stripped.includes("reference/circle/"));

  // Concise one-line snippet is allowed
  const oneLiner =
    "Pass `f32` values to `circle()`:\n```rust\ncircle(64.0, 64.0, 40.0);\n```\nSee https://timrodenbroeker.github.io/hipparchia/reference/circle/.";
  assert.ok(stripLongCodeBlocksForHint(oneLiner).includes("circle(64.0, 64.0, 40.0);"));

  // Unclosed fence while streaming stays hidden
  const streaming = "Check the types. Try this:\n```rust\nuse hipparchia::prelude::*;";
  assert.equal(formatHintResponse(streaming, false), "Check the types.");

  // Code-only reply gets a clean fallback note once finished
  const codeOnly = "```rust\nfn draw() {\n    circle(64.0, 64.0, 40.0);\n}\n```";
  assert.match(formatHintResponse(codeOnly, true), /full code block instead of a short hint/i);
});

test("web remote endpoint validation enforces HTTPS-only on HTTPS pages and allows HTTP on localhost dev", () => {
  // Loopback hostname checks
  assert.equal(isLoopbackHostname("localhost"), true);
  assert.equal(isLoopbackHostname("127.0.0.1"), true);
  assert.equal(isLoopbackHostname("127.0.1.5"), true);
  assert.equal(isLoopbackHostname("::1"), true);
  assert.equal(isLoopbackHostname("[::1]"), true);
  assert.equal(isLoopbackHostname("192.168.1.50"), false);
  assert.equal(isLoopbackHostname("ollama.example.com"), false);

  const httpsPage = { protocol: "https:", hostname: "timrodenbroeker.github.io" };
  const okHttps = validateWebRemoteEndpoint("https://Ollama.Example.com", httpsPage);
  assert.equal(okHttps.ok, true);
  if (okHttps.ok) {
    assert.equal(okHttps.baseUrl, "https://ollama.example.com/v1");
    assert.equal(okHttps.hostKey, "ollama.example.com");
    assert.equal(okHttps.isLoopback, false);
  }

  // Plain http:// blocked on HTTPS editor with mixed-content explanation
  const blockedHttp = validateWebRemoteEndpoint("http://ollama.example.com/v1", httpsPage);
  assert.equal(blockedHttp.ok, false);
  if (!blockedHttp.ok) {
    assert.match(blockedHttp.error, /mixed content/i);
    assert.match(blockedHttp.error, /https:\/\//i);
  }
  const blockedLocalHttp = validateWebRemoteEndpoint("http://127.0.0.1:11434/v1", httpsPage);
  assert.equal(blockedLocalHttp.ok, false);
  if (!blockedLocalHttp.ok) {
    assert.match(blockedLocalHttp.error, /mixed content/i);
  }

  // Plain http:// allowed when served from localhost for development
  const devPage = { protocol: "http:", hostname: "127.0.0.1" };
  const okDevHttp = validateWebRemoteEndpoint("http://192.168.1.50:11434", devPage);
  assert.equal(okDevHttp.ok, true);
  if (okDevHttp.ok) {
    assert.equal(okDevHttp.baseUrl, "http://192.168.1.50:11434/v1");
    assert.equal(okDevHttp.hostKey, "192.168.1.50:11434");
  }
  const okDevLocal = validateWebRemoteEndpoint("http://localhost:11434/v1/", devPage);
  assert.equal(okDevLocal.ok, true);
  if (okDevLocal.ok) {
    assert.equal(okDevLocal.baseUrl, "http://localhost:11434/v1");
    assert.equal(okDevLocal.isLoopback, true);
  }

  // Non-localhost HTTP page rejects http:// remote server
  const lanEditor = { protocol: "http:", hostname: "192.168.1.10" };
  assert.equal(validateWebRemoteEndpoint("http://192.168.1.50:11434/v1", lanEditor).ok, false);
  assert.equal(validateWebRemoteEndpoint("https://ollama.example.com/v1", lanEditor).ok, true);

  // Invalid inputs rejected
  assert.equal(validateWebRemoteEndpoint("", devPage).ok, false);
  assert.equal(validateWebRemoteEndpoint("ftp://ollama.example.com/v1", devPage).ok, false);
  assert.equal(validateWebRemoteEndpoint("https://user:pass@ollama.example.com/v1", httpsPage).ok, false);
  assert.equal(validateWebRemoteEndpoint("https://ollama.example.com/v1?x=1", httpsPage).ok, false);
  assert.equal(validateWebRemoteEndpoint("https://ollama.example.com/v1#h", httpsPage).ok, false);
});

test("RemoteCoachBackend enforces per-host confirmation before any fetch, never loads WebLLM, and parses server context", async () => {
  resetWebLlmRuntimeStateForTest();
  let webLlmImportCalls = 0;
  setWebLlmImporterForTest(async () => {
    webLlmImportCalls += 1;
    throw new Error("Remote engine must NEVER load WebLLM");
  });

  // Per-host storage round-trip
  const stored = serializeTrustedRemoteHosts(new Set(["Ollama.Example.com", "192.168.1.50:11434"]));
  const parsedHosts = parseTrustedRemoteHosts(stored);
  assert.equal(parsedHosts.has("ollama.example.com"), true);
  assert.equal(parsedHosts.has("192.168.1.50:11434"), true);
  assert.equal(parsedHosts.has("other.example.com"), false);
  assert.equal(
    remoteHostNoticeMessage("ollama.example.com"),
    "Your sketch code and questions will be sent to ollama.example.com. Only use servers you trust.",
  );

  const seenRequests = [];
  const fakeFetch = async (input, init) => {
    const url = String(input);
    seenRequests.push({ url, init });
    if (url.endsWith("/models")) {
      return new Response(
        JSON.stringify({
          object: "list",
          data: [
            { id: "qwen4:32b", max_model_len: 16384 },
            { id: "plain-model" },
          ],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }
    const sse = [
      'data: {"choices":[{"delta":{"content":"Use floats: "}}]}',
      'data: {"choices":[{"delta":{"content":"`rect(10.0, 20.0, 30.0, 40.0)`."}}]}',
      "data: [DONE]",
      "",
    ].join("\n\n");
    return new Response(sse, {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    });
  };

  try {
    const backend = new RemoteCoachBackend({
      endpoint: "https://ollama.example.com/v1",
      trustedHosts: new Set(),
      pageLocation: { protocol: "https:", hostname: "timrodenbroeker.github.io" },
      fetchFn: fakeFetch,
    });

    const prompt = assembleCoachPrompt({
      mode: "hint",
      question: "Why does rect fail?",
      sketchSource: "fn draw() { rect(10, 20, 30, 40); }",
      diagnostics: [],
      focusedDiagnostic: null,
      contextWindow: 16384,
      history: [{ user: "First?", assistant: "First answer." }],
    });

    // 1. Before confirmation: ZERO network calls for fetchModels, loadModel, or streamChat
    await assert.rejects(() => backend.fetchModels(), /Confirmation required/i);
    await assert.rejects(() => backend.loadModel("qwen4:32b", () => {}), /Confirmation required/i);
    await assert.rejects(
      () =>
        backend.streamChat({
          modelId: "qwen4:32b",
          prompt,
          signal: new AbortController().signal,
          onDelta: () => {},
        }),
      /Confirmation required/i,
    );
    assert.equal(seenRequests.length, 0, "no fetch may run before host confirmation");

    // 2. Confirm host -> fetchModels and streamChat work, other host still blocked
    backend.trustHost("ollama.example.com");
    await assert.rejects(
      () => backend.fetchModels("https://other.example.com/v1"),
      /Confirmation required/i,
    );
    assert.equal(seenRequests.length, 0);

    await backend.loadModel("qwen4:32b", () => {});
    const modelsRes = await backend.fetchModels();
    assert.deepEqual(modelsRes.models, ["plain-model", "qwen4:32b"]);
    assert.equal(backend.activeContextWindow("qwen4:32b"), 16384);
    assert.equal(backend.activeContextWindow("plain-model"), 4096);

    const chunks = [];
    const reply = await backend.streamChat({
      modelId: "qwen4:32b",
      prompt,
      signal: new AbortController().signal,
      onDelta: (c) => chunks.push(c),
    });
    assert.equal(reply, "Use floats: `rect(10.0, 20.0, 30.0, 40.0)`.");
    assert.equal(chunks.length, 2);

    // Check thinking hints and history in POST body
    const chatBody = JSON.parse(String(seenRequests[1].init?.body ?? "{}"));
    assert.equal(chatBody.model, "qwen4:32b");
    assert.equal(chatBody.options?.num_ctx, 16384);
    assert.equal(chatBody.chat_template_kwargs?.enable_thinking, false);
    assert.equal(chatBody.reasoning_effort, "none");
    assert.ok(chatBody.messages.some((m) => m.role === "assistant" && m.content === "First answer."));

    // WebLLM must NEVER have been loaded
    assert.equal(webLlmImportCalls, 0);
    assert.equal(isWebLlmRuntimeLoaded(), false);
  } finally {
    resetWebLlmRuntimeStateForTest();
  }
});

test("web Cloudflare Access headers are host-scoped, absent when empty, never leaked, and errors map cleanly", async () => {
  // Pure header builder checks
  assert.deepEqual(
    buildCfAccessHeadersForHost(
      { hostKey: "ai.example.com", clientId: "id-abc", clientSecret: "sec-xyz" },
      "ai.example.com",
    ),
    {
      "CF-Access-Client-Id": "id-abc",
      "CF-Access-Client-Secret": "sec-xyz",
    },
  );
  assert.deepEqual(
    buildCfAccessHeadersForHost(
      { hostKey: "ai.example.com", clientId: "id-abc", clientSecret: "sec-xyz" },
      "other.example.com",
    ),
    {},
  );
  assert.deepEqual(
    buildCfAccessHeadersForHost(
      { hostKey: "ai.example.com", clientId: "", clientSecret: "" },
      "ai.example.com",
    ),
    {},
  );
  assert.deepEqual(buildCfAccessHeadersForHost(null, "ai.example.com"), {});

  const captured = [];
  const fakeFetch = async (input, init) => {
    captured.push({ url: String(input), init });
    if (String(input).includes("blocked.example.com")) {
      return new Response("Forbidden", { status: 403 });
    }
    if (String(input).includes("corsfail.example.com")) {
      throw new TypeError("Failed to fetch");
    }
    return new Response(JSON.stringify({ data: [{ id: "qwen4:32b" }] }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  };

  const trusted = new Set([
    "ai.example.com",
    "other.example.com",
    "blocked.example.com",
    "corsfail.example.com",
  ]);
  const backend = new RemoteCoachBackend({
    endpoint: "https://ai.example.com/v1",
    trustedHosts: trusted,
    cfAccess: {
      hostKey: "ai.example.com",
      clientId: "cf-id-secret-val",
      clientSecret: "cf-secret-token-val",
    },
    pageLocation: { protocol: "https:", hostname: "timrodenbroeker.github.io" },
    fetchFn: fakeFetch,
  });

  // 1. Matching host -> headers attached and redirect set to manual
  await backend.fetchModels("https://ai.example.com/v1");
  const h0 = captured[0].init?.headers;
  assert.equal(h0["CF-Access-Client-Id"], "cf-id-secret-val");
  assert.equal(h0["CF-Access-Client-Secret"], "cf-secret-token-val");
  assert.equal(captured[0].init?.redirect, "manual");

  // 2. Different host -> headers MUST NOT be sent
  await backend.fetchModels("https://other.example.com/v1");
  const h1 = captured[1].init?.headers;
  assert.equal(h1["CF-Access-Client-Id"], undefined);
  assert.equal(h1["CF-Access-Client-Secret"], undefined);

  // 3. 403 maps to Cloudflare Access message (IP allowlist or service token) and never leaks secret
  await assert.rejects(
    async () => {
      try {
        await backend.fetchModels("https://blocked.example.com/v1");
      } catch (err) {
        const display = formatCoachError(err);
        assert.match(display.summary, /Cloudflare Access/i);
        assert.match(display.summary, /allow your IP or add a service token/i);
        assert.ok(!display.details.includes("cf-secret-token-val"));
        throw err;
      }
    },
    /HTTP 403/,
  );

  // 4. Network / CORS failure on remote server maps to CORS / OLLAMA_ORIGINS message
  await assert.rejects(
    async () => {
      try {
        await backend.fetchModels("https://corsfail.example.com/v1");
      } catch (err) {
        const display = formatCoachError(err);
        assert.match(display.summary, /CORS/i);
        assert.match(display.summary, /OLLAMA_ORIGINS/);
        throw err;
      }
    },
    /Remote server request failed/,
  );
});

test("Coach opt-in intro copy follows selected engine and HTML uses compact mode legend", () => {
  assert.equal(COACH_MODES_LEGEND, "HINT nudges · EXPLAIN explains · CODE fixes");
  assert.equal(
    coachIntroCopy("webllm", "https://ollama.example.com/v1"),
    "Runs on this device. Your code stays here.",
  );
  assert.equal(
    coachIntroCopy("remote", "http://localhost:11434/v1"),
    "Runs on this device. Your code stays here.",
  );
  assert.equal(
    coachIntroCopy("remote", "http://127.0.0.1:11434/v1"),
    "Runs on this device. Your code stays here.",
  );
  assert.equal(
    coachIntroCopy("remote", "http://[::1]:11434/v1"),
    "Runs on this device. Your code stays here.",
  );
  assert.equal(
    coachIntroCopy("remote", "https://ollama.example.com/v1"),
    "Uses ollama.example.com. Your code is sent there.",
  );
  assert.equal(
    coachIntroCopy("remote", "http://192.168.1.50:11434/v1"),
    "Uses 192.168.1.50:11434. Your code is sent there.",
  );
  assert.equal(
    coachIntroCopy("remote", ""),
    "Uses your server. Your code is sent there.",
  );

  const html = fs.readFileSync(
    path.join(path.dirname(fileURLToPath(import.meta.url)), "index.html"),
    "utf8",
  );
  assert.ok(html.includes('id="coach-optin-intro"'));
  assert.ok(html.includes("Runs on this device. Your code stays here."));
  assert.ok(html.includes("HINT nudges · EXPLAIN explains · CODE fixes"));
  assert.ok(!html.includes("never leaves this device"));
  assert.ok(!html.includes("Model weights are downloaded"));
  assert.ok(!html.includes("verified with rustc"));
  assert.ok(!html.includes("WebLLM is not loaded"));
});

test("self-hosted Gemma 4 models default to Hugging Face, hide when base URL is unset, and respect localhost-only overrides", () => {
  assert.equal(SELF_HOSTED_WEBLLM_BASE_URL, "https://huggingface.co/FelixMartinez");

  // Default hosted state: Gemma 4 E4B is default, E2B is right after it, and prebuilt models follow.
  const defaultAvailable = getAvailableCoachModels();
  assert.deepEqual(
    defaultAvailable.map((m) => m.id),
    [
      "gemma-4-E4B-it-q4f16_1-MLC",
      "gemma-4-E2B-it-q4f16_1-8k-MLC",
      "Qwen3.5-4B-q4f16_1-MLC",
      "Qwen3-4B-q4f16_1-MLC",
      "Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC",
    ],
  );
  assert.equal(defaultCoachModel().id, "gemma-4-E4B-it-q4f16_1-MLC");
  assert.equal(resolveInitialCoachModel(null, false).id, "gemma-4-E4B-it-q4f16_1-MLC");
  assert.equal(
    resolveInitialCoachModel("Qwen3.5-4B-q4f16_1-MLC", true).id,
    "Qwen3.5-4B-q4f16_1-MLC",
    "existing user model choice is preserved when hosted Gemma 4 is default",
  );
  const defaultRecords = buildCustomWebLlmModelRecords();
  assert.equal(defaultRecords.length, 2);
  assert.equal(
    defaultRecords[0]?.model,
    "https://huggingface.co/FelixMartinez/gemma-4-E4B-it-q4f16_1-MLC",
  );
  assert.equal(
    defaultRecords[0]?.model_lib,
    "https://huggingface.co/FelixMartinez/gemma-4-E4B-it-q4f16_1-MLC/resolve/main/gemma-4-E4B-it-q4f16_1_cs512-webgpu.wasm",
  );
  assert.equal(
    defaultRecords[1]?.model,
    "https://huggingface.co/FelixMartinez/gemma-4-E2B-it-q4f16_1-8k-MLC",
  );
  assert.equal(
    defaultRecords[1]?.model_lib,
    "https://huggingface.co/FelixMartinez/gemma-4-E2B-it-q4f16_1-8k-MLC/resolve/main/gemma-4-E2B-it-q4f16_1_cs512-webgpu.wasm",
  );

  // Explicit unset URL fallback: Gemma 4 entries hidden, Qwen3.5 4B stays default.
  const hiddenList = getAvailableCoachModels("");
  assert.ok(!hiddenList.some((m) => m.id === "gemma-4-E4B-it-q4f16_1-MLC"));
  assert.ok(!hiddenList.some((m) => m.id === "gemma-4-E2B-it-q4f16_1-8k-MLC"));
  assert.equal(defaultCoachModel("").id, "Qwen3.5-4B-q4f16_1-MLC");
  assert.equal(
    findCoachModel("gemma-4-E4B-it-q4f16_1-MLC", "").id,
    "Qwen3.5-4B-q4f16_1-MLC",
    "unset self-hosted model falls back to active default",
  );
  assert.equal(resolveInitialCoachModel(null, false, "").id, "Qwen3.5-4B-q4f16_1-MLC");
  assert.equal(
    resolveInitialCoachModel("Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC", true, "").id,
    "Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC",
    "saved user model choice is kept while hosting URL is unset",
  );
  assert.equal(buildCustomWebLlmModelRecords("").length, 0);
  assert.equal(buildWebLlmAppConfig({ model_list: [] }, ""), undefined);

  // Localhost detection and dev-only override gating.
  assert.equal(isLocalhostHostname("localhost"), true);
  assert.equal(isLocalhostHostname("127.0.0.1"), true);
  assert.equal(isLocalhostHostname("[::1]"), true);
  assert.equal(isLocalhostHostname("timrodenbroeker.github.io"), false);
  assert.equal(isLocalhostHostname("localhost.evil.example"), false);

  // Non-localhost must ALWAYS ignore query param and saved localStorage overrides.
  assert.equal(
    resolveSelfHostedWebLlmBaseUrl({
      hostname: "timrodenbroeker.github.io",
      search: "?coach_models_url=http://127.0.0.1:4199",
      savedOverride: "http://127.0.0.1:4199",
      defaultBaseUrl: "",
    }),
    "",
  );
  assert.equal(
    resolveSelfHostedWebLlmBaseUrl({
      hostname: "timrodenbroeker.github.io",
      search: "?coach_models_url=http://127.0.0.1:4199",
      savedOverride: "http://127.0.0.1:4199",
      defaultBaseUrl: "https://models.example.org/webllm/",
    }),
    "https://models.example.org/webllm",
  );

  // Localhost honours query param > savedOverride > defaultBaseUrl, and rejects unsafe schemes.
  assert.equal(
    resolveSelfHostedWebLlmBaseUrl({
      hostname: "127.0.0.1",
      search: "?coach_models_url=http://127.0.0.1:4199/",
      savedOverride: "http://127.0.0.1:4188",
      defaultBaseUrl: "",
    }),
    "http://127.0.0.1:4199",
  );
  assert.equal(
    resolveSelfHostedWebLlmBaseUrl({
      hostname: "localhost",
      search: "",
      savedOverride: "http://localhost:4199/",
      defaultBaseUrl: "",
    }),
    "http://localhost:4199",
  );
  assert.equal(
    resolveSelfHostedWebLlmBaseUrl({
      hostname: "localhost",
      search: "?coach_models_url=off",
      savedOverride: "http://localhost:4199/",
      defaultBaseUrl: "https://models.example.org/webllm",
    }),
    "",
  );
  assert.equal(
    resolveSelfHostedWebLlmBaseUrl({
      hostname: "localhost",
      search: "?coach_models_url=javascript:alert(1)",
      savedOverride: "file:///etc/passwd",
      defaultBaseUrl: "",
    }),
    "",
  );
});

test("WebLlmCoachBackend registers self-hosted Gemma 4 models via appConfig, sets E4B default when hosted, and preserves user choice & cache/remove", async () => {
  const baseUrl = "http://127.0.0.1:4199";
  const available = getAvailableCoachModels(baseUrl);
  const e4b = available.find((m) => m.id === "gemma-4-E4B-it-q4f16_1-MLC");
  const e2b = available.find((m) => m.id === "gemma-4-E2B-it-q4f16_1-8k-MLC");
  assert.ok(e4b && e4b.contextWindow === 8192 && e4b.license === "Apache-2.0");
  assert.ok(e2b && e2b.contextWindow === 8192 && e2b.license === "Apache-2.0");

  // State 2 (URL set): Gemma 4 E4B is default (index 0), E2B right after it (index 1).
  assert.equal(available[0]?.id, e4b.id, "Gemma 4 E4B is listed first when hosted");
  assert.equal(available[1]?.id, e2b.id, "Gemma 4 E2B is listed right after E4B when hosted");
  assert.equal(defaultCoachModel(baseUrl).id, e4b.id, "Gemma 4 E4B becomes default once hosting URL is set");
  assert.equal(resolveInitialCoachModel(null, false, baseUrl).id, e4b.id);

  // Users who already picked a model keep their choice when Gemma 4 hosting is enabled.
  assert.equal(
    resolveInitialCoachModel("Qwen3.5-4B-q4f16_1-MLC", true, baseUrl).id,
    "Qwen3.5-4B-q4f16_1-MLC",
    "existing Qwen3.5 4B choice is preserved",
  );
  assert.equal(
    resolveInitialCoachModel("Qwen2.5-Coder-1.5B-Instruct-q4f16_1-MLC", true, baseUrl).id,
    "Qwen2.5-Coder-1.5B-Instruct-q4f16_1-MLC",
    "existing opted-in retired model choice is preserved",
  );

  const prebuiltStub = {
    cacheBackend: "cache",
    model_list: [
      {
        model: "https://huggingface.co/mlc-ai/Qwen3.5-4B-q4f16_1-MLC",
        model_id: "Qwen3.5-4B-q4f16_1-MLC",
        model_lib: "https://example.com/qwen35.wasm",
      },
      {
        model: "https://huggingface.co/old/gemma-4-E4B-it-q4f16_1-MLC",
        model_id: "gemma-4-E4B-it-q4f16_1-MLC",
        model_lib: "https://example.com/old.wasm",
      },
    ],
  };

  const merged = buildWebLlmAppConfig(prebuiltStub, baseUrl);
  assert.ok(merged);
  assert.equal(merged.cacheBackend, "cache");
  assert.equal(
    merged.model_list.filter((r) => r.model_id === "gemma-4-E4B-it-q4f16_1-MLC").length,
    1,
    "custom record overrides duplicate prebuilt id",
  );
  const e4bRec = merged.model_list.find((r) => r.model_id === "gemma-4-E4B-it-q4f16_1-MLC");
  assert.equal(e4bRec?.model, "http://127.0.0.1:4199/gemma-4-E4B-it-q4f16_1-MLC");
  assert.equal(
    e4bRec?.model_lib,
    "http://127.0.0.1:4199/gemma-4-E4B-it-q4f16_1-MLC/resolve/main/gemma-4-E4B-it-q4f16_1_cs512-webgpu.wasm",
  );
  assert.equal(e4bRec?.model_manifest, "mlc-model-manifest.json");
  assert.deepEqual(e4bRec?.required_features, ["shader-f16"]);
  assert.equal(e4bRec?.overrides?.context_window_size, 8192);

  resetWebLlmRuntimeStateForTest();
  let capturedInitOpts = null;
  let capturedChatOpts = null;
  let capturedReq = null;
  let cachedCheckAppConfig = null;
  let deletedAppConfig = null;

    let gemma4StreamMode = "hint";
    let gemma4CodeChunksYielded = 0;

    setWebLlmImporterForTest(async () => ({
      prebuiltAppConfig: prebuiltStub,
      async CreateMLCEngine(_modelId, opts, chatOpts) {
        capturedInitOpts = opts;
        capturedChatOpts = chatOpts;
        opts?.initProgressCallback?.({ progress: 1, text: "ready" });
        return {
          chat: {
            completions: {
              async create(req) {
                capturedReq = req;
                if (gemma4StreamMode === "code") {
                  const chunks = [
                    "Changed `40` to `40.0`.\n```rust\n",
                    "circle(64.0, 64.0, 40.0);\n```\n",
                    "Trailing chatter after closing fence\n",
                  ];
                  return (async function* () {
                    for (const content of chunks) {
                      gemma4CodeChunksYielded += 1;
                      yield { choices: [{ delta: { content } }] };
                    }
                  })();
                }
                return (async function* () {
                  yield { choices: [{ delta: { content: "Use f32 literals." } }] };
                })();
              },
            },
          },
          interruptGenerate() {},
          async unload() {},
        };
      },
      async hasModelInCache(_modelId, appConfig) {
        cachedCheckAppConfig = appConfig;
        return true;
      },
      async deleteModelAllInfoInCache(_modelId, appConfig) {
        deletedAppConfig = appConfig;
      },
    }));

    try {
      const backend = new WebLlmCoachBackend({ selfHostedBaseUrl: baseUrl });
      assert.equal(await backend.hasModelCached(e4b.id), false, "no lazy load before opt-in");
      assert.equal(isWebLlmRuntimeLoaded(), false);

      await backend.loadModel(e4b.id, () => {});
      assert.equal(capturedChatOpts?.context_window_size, 8192);
      assert.ok(
        capturedInitOpts?.appConfig?.model_list.some((r) => r.model_id === e4b.id),
        "appConfig includes custom Gemma 4 E4B record",
      );

      assert.equal(await backend.hasModelCached(e4b.id), true);
      assert.ok(cachedCheckAppConfig?.model_list.some((r) => r.model_id === e4b.id));

      const prompt = assembleCoachPrompt({
        mode: "hint",
        question: "",
        sketchSource: "fn draw() { circle(64, 64, 40); }",
        diagnostics: [],
        focusedDiagnostic: null,
        contextWindow: 8192,
      });
      const reply = await backend.streamChat({
        modelId: e4b.id,
        prompt,
        signal: new AbortController().signal,
        onDelta: () => {},
      });
      assert.equal(reply, "Use f32 literals.");
      assert.equal(
        capturedReq?.extra_body,
        undefined,
        "Gemma 4 uses non-thinking gemma4_instruction without Qwen <think> prefix",
      );
      assert.equal(
        capturedReq?.frequency_penalty,
        COACH_FREQUENCY_PENALTY,
        "custom Gemma 4 WebLLM entry sends frequency_penalty",
      );

      gemma4StreamMode = "code";
      const codePrompt = assembleCoachPrompt({
        mode: "code",
        question: "",
        sketchSource: "fn draw() { circle(64.0, 64.0, 40); }",
        diagnostics: [
          {
            severity: "error",
            code: "E0308",
            message: "mismatched types",
            rendered: "error[E0308]",
            line: 1,
            col: 28,
            colEnd: 30,
          },
        ],
        focusedDiagnostic: null,
        contextWindow: 8192,
      });
      const codeReply = await backend.streamChat({
        modelId: e4b.id,
        prompt: codePrompt,
        signal: new AbortController().signal,
        onDelta: () => {},
      });
      assert.equal(
        codeReply.trimEnd(),
        "Changed `40` to `40.0`.\n```rust\ncircle(64.0, 64.0, 40.0);\n```",
        "custom Gemma 4 WebLLM entry stops after first closed CODE fence",
      );
      assert.equal(gemma4CodeChunksYielded, 2);

      await backend.removeModel(e4b.id);
      assert.ok(deletedAppConfig?.model_list.some((r) => r.model_id === e4b.id));
      assert.equal(isWebLlmRuntimeLoaded(), false);
    } finally {
      resetWebLlmRuntimeStateForTest();
    }
});

test("prompt variants isolate no-error rules, format multi-line errors, and drop examples before sketch on tight budgets", () => {
  assert.ok(COACH_SHARED_INTRO.includes("complete beginner"));
  assert.ok(!COACH_SHARED_INTRO.toLowerCase().includes("nothing needs fixing"));
  assert.ok(!COACH_SHARED_INTRO.toLowerCase().includes("do not invent"));

  const cleanSketch = [
    "use hipparchia::prelude::*;",
    "fn draw() {",
    "    background(20);",
    "    circle(64.0, 64.0, 30.0);",
    "}",
    "sketch!(fn draw);",
  ].join("\n");

  const codeClean = assembleCoachPrompt({
    mode: "code",
    question: "",
    sketchSource: cleanSketch,
    diagnostics: [],
    focusedDiagnostic: null,
  });
  assert.equal(codeClean.mode, "code");
  assert.ok(codeClean.systemPrompt.includes("Nothing to fix - the sketch compiles and runs."));
  assert.ok(codeClean.userPrompt.includes("The sketch compiles and runs with no errors."));
  assert.equal(codeClean.exampleIncluded, true);
  assert.ok(codeClean.systemPrompt.includes(modeExampleReply("code", false, false)));

  const hintClean = assembleCoachPrompt({
    mode: "hint",
    question: "",
    sketchSource: cleanSketch,
    diagnostics: [],
    focusedDiagnostic: null,
  });
  assert.ok(hintClean.systemPrompt.includes("an experiment, not a fix"));
  assert.equal(hintClean.exampleIncluded, true);

  const hintCleanQuestion = assembleCoachPrompt({
    mode: "hint",
    question: "How do I change the circle color?",
    sketchSource: cleanSketch,
    diagnostics: [],
    focusedDiagnostic: null,
  });
  assert.ok(hintCleanQuestion.systemPrompt.includes("Give one short hint (1-3 sentences) answering their question"));
  assert.ok(hintCleanQuestion.userPrompt.includes("Question: How do I change the circle color?"));

  // Multi-line diagnostics list all error line numbers in the task line
  const d1 = {
    severity: "error",
    code: "E0308",
    message: "mismatched types",
    rendered: "error[E0308]: expected f32",
    line: 4,
    col: 12,
    colEnd: 14,
  };
  const d2 = {
    severity: "error",
    code: "E0308",
    message: "mismatched types",
    rendered: "error[E0308]: expected f32",
    line: 5,
    col: 12,
    colEnd: 14,
  };
  const multiErr = assembleCoachPrompt({
    mode: "code",
    question: "",
    sketchSource: cleanSketch,
    diagnostics: [d1, d2],
    focusedDiagnostic: d1,
  });
  assert.ok(multiErr.userPrompt.includes("There are errors on lines 4, 5."));
  assert.ok(!multiErr.systemPrompt.includes("Nothing to fix"));

  // Tight 4K context budget drops the example BEFORE trimming the sketch
  const largeSketch = [
    "use hipparchia::prelude::*;",
    "fn draw() {",
    ...Array.from({ length: 112 }, (_, i) => `    circle(${i}.0, 64.0, 12.0); // marker_${i}`),
    "}",
    "sketch!(fn draw);",
  ].join("\n");
  const fullPrompt = assembleCoachPrompt({
    mode: "explain",
    question: "",
    sketchSource: largeSketch,
    diagnostics: [],
    focusedDiagnostic: null,
    contextWindow: 8192,
  });
  assert.equal(fullPrompt.exampleIncluded, true);
  assert.equal(fullPrompt.sketchTrimmed, false);

  const tightPrompt = assembleCoachPrompt({
    mode: "explain",
    question: "",
    sketchSource: largeSketch,
    diagnostics: [],
    focusedDiagnostic: null,
    contextWindow: 4096,
  });
  assert.equal(tightPrompt.exampleIncluded, false, "example should be dropped first when 4K budget is tight");
  assert.equal(tightPrompt.sketchTrimmed, false, "sketch should remain intact once example is dropped");
  assert.ok(tightPrompt.userPrompt.includes("marker_0"));
  assert.ok(tightPrompt.userPrompt.includes("marker_111"));
});

test("enhanced buildCodeFixCandidates handles sketch! append, single-line signatures, multi-line replacements, and numbered lines", () => {
  const missingMacro = [
    "use hipparchia::prelude::*;",
    "",
    "fn draw() {",
    "    circle(64.0, 64.0, 30.0);",
    "}",
  ].join("\n");
  const macroReply = "Added sketch! so Hipparchia runs draw().\n```rust\nsketch!(fn draw);\n```";
  const macroCands = buildCodeFixCandidates(macroReply, {
    originalSource: missingMacro,
    errorLine: 1,
  });
  assert.ok(
    macroCands.some((c) => c.includes("fn draw() {") && c.trimEnd().endsWith("sketch!(fn draw);")),
    "sketch!(...) snippet should append to the end of the sketch",
  );

  const mutSigSketch = [
    "use hipparchia::prelude::*;",
    "struct Ball { x: f32 }",
    "impl Ball {",
    "    fn draw(&self) {",
    "        self.x += 1.0;",
    "    }",
    "}",
    "sketch!(Ball);",
  ].join("\n");
  const sigReply = "Changed &self to &mut self.\n```rust\nfn draw(&mut self) {\n```";
  const sigCands = buildCodeFixCandidates(sigReply, {
    originalSource: mutSigSketch,
    errorLine: 5,
  });
  assert.ok(
    sigCands.some((c) => c.includes("    fn draw(&mut self) {\n        self.x += 1.0;")),
    "single-line signature snippet should replace matching fn signature line",
  );

  const loopSketch = [
    "use hipparchia::prelude::*;",
    "struct Model { balls: Vec<f32> }",
    "impl Model {",
    "    fn draw(&mut self) {",
    "        for b in self.balls {",
    "            circle(b, 64.0, 10.0);",
    "        }",
    "    }",
    "}",
    "sketch!(Model);",
  ].join("\n");
  const numberedReply = "Borrow self.balls instead of moving it.\n```rust\n5 | for b in &self.balls {\n6 |     circle(*b, 64.0, 10.0);\n```";
  const numberedCands = buildCodeFixCandidates(numberedReply, {
    originalSource: loopSketch,
    errorLine: 5,
  });
  assert.ok(
    numberedCands.some(
      (c) => c.includes("        for b in &self.balls {") && c.includes("circle(*b, 64.0, 10.0);"),
    ),
    "numbered multi-line snippet should splice over the error line range",
  );
});

test("detectStreamingRepeat and findFirstClosedCodeBlockEnd catch paragraph loops, code block loops, and intra-paragraph sentence loops", () => {
  // 1. Numbered-list + code-block loop (matches user-report-code-loop.png)
  const numberedLoop = [
    "6. In `setup`, replace `drops.push(Drop::new(x, y, speed));` with:",
    "```rust",
    "drops.push(Drop::new(x, y, speed));",
    "```",
    "",
    "7. In `setup`, replace `drops.push(Drop::new(x, y, speed));` with:",
    "```rust",
    "drops.push(Drop::new(x, y, speed));",
    "```",
  ].join("\n");
  const loopCut = detectStreamingRepeat(numberedLoop);
  assert.ok(loopCut !== null);
  const kept = numberedLoop.slice(0, loopCut).trimEnd();
  assert.ok(kept.includes("6. In `setup`"));
  assert.ok(!kept.includes("7. In `setup`"));

  // 2. Repeated fenced code block
  const repeatedBlock = [
    "Changed `40` to `40.0`.",
    "```rust",
    "circle(64.0, 64.0, 40.0);",
    "```",
    "",
    "Here it is again:",
    "```rust",
    "circle(64.0, 64.0, 40.0);",
    "```",
  ].join("\n");
  const blockCut = detectStreamingRepeat(repeatedBlock);
  assert.ok(blockCut !== null);
  assert.ok(repeatedBlock.slice(0, blockCut).includes("Changed `40` to `40.0`."));

  // 3. Intra-paragraph repeated sentences (>= 40 chars)
  const sentenceLoop =
    "Check line 5 where `circle()` is called. " +
    "The first argument needs to be a decimal number (`f32`) rather than a whole number. " +
    "The first argument needs to be a decimal number (`f32`) rather than a whole number.";
  const sentCut = detectStreamingRepeat(sentenceLoop);
  assert.ok(sentCut !== null);
  const sentKept = sentenceLoop.slice(0, sentCut);
  assert.equal(
    sentKept.split("The first argument needs to be a decimal number").length - 1,
    1,
  );

  // 4. Normal reply is untouched
  const normal = "Changed `40` to `40.0`, because `circle()` takes decimal numbers.\n```rust\ncircle(64.0, 64.0, 40.0);\n```";
  assert.equal(detectStreamingRepeat(normal), null);

  // 5. findFirstClosedCodeBlockEnd detects closed fence cleanly
  const openOnly = "Fix:\n```rust\ncircle(64.0, 64.0, 40.0);\n";
  assert.equal(findFirstClosedCodeBlockEnd(openOnly, false), null);
  const closedWithTrailing = "Fix:\n```rust\ncircle(64.0, 64.0, 40.0);\n```\nExtra chatter";
  const endIdx = findFirstClosedCodeBlockEnd(closedWithTrailing, false);
  assert.ok(endIdx !== null);
  assert.equal(
    closedWithTrailing.slice(0, endIdx).trimEnd(),
    "Fix:\n```rust\ncircle(64.0, 64.0, 40.0);\n```",
  );
  // EOF fence without trailing newline is detected only when atEof=true
  const closedEof = "Fix:\n```rust\ncircle(64.0, 64.0, 40.0);\n```";
  assert.equal(findFirstClosedCodeBlockEnd(closedEof, false), null);
  assert.equal(findFirstClosedCodeBlockEnd(closedEof, true), closedEof.length);
});

test("WebLlmCoachBackend and RemoteCoachBackend send frequency_penalty and stop early on CODE closed fence or repeat loop", async () => {
  // 1. WebLlmCoachBackend: frequency_penalty + CODE first-closed-fence stop
  let capturedWebLlmReq = null;
  let webLlmChunksYielded = 0;
  resetWebLlmRuntimeStateForTest();
  setCoachWorkerFactoryForTest(null);
  setWebLlmImporterForTest(async () => ({
    CreateMLCEngine: async () => ({
      chat: {
        completions: {
          create: async (req) => {
            capturedWebLlmReq = req;
            const chunks = [
              "Changed `40` to `40.0`.\n```rust\n",
              "circle(64.0, 64.0, 40.0);\n```\n",
              "Trailing loop line 1\n",
              "Trailing loop line 2\n",
            ];
            return {
              async *[Symbol.asyncIterator]() {
                for (const content of chunks) {
                  webLlmChunksYielded += 1;
                  yield { choices: [{ delta: { content } }] };
                }
              },
            };
          },
        },
      },
      interruptGenerate: () => {},
      unload: async () => {},
    }),
  }));

  try {
    const webBackend = new WebLlmCoachBackend();
    const modelId = defaultCoachModel().id;
    await webBackend.loadModel(modelId, () => {});
    const codePrompt = assembleCoachPrompt({
      mode: "code",
      question: "",
      sketchSource: "fn draw() { circle(64.0, 64.0, 40); }",
      diagnostics: [
        {
          severity: "error",
          code: "E0308",
          message: "mismatched types",
          rendered: "error[E0308]",
          line: 1,
          col: 28,
          colEnd: 30,
        },
      ],
      focusedDiagnostic: null,
    });
    const out = await webBackend.streamChat({
      modelId,
      prompt: codePrompt,
      signal: new AbortController().signal,
      onDelta: () => {},
    });
    assert.equal(capturedWebLlmReq?.frequency_penalty, COACH_FREQUENCY_PENALTY);
    assert.equal(out.trimEnd(), "Changed `40` to `40.0`.\n```rust\ncircle(64.0, 64.0, 40.0);\n```");
    assert.equal(webLlmChunksYielded, 2, "WebLLM should stop iterating immediately after closing fence");
  } finally {
    setWebLlmImporterForTest(null);
    resetWebLlmRuntimeStateForTest();
  }

  // 2. RemoteCoachBackend: frequency_penalty + repeat-loop early abort
  let capturedRemoteBody = null;
  let remoteAborted = false;
  const fakeFetch = async (url, init) => {
    if (String(url).endsWith("/models")) {
      return new Response(JSON.stringify({ data: [{ id: "qwen3.5:4b" }] }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }
    capturedRemoteBody = JSON.parse(String(init.body));
    const signal = init.signal;
    const sseChunks = [
      'data: {"choices":[{"delta":{"content":"6. In `setup`, replace `drops.push(Drop::new(x, y, speed));` with:\\n```rust\\ndrops.push(Drop::new(x, y, speed));\\n```\\n\\n"}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"7. In `setup`, replace `drops.push(Drop::new(x, y, speed));` with:\\n```rust\\ndrops.push(Drop::new(x, y, speed));\\n```\\n\\n"}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"8. Should never be read"}}]}\n\n',
      "data: [DONE]\n\n",
    ];
    let idx = 0;
    const enc = new TextEncoder();
    const body = new ReadableStream({
      pull(controller) {
        if (signal?.aborted) {
          remoteAborted = true;
          controller.close();
          return;
        }
        if (idx >= sseChunks.length) {
          controller.close();
          return;
        }
        controller.enqueue(enc.encode(sseChunks[idx++]));
      },
      cancel() {
        remoteAborted = true;
      },
    });
    return new Response(body, {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    });
  };

  const remote = new RemoteCoachBackend({
    endpoint: "http://127.0.0.1:11434/v1",
    trustedHosts: new Set(["127.0.0.1:11434"]),
    fetchFn: fakeFetch,
    pageLocation: { protocol: "http:", hostname: "localhost" },
  });
  await remote.loadModel("qwen3.5:4b", () => {});
  const explainPrompt = assembleCoachPrompt({
    mode: "explain",
    question: "",
    sketchSource: "fn draw() {}",
    diagnostics: [],
    focusedDiagnostic: null,
  });
  const remoteOut = await remote.streamChat({
    modelId: "qwen3.5:4b",
    prompt: explainPrompt,
    signal: new AbortController().signal,
    onDelta: () => {},
  });
  assert.equal(capturedRemoteBody?.frequency_penalty, COACH_FREQUENCY_PENALTY);
  assert.ok(remoteAborted, "RemoteCoachBackend should abort/cancel stream when repeat loop triggers");
  assert.ok(remoteOut.includes("6. In `setup`, replace"));
  assert.ok(!remoteOut.includes("7. In `setup`, replace"));
});

test("web canvas and GIF preview CSS prioritize pixelated nearest rendering and disable 2D smoothing", () => {
  function extractRuleBlock(css, selector) {
    const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const match = css.match(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`));
    assert.ok(match, `expected CSS rule for ${selector}`);
    return match[1];
  }

  function assertPixelatedWins(css, selector, fileLabel) {
    const block = extractRuleBlock(css, selector);
    const declarations = [...block.matchAll(/image-rendering\s*:\s*([^;]+);/g)].map((m) =>
      m[1].trim(),
    );
    assert.ok(
      declarations.length > 0,
      `${fileLabel} (${selector}) must declare image-rendering`,
    );
    assert.equal(
      declarations[declarations.length - 1],
      "pixelated",
      `${fileLabel} (${selector}) must end with image-rendering: pixelated so pixelated wins over crisp-edges; got ${JSON.stringify(declarations)}`,
    );
  }

  const editorCss = fs.readFileSync(path.join(__dirname, "style.css"), "utf8");
  assertPixelatedWins(editorCss, "#hipparchia-canvas", "web/editor/style.css");
  assertPixelatedWins(editorCss, "#gif-preview-img", "web/editor/style.css");

  const demoCss = fs.readFileSync(path.join(REPO_ROOT, "web", "demo", "style.css"), "utf8");
  assertPixelatedWins(demoCss, "#hipparchia-canvas", "web/demo/style.css");
  assertPixelatedWins(demoCss, ".gif-preview img", "web/demo/style.css");

  const docsCss = fs.readFileSync(path.join(REPO_ROOT, "docs", "assets", "css", "main.css"), "utf8");
  assertPixelatedWins(docsCss, ".example-card img", "docs/assets/css/main.css");
  assertPixelatedWins(docsCss, "img.example-gif", "docs/assets/css/main.css");

  const editorTs = fs.readFileSync(path.join(__dirname, "src", "editor.ts"), "utf8");
  assert.match(editorTs, /ctx2d\.imageSmoothingEnabled\s*=\s*false/);

  const demoTs = fs.readFileSync(path.join(REPO_ROOT, "web", "demo", "src", "demo.ts"), "utf8");
  assert.match(demoTs, /ctx2d\.imageSmoothingEnabled\s*=\s*false/);
});

test("coach_worker createAsyncSemaphore bounds concurrency and propagates errors", async () => {
  const sem = createAsyncSemaphore(2, 0);
  let active = 0;
  let peak = 0;
  const order = [];

  const tasks = [0, 1, 2, 3, 4].map((idx) =>
    sem.run(async () => {
      active += 1;
      peak = Math.max(peak, active);
      await new Promise((r) => setTimeout(r, 8));
      order.push(idx);
      active -= 1;
      return idx * 10;
    }),
  );

  const results = await Promise.all(tasks);
  assert.deepEqual(results, [0, 10, 20, 30, 40]);
  assert.equal(peak, 2, "semaphore must enforce max concurrency of 2");
  assert.equal(active, 0);

  await assert.rejects(
    sem.run(async () => {
      throw new Error("boom");
    }),
    /boom/,
  );
  // Slot must be released after failure.
  const afterErr = await sem.run(async () => "ok");
  assert.equal(afterErr, "ok");
});

test("patchLoadedPipelinesForResponsivePrefill caps chunks and paces prefill without touching decode", async () => {
  // 1. Standard LLM pipeline (Qwen/Ministral/SmolLM2 path)
  const stdEvents = [];
  const stdPipe = {
    prefillChunkSize: 1024,
    device: {
      async sync() {
        stdEvents.push("sync");
      },
    },
    async embedAndForward(_tokens, seqLen) {
      stdEvents.push(`embed:${seqLen}`);
      return `logits:${seqLen}`;
    },
  };

  // 2. Artifact LLM pipeline (Gemma 4 path)
  const artEvents = [];
  let scopeDepth = 0;
  const artPipe = {
    prefillChunkSize: 512,
    artifact: { generation: { inputs: "embeds" } },
    device: {
      async sync() {
        artEvents.push("sync");
      },
    },
    tvm: {
      beginScope() {
        scopeDepth += 1;
        artEvents.push(`begin:${scopeDepth}`);
      },
      endScope() {
        artEvents.push(`end:${scopeDepth}`);
        scopeDepth -= 1;
      },
    },
    async getArtifactPrefillChunks() {
      return [
        [
          { tokenIds: [1, 2], modalityIds: [0, 0] },
          { tokenIds: [3, 4], modalityIds: [0, 0] },
          { tokenIds: [5, 6], modalityIds: [0, 0] },
        ],
        6,
      ];
    },
    getArtifactTextEmbeddings(ids) {
      return { ids };
    },
    artifactPrefillAndForward(_emb, ids) {
      artEvents.push(`artPrefill:${ids.join(",")}`);
      return { ok: true };
    },
  };

  const engine = {
    loadedModelIdToPipeline: new Map([
      ["std", stdPipe],
      ["art", artPipe],
    ]),
  };

  const yields = [];
  const patched = patchLoadedPipelinesForResponsivePrefill(engine, {
    chunkCap: COACH_WORKER_PREFILL_CHUNK_CAP,
    yieldMs: 8,
    sleep: async (ms) => {
      yields.push(ms);
    },
  });
  assert.equal(patched, 2);
  assert.equal(stdPipe.prefillChunkSize, COACH_WORKER_PREFILL_CHUNK_CAP);
  assert.equal(artPipe.prefillChunkSize, COACH_WORKER_PREFILL_CHUNK_CAP);

  // Calling again is a no-op (idempotent).
  assert.equal(patchLoadedPipelinesForResponsivePrefill(engine), 0);

  // Prefill (seqLen > 1) syncs and yields; single-token decode (seqLen === 1) does NOT.
  assert.equal(await stdPipe.embedAndForward([[1, 2, 3]], 128), "logits:128");
  assert.deepEqual(stdEvents, ["embed:128", "sync"]);
  assert.deepEqual(yields, [8]);

  stdEvents.length = 0;
  yields.length = 0;
  assert.equal(await stdPipe.embedAndForward([[42]], 1), "logits:1");
  assert.deepEqual(stdEvents, ["embed:1"], "decode step must not add sync overhead");
  assert.deepEqual(yields, [], "decode step must not add yield overhead");

  // Artifact prefill pre-runs chunks 0..N-2 with balanced scopes + sync + yield and returns [lastChunk].
  const [remaining, totalLen] = await artPipe.getArtifactPrefillChunks();
  assert.equal(totalLen, 6);
  assert.equal(remaining.length, 1);
  assert.deepEqual(remaining[0].tokenIds, [5, 6]);
  assert.equal(scopeDepth, 0, "TVM scopes must stay balanced");
  assert.deepEqual(artEvents, [
    "begin:1",
    "artPrefill:1,2",
    "end:1",
    "sync",
    "begin:1",
    "artPrefill:3,4",
    "end:1",
    "sync",
  ]);
  assert.deepEqual(yields, [8, 8]);
});

test("defaultCoachModel prefers lighter model on <=8 GB RAM devices and keeps E4B on >=12 GB", () => {
  assert.equal(defaultCoachModel(undefined, 8).id, "gemma-4-E2B-it-q4f16_1-8k-MLC");
  assert.equal(defaultCoachModel(undefined, 4).id, "gemma-4-E2B-it-q4f16_1-8k-MLC");
  assert.equal(defaultCoachModel(undefined, 16).id, "gemma-4-E4B-it-q4f16_1-MLC");
  assert.equal(defaultCoachModel("", 8).id, "Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC");
  assert.equal(defaultCoachModel("", 16).id, "Qwen3.5-4B-q4f16_1-MLC");

  // Saved explicit model choice is still preserved on low-RAM devices.
  assert.equal(
    resolveInitialCoachModel("gemma-4-E4B-it-q4f16_1-MLC", true, undefined, 8).id,
    "gemma-4-E4B-it-q4f16_1-MLC",
  );
  assert.equal(
    resolveInitialCoachModel(null, false, undefined, 8).id,
    "gemma-4-E2B-it-q4f16_1-8k-MLC",
  );
});

test("assembleCoachPrompt omits unused WGSL API card sections on non-shader 8K prompts", () => {
  const rustOnly = getRustOnlyApiCard();
  assert.ok(rustOnly.includes("fn circle(x: f32, y: f32, d: f32)"));
  assert.ok(!rustOnly.includes("WGSL helpers"));
  assert.ok(!rustOnly.includes("sdf_smooth_union_exp"));
  assert.ok(
    COACH_API_CARD.length - rustOnly.length > 2500,
    "omitting WGSL sections should trim >2.5 KB from non-shader prompts",
  );

  const plainSketch =
    "use hipparchia::prelude::*;\nstruct S;\nimpl Sketch for S { fn draw(&mut self, h: &mut Context) { h.background(120); h.circle(64.0, 64.0, 20.0); } }\nsketch!(S);";
  const plain8k = assembleCoachPrompt({
    mode: "explain",
    question: "",
    sketchSource: plainSketch,
    diagnostics: [],
    focusedDiagnostic: null,
    contextWindow: 8192,
  });
  assert.equal(plain8k.apiCardTrimmed, true);
  assert.ok(plain8k.systemPrompt.includes("fn circle(x: f32, y: f32, d: f32)"));
  assert.ok(plain8k.systemPrompt.includes("fn rotate(angle: f32)"));
  assert.ok(!plain8k.systemPrompt.includes("sdf_smooth_union_exp"));

  const shader8k = assembleCoachPrompt({
    mode: "explain",
    question: "how do I write a PixelShader?",
    sketchSource: plainSketch,
    diagnostics: [],
    focusedDiagnostic: null,
    contextWindow: 8192,
  });
  assert.equal(shader8k.apiCardTrimmed, false);
  assert.ok(shader8k.systemPrompt.includes("u.resolution: vec2f"));
  assert.ok(shader8k.systemPrompt.includes("sdf_smooth_union_exp"));
});

test("WebLlmCoachBackend invokes onPrefillDone once on the first streamed chunk", async () => {
  resetWebLlmRuntimeStateForTest();
  setCoachWorkerFactoryForTest(() => ({ postMessage() {}, terminate() {} }));
  setWebLlmImporterForTest(async () => ({
    async CreateMLCEngine() {
      throw new Error("should use worker");
    },
    async CreateWebWorkerMLCEngine() {
      return {
        chat: {
          completions: {
            async create() {
              return (async function* () {
                yield { choices: [{ delta: { reasoning_content: "thinking" } }] };
                yield { choices: [{ delta: { content: "Hello " } }] };
                yield { choices: [{ delta: { content: "world" } }] };
              })();
            },
          },
        },
        interruptGenerate() {},
        async unload() {},
      };
    },
    async hasModelInCache() {
      return false;
    },
    async deleteModelAllInfoInCache() {},
  }));

  try {
    const backend = new WebLlmCoachBackend();
    const modelId = defaultCoachModel().id;
    await backend.loadModel(modelId, () => {});
    let prefillDoneCalls = 0;
    const chunks = [];
    const prompt = assembleCoachPrompt({
      mode: "ask",
      question: "hi",
      sketchSource: "fn main() {}",
      diagnostics: [],
      focusedDiagnostic: null,
    });
    const out = await backend.streamChat({
      modelId,
      prompt,
      signal: new AbortController().signal,
      onPrefillDone: () => {
        prefillDoneCalls += 1;
      },
      onDelta: (c) => chunks.push(c),
    });
    assert.equal(prefillDoneCalls, 1, "onPrefillDone must fire exactly once on first chunk");
    assert.equal(out, "Hello world");
    assert.deepEqual(chunks, ["Hello ", "world"]);
  } finally {
    resetWebLlmRuntimeStateForTest();
  }
});

test("share link encode/decode round-trips ASCII, Unicode, and CRLF in compressed (v1) and fallback (v1u) modes", async () => {
  const source = [
    "use hipparchia::prelude::*;",
    "// Unicode: café, naïve, 日本語, Ελληνικά, 🎨✨",
    "fn draw(ctx: &mut Context) {",
    "    ctx.background(0);",
    "    ctx.fill(255);",
    "    ctx.circle(64.0, 64.0, 24.0);",
    "}",
    "sketch!(fn draw);",
  ].join("\r\n");

  const compressed = await encodeSketchToken(source, { useCompression: true });
  assert.equal(compressed.ok, true);
  assert.equal(compressed.version, SHARE_FORMAT_VERSION_DEFLATE);
  assert.equal(compressed.compressed, true);
  assert.ok(compressed.token.startsWith("1."));
  assert.match(compressed.payload, /^[A-Za-z0-9_-]+$/);

  const decodedCompressed = await decodeSketchToken(compressed.token);
  assert.equal(decodedCompressed.ok, true);
  assert.equal(decodedCompressed.version, "1");
  assert.equal(decodedCompressed.source, source);

  // Uncompressed fallback when CompressionStream("deflate-raw") is unavailable
  const fallback = await encodeSketchToken(source, { useCompression: false });
  assert.equal(fallback.ok, true);
  assert.equal(fallback.version, SHARE_FORMAT_VERSION_RAW);
  assert.equal(fallback.compressed, false);
  assert.ok(fallback.token.startsWith("1u."));
  assert.match(fallback.payload, /^[A-Za-z0-9_-]+$/);

  const decodedFallback = await decodeSketchToken(fallback.token, {
    allowDecompression: false,
  });
  assert.equal(decodedFallback.ok, true);
  assert.equal(decodedFallback.version, "1u");
  assert.equal(decodedFallback.source, source);

  // Base64url round-trip over all 3 byte-length remainders (0, 1, 2)
  for (const len of [1, 2, 3, 4, 5, 17, 255]) {
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = (i * 37) & 0xff;
    const b64 = encodeBase64Url(bytes);
    assert.match(b64, /^[A-Za-z0-9_-]+$/);
    assert.deepEqual(decodeBase64Url(b64), bytes);
  }
});

test("share link checks version prefix and rejects malformed, truncated, oversized, and bomb payloads", async () => {
  const sample = "use hipparchia::prelude::*;\nfn draw(ctx: &mut Context) { ctx.background(0); }\nsketch!(fn draw);\n";
  const enc = await encodeSketchToken(sample, { useCompression: true });
  assert.equal(enc.ok, true);

  // Version prefix validation
  for (const badVersion of ["0", "2", "99", "v1", "1z"]) {
    const res = await decodeSketchToken(`${badVersion}.${enc.payload}`);
    assert.equal(res.ok, false);
    assert.equal(res.error, "unsupported_version");
    assert.match(res.message, /unsupported format version/i);
  }

  // Missing dot, empty token, empty payload, invalid base64url characters, bad length mod 4
  for (const badToken of [
    "",
    "1",
    "1.",
    ".abc",
    "1u.",
    "1.abc+def",
    "1.abc/def",
    "1.abc=",
    "1.a",
    "1.!!!",
  ]) {
    const res = await decodeSketchToken(badToken);
    assert.equal(res.ok, false);
    assert.equal(res.error, "malformed");
  }

  // Truncated compressed stream rejected cleanly
  const truncatedPayload = enc.payload.slice(0, Math.max(2, Math.floor(enc.payload.length / 2)));
  const truncRes = await decodeSketchToken(`1.${truncatedPayload}`);
  assert.equal(truncRes.ok, false);
  assert.equal(truncRes.error, "malformed");

  // Invalid UTF-8 bytes in raw v1u payload rejected cleanly
  const badUtf8Payload = encodeBase64Url(new Uint8Array([0xff, 0xfe, 0xfd]));
  const badUtf8Res = await decodeSketchToken(`1u.${badUtf8Payload}`);
  assert.equal(badUtf8Res.ok, false);
  assert.equal(badUtf8Res.error, "malformed");

  // Browser lacking DecompressionStream gets a clean error on v1 compressed tokens
  const noDecompRes = await decodeSketchToken(enc.token, { allowDecompression: false });
  assert.equal(noDecompRes.ok, false);
  assert.equal(noDecompRes.error, "unsupported_browser");

  // Oversized incoming token rejected before decoding
  const hugeToken = `1.${"A".repeat(SHARE_URL_MAX_LENGTH + 16)}`;
  const hugeRes = await decodeSketchToken(hugeToken);
  assert.equal(hugeRes.ok, false);
  assert.equal(hugeRes.error, "too_large");

  // Decompression bomb: highly repetitive 320 KB payload compresses to <1 KB
  // but must be aborted and rejected once decoded bytes exceed 256 KB.
  const bombBytes = new Uint8Array(SHARE_MAX_DECODED_BYTES + 64 * 1024);
  bombBytes.fill(0x61); // 'a'
  const cs = new CompressionStream("deflate-raw");
  const writer = cs.writable.getWriter();
  const reader = cs.readable.getReader();
  const wp = (async () => {
    await writer.write(bombBytes);
    await writer.close();
  })();
  const chunks = [];
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
  }
  await wp;
  const compressedBomb = Buffer.concat(chunks);
  assert.ok(compressedBomb.length < 2000, "test bomb should compress tightly");
  const bombToken = `1.${encodeBase64Url(new Uint8Array(compressedBomb))}`;
  const bombRes = await decodeSketchToken(bombToken);
  assert.equal(bombRes.ok, false);
  assert.equal(bombRes.error, "too_large");
  assert.match(bombRes.message, /256 KB/);
});

test("share link length-warning (~8,000 chars) and refusal (~100 KB) thresholds work as specified", async () => {
  assert.equal(classifyShareUrlLength(100), "ok");
  assert.equal(classifyShareUrlLength(SHARE_URL_WARN_LENGTH), "ok");
  assert.equal(classifyShareUrlLength(SHARE_URL_WARN_LENGTH + 1), "warn");
  assert.equal(classifyShareUrlLength(SHARE_URL_MAX_LENGTH), "warn");
  assert.equal(classifyShareUrlLength(SHARE_URL_MAX_LENGTH + 1), "too_large");

  const baseHref = "https://timrodenbroeker.github.io/hipparchia/web-editor/?example=dither&ai=off";

  // Empty sketch refused
  const emptyRes = await createShareLink(baseHref, "");
  assert.equal(emptyRes.ok, false);
  assert.equal(emptyRes.error, "empty");

  // Normal sketch: ok, no warning, strips ?example= while keeping ?ai=off
  const smallRes = await createShareLink(baseHref, "fn draw() {}\nsketch!(fn draw);\n");
  assert.equal(smallRes.ok, true);
  assert.equal(smallRes.warning, null);
  assert.equal(smallRes.length, smallRes.url.length);
  assert.ok(smallRes.url.includes("?ai=off#sketch=1."));
  assert.ok(!smallRes.url.includes("example=dither"));

  // Sketch crossing 8,000-char link threshold produces non-blocking warning
  const warnSource = "x".repeat(7_000);
  const warnRes = await createShareLink(baseHref, warnSource, { useCompression: false });
  assert.equal(warnRes.ok, true);
  assert.ok(warnRes.length > SHARE_URL_WARN_LENGTH);
  assert.ok(warnRes.warning !== null);
  assert.match(warnRes.warning, /8,000/);

  // Sketch exceeding ~100 KB of link is refused cleanly
  const tooLongSource = "x".repeat(90_000);
  const tooLongRes = await createShareLink(baseHref, tooLongSource, { useCompression: false });
  assert.equal(tooLongRes.ok, false);
  assert.equal(tooLongRes.error, "too_large");
  assert.match(tooLongRes.message, /100 KB/);

  // Sketch exceeding 256 KB raw UTF-8 is also refused even if it compresses small
  const tooLargeRawRes = await createShareLink(baseHref, "a".repeat(SHARE_MAX_DECODED_BYTES + 1));
  assert.equal(tooLargeRawRes.ok, false);
  assert.equal(tooLargeRawRes.error, "too_large");
  assert.match(tooLargeRawRes.message, /256 KB/);
});

test("parseSketchFragment, buildShareUrl, and buildExampleUrl keep ?example= links unaffected", async () => {
  assert.equal(parseSketchFragment(""), null);
  assert.equal(parseSketchFragment("#top"), null);
  assert.equal(parseSketchFragment("#mysketch=1.abc"), null);
  assert.equal(parseSketchFragment("#sketch="), "");
  assert.equal(parseSketchFragment("#sketch=1.abc_123"), "1.abc_123");
  assert.equal(parseSketchFragment("#foo=1&sketch=1.abc_123&bar=2"), "1.abc_123");

  assert.equal(
    buildShareUrl("https://example.com/web-editor/?example=dither&ai=off", "1.abc"),
    "https://example.com/web-editor/?ai=off#sketch=1.abc",
  );
  // Switching back to an example clears #sketch= while preserving unrelated hashes
  assert.equal(
    buildExampleUrl("https://example.com/web-editor/#sketch=1.abc", "dither"),
    "https://example.com/web-editor/?example=dither",
  );
  assert.equal(
    buildExampleUrl("https://example.com/web-editor/#top&sketch=1.abc", "dither"),
    "https://example.com/web-editor/?example=dither#top",
  );

  // Full URL hash decode helper
  const link = await createShareLink("https://example.com/web-editor/", "fn main() {}\n");
  assert.equal(link.ok, true);
  const parsed = new URL(link.url);
  const decoded = await decodeSharedSketchFromHash(parsed.hash);
  assert.deepEqual(decoded, { kind: "ok", source: "fn main() {}\n" });
  assert.equal(await decodeSharedSketchFromHash("#top"), null);
  const errDecoded = await decodeSharedSketchFromHash("#sketch=1.bad!!!");
  assert.equal(errDecoded?.kind, "error");
});

test("resolveInitialDocument handles #sketch= without auto-run, preserves unsaved work, and keeps ?example= auto-running", () => {
  // Valid shared sketch with unsaved edits in previous example
  const savedCodes = { rectangle: "// my unsaved rectangle edits" };
  const sharedRes = resolveInitialDocument({
    search: "",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [],
    savedActiveDoc: "example:rectangle",
    savedActiveExample: "rectangle",
    getSavedExampleCode: (id) => savedCodes[id] ?? null,
    allocateFilename: testAllocateFilename,
    sharedLink: { kind: "ok", source: "// shared sketch code" },
  });

  assert.deepEqual(sharedRes.target, {
    kind: "shared",
    filename: "shared.rs",
    source: "// shared sketch code",
  });
  assert.equal(sharedRes.autoRun, false);
  assert.equal(sharedRes.urlExampleId, undefined);
  assert.ok(sharedRes.notice?.startsWith(SHARED_SKETCH_BANNER));
  assert.deepEqual(sharedRes.sketchesToSave, [
    { filename: "rectangle.rs", source: "// my unsaved rectangle edits" },
  ]);
  assert.deepEqual(sharedRes.clearExampleCodeIds, ["rectangle"]);
  assert.deepEqual(sharedRes.recoverableSketch, {
    existingUserSketchId: null,
    filename: "rectangle.rs",
  });

  // Valid shared sketch with no unsaved work shows exact banner
  const cleanShared = resolveInitialDocument({
    search: "",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [],
    savedActiveDoc: "example:rectangle",
    savedActiveExample: "rectangle",
    getSavedExampleCode: () => null,
    allocateFilename: testAllocateFilename,
    sharedLink: { kind: "ok", source: "// clean shared" },
  });
  assert.equal(cleanShared.autoRun, false);
  assert.equal(cleanShared.notice, SHARED_SKETCH_BANNER);
  assert.deepEqual(cleanShared.sketchesToSave, []);
  assert.equal(cleanShared.recoverableSketch, null);

  // Malformed shared link preserves user's saved sketch and shows error notice
  const badShared = resolveInitialDocument({
    search: "",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [{ id: "sk_mine", filename: "my_art.rs", source: "// keep me" }],
    savedActiveDoc: "user:sk_mine",
    savedActiveExample: "rectangle",
    getSavedExampleCode: () => null,
    allocateFilename: testAllocateFilename,
    sharedLink: { kind: "error", message: "Shared link could not be opened: malformed format." },
  });
  assert.deepEqual(badShared.target, {
    kind: "user",
    sketchId: "sk_mine",
    source: "// keep me",
  });
  assert.equal(badShared.autoRun, true);
  assert.equal(badShared.notice, "Shared link could not be opened: malformed format.");

  // Existing ?example= links keep auto-running unchanged
  const exampleRes = resolveInitialDocument({
    search: "?example=dither",
    isReload: false,
    examples: SAMPLE_EXAMPLES,
    userSketches: [],
    savedActiveDoc: "example:rectangle",
    savedActiveExample: "rectangle",
    getSavedExampleCode: () => null,
    allocateFilename: testAllocateFilename,
    sharedLink: null,
  });
  assert.equal(exampleRes.target?.kind, "example");
  assert.equal(exampleRes.autoRun, true);
});

test("mapClientToCanvas maps top-left origin, pixel centers, zoom/letterbox offsets, and clamps edges", () => {
  // 64x32 canvas displayed at 4x zoom (256x128) offset inside a letterboxed pane at (120, 40)
  const rect = { left: 120, top: 40, width: 256, height: 128 };

  // Origin is top-left of the canvas
  assert.deepEqual(mapClientToCanvas(120, 40, rect, 64, 32), { x: 0, y: 0 });
  // Middle of the first pixel (0, 0) at 4x zoom is +2px from top-left -> (0.5, 0.5)
  assert.deepEqual(mapClientToCanvas(122, 42, rect, 64, 32), { x: 0.5, y: 0.5 });
  // Bottom-right corner maps to (width, height)
  assert.deepEqual(mapClientToCanvas(376, 168, rect, 64, 32), { x: 64, y: 32 });
  // Dragging outside the canvas clamps to 0..=width and 0..=height
  assert.deepEqual(mapClientToCanvas(50, 300, rect, 64, 32), { x: 0, y: 32 });
  assert.deepEqual(mapClientToCanvas(999, -10, rect, 64, 32), { x: 64, y: 0 });
  // Zero-sized rect or non-finite inputs return null
  assert.equal(mapClientToCanvas(120, 40, { left: 0, top: 0, width: 0, height: 128 }, 64, 32), null);
  assert.equal(mapClientToCanvas(Number.NaN, 40, rect, 64, 32), null);
});

test("CanvasMouseTracker preserves last position across restarts with live pressed state", () => {
  const tracker = new CanvasMouseTracker();
  const calls = [];
  const makeRunner = (width, height) => ({
    width,
    height,
    setMouse(x, y, pressed) {
      calls.push({ width, height, x, y, pressed });
    },
  });

  // Before the pointer has ever entered the canvas, applyTo is a no-op (keeps 0,0 default)
  const initialRunner = makeRunner(128, 128);
  assert.equal(tracker.lastPosition, null);
  assert.equal(tracker.applyTo(initialRunner, false), false);
  assert.equal(calls.length, 0);

  // Record a pointer move inside a 256x256 displayed canvas for a 128x128 sketch
  const rect = { left: 10, top: 20, width: 256, height: 256 };
  const recorded = tracker.recordFromClient(10 + 180, 20 + 60, rect, 128, 128);
  assert.deepEqual(recorded, { x: 90, y: 30 });

  // Restart while button is still held -> applies (90, 30, true)
  assert.equal(tracker.applyTo(initialRunner, true), true);
  // Restart after button was released -> applies (90, 30, false), never stuck pressed
  assert.equal(tracker.applyTo(initialRunner, false), true);
  // Switch to a smaller 64x64 sketch -> clamps remembered position to new bounds
  const smallerRunner = makeRunner(64, 64);
  assert.equal(tracker.applyTo(smallerRunner, false), true);

  assert.deepEqual(calls, [
    { width: 128, height: 128, x: 90, y: 30, pressed: true },
    { width: 128, height: 128, x: 90, y: 30, pressed: false },
    { width: 64, height: 64, x: 64, y: 30, pressed: false },
  ]);
  assert.deepEqual(clampToCanvas({ x: -5, y: 100 }, 64, 32), { x: 0, y: 32 });
});

test("web syntax tokenizer highlights WGSL inside RenderShader::new and ComputeShader::new", () => {
  const lines = [
    'let rs = RenderShader::new(r#"',
    "    // render comment",
    "    struct Varyings { bright: f32 }",
    "    fn vertex(index: u32, instance: u32) -> Vertex {",
    "        return Vertex(vec2f(0.0, 0.0), Varyings(1.0));",
    "    }",
    '"#);',
    'let cs = ComputeShader::new(r#"',
    "    // compute comment",
    "    fn main(id: vec3u) {",
    "        let x = hash11(f32(id.x));",
    "    }",
    '"#);',
  ];
  const st = createTokenizerState();
  const toks = lines.map((line) => tokenizeRustLine(line, st));
  assert.ok(toks[1].some((t) => t.kind === "comment" && t.text.includes("render comment")));
  assert.ok(toks[2].some((t) => t.kind === "type" && t.text === "Varyings"));
  assert.ok(toks[3].some((t) => t.kind === "type" && t.text === "Vertex"));
  assert.ok(toks[4].some((t) => t.kind === "keyword" && t.text === "return"));
  assert.ok(toks[8].some((t) => t.kind === "comment" && t.text.includes("compute comment")));
  assert.ok(toks[9].some((t) => t.kind === "type" && t.text === "vec3u"));
});

test("web autocomplete supports RenderShader, ComputeShader, Buffer, Texture, and stage snippets", () => {
  const code = [
    "use hipparchia::prelude::*;",
    "#[derive(Default)]",
    "struct StageDemo {",
    "    pts: Buffer,",
    "    trail: Texture,",
    "    rs: RenderShader,",
    "    cs: ComputeShader,",
    "}",
    "impl Sketch for StageDemo {",
    "    fn setup(&mut self) {",
    "        self.pts = Buffer::new::<Float4>(64);",
    "        self.trail = Texture::new(64, 64);",
    '        self.rs = RenderShader::new(r#"',
    "            ver",
    "            pts",
    "            canv",
    '        "#).buffer("pts", &self.pts);',
    '        self.cs = ComputeShader::new(r#"',
    "            mai",
    "            write_",
    "            hash1",
    "            tex_",
    '        "#).buffer("pts", &self.pts).texture("trail", &self.trail);',
    '        let _r = RenderShader::new("").',
    '        let _c = ComputeShader::new("").',
    "    }",
    "}",
  ].join("\n");

  const queryAfter = (needle) =>
    queryCompletions(code, code.indexOf(needle) + needle.length, false);

  const qVer = queryAfter("            ver");
  assert.ok(qVer && qVer.items.some((i) => i.label === "vertex" && i.kind === "snippet"));
  const qPts = queryAfter("            pts");
  assert.ok(qPts && qPts.items.some((i) => i.label === "pts" && i.signature.includes("array<vec4f>")));
  const qCanv = queryAfter("            canv");
  assert.ok(!qCanv || !qCanv.items.some((i) => i.label === "canvas"));

  const qMain = queryAfter("            mai");
  assert.ok(qMain && qMain.items.some((i) => i.label === "main" && i.kind === "snippet"));
  const qWrite = queryAfter("            write_");
  assert.ok(qWrite && qWrite.items.some((i) => i.label === "write_trail"));
  const qHash = queryAfter("            hash1");
  assert.ok(qHash && qHash.items.some((i) => i.label === "hash12"));
  const qTex = queryAfter("            tex_");
  assert.ok(qTex && qTex.items.some((i) => i.label === "tex_sample"));

  const qRsChain = queryAfter('RenderShader::new("").');
  assert.ok(qRsChain && qRsChain.items.some((i) => i.label === "highlight"));
  assert.ok(qRsChain.items.some((i) => i.label === "buffer"));
  assert.ok(!qRsChain.items.some((i) => i.label === "texture_read"));

  const qCsChain = queryAfter('ComputeShader::new("").');
  assert.ok(qCsChain && qCsChain.items.some((i) => i.label === "buffer_read"));
  assert.ok(qCsChain.items.some((i) => i.label === "texture"));
  assert.ok(!qCsChain.items.some((i) => i.label === "highlight"));
});

test("web live WGSL diagnostics validate PixelShader, RenderShader, and ComputeShader via hipparchia-wasm", async () => {
  const wasmMod = await import("../pkg/wasm/hipparchia_wasm.js");
  const wasmBytes = fs.readFileSync(
    path.join(REPO_ROOT, "web", "pkg", "wasm", "hipparchia_wasm_bg.wasm"),
  );
  wasmMod.initSync({ module: wasmBytes });

  const validateViaWasm = (wgslSrc, uniformsSpec, bindings) => {
    const err =
      bindings?.kind === "render"
        ? wasmMod.validate_render_wgsl_shader_with_bindings(
            wgslSrc,
            uniformsSpec,
            bindings.buffersSpec,
          )
        : bindings?.kind === "compute"
          ? wasmMod.validate_compute_wgsl_shader_with_bindings(
              wgslSrc,
              uniformsSpec,
              bindings.buffersSpec,
              bindings.texturesSpec,
            )
          : wasmMod.validate_wgsl_shader(wgslSrc, uniformsSpec);
    if (!err) return null;
    try {
      return { message: err.message, line: err.line, column: err.column };
    } finally {
      err.free();
    }
  };

  // All 5 bundled shader examples must pass with zero false positives
  for (const fname of [
    "pixel_shader.rs",
    "render_shader.rs",
    "compute_particles.rs",
    "spinning_cube.rs",
    "feedback_trails.rs",
  ]) {
    const src = fs.readFileSync(path.join(REPO_ROOT, "examples", fname), "utf8");
    const diags = buildWgslDiagnostics(src, fname, validateViaWasm);
    assert.deepEqual(diags, [], `${fname} must have zero WGSL diagnostics`);
  }

  // Invalid PixelShader
  const badPixel = [
    "use hipparchia::prelude::*;",
    "fn setup() {",
    '    let _p = PixelShader::new(r#"',
    "        fn shade(uv: vec2f, color: vec4f) -> vec4f {",
    "            return bad_pixel_var;",
    "        }",
    '    "#);',
    "}",
  ].join("\n");
  const pDiags = buildWgslDiagnostics(badPixel, "bad_pixel.rs", validateViaWasm);
  assert.equal(pDiags.length, 1);
  assert.equal(pDiags[0].line, 5);
  assert.equal(pDiags[0].col, badPixel.split("\n")[4].indexOf("bad_pixel_var") + 1);

  // Invalid RenderShader
  const badRender = [
    "use hipparchia::prelude::*;",
    "fn setup() {",
    '    let _r = RenderShader::new(r#"',
    "        fn vertex(index: u32, instance: u32) -> Vertex {",
    "            return Vertex(bad_render_pos);",
    "        }",
    "        fn fragment() -> vec4f { return vec4f(1.0); }",
    '    "#);',
    "}",
  ].join("\n");
  const rDiags = buildWgslDiagnostics(badRender, "bad_render.rs", validateViaWasm);
  assert.equal(rDiags.length, 1);
  assert.equal(rDiags[0].line, 5);
  assert.equal(rDiags[0].col, badRender.split("\n")[4].indexOf("bad_render_pos") + 1);

  // Invalid ComputeShader
  const badCompute = [
    "use hipparchia::prelude::*;",
    "fn setup() {",
    "    let b = Buffer::new::<Float4>(8);",
    '    let _c = ComputeShader::new(r#"',
    "        fn main(id: vec3u) {",
    "            bad_compute_buf[id.x] = vec4f(1.0);",
    "        }",
    '    "#).buffer("pts", &b);',
    "}",
  ].join("\n");
  const cDiags = buildWgslDiagnostics(badCompute, "bad_compute.rs", validateViaWasm);
  assert.equal(cDiags.length, 1);
  assert.equal(cDiags[0].line, 6);
  assert.equal(cDiags[0].col, badCompute.split("\n")[5].indexOf("bad_compute_buf") + 1);
});

test("web Coach retrieval covers RenderShader, ComputeShader, Buffer, and Texture", () => {
  assert.ok(COACH_API_CARD.includes("RenderShader"));
  assert.ok(COACH_API_CARD.includes("ComputeShader"));
  assert.ok(COACH_API_CARD.includes("write_<name>"));

  const renderHits = retrieveReferenceDocs("RenderShader Varyings draw_triangles clear_depth", 3);
  assert.ok(renderHits.some((d) => d.slug === "render_shader"));

  const computeHits = retrieveReferenceDocs("ComputeShader Buffer dispatch storage buffer", 3);
  assert.ok(computeHits.some((d) => d.slug === "compute_shader"));
  assert.ok(computeHits.some((d) => d.slug === "buffer"));

  const texHits = retrieveReferenceDocs("Texture canvas_to_texture tex_sample", 3);
  assert.ok(texHits.some((d) => d.slug === "texture" || d.slug === "canvas_to_texture"));
});

test("web editor [EXPORT GIF] and shortcut open preview dialog without auto-downloading", () => {
  const editorTs = fs.readFileSync(path.join(__dirname, "src", "editor.ts"), "utf8");
  const editorJs = fs.readFileSync(path.join(__dirname, "dist", "editor.js"), "utf8");
  const editorHtml = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");

  for (const [label, src] of [
    ["src/editor.ts", editorTs],
    ["dist/editor.js", editorJs],
  ]) {
    assert.match(
      src,
      /async function exportCurrentGif\(download = false\)/,
      `${label}: exportCurrentGif must default download to false`,
    );
    assert.doesNotMatch(
      src,
      /exportCurrentGif\(\s*true\s*\)/,
      `${label}: UI triggers must not auto-download via exportCurrentGif(true)`,
    );
    assert.match(
      src,
      /btnExportGif\.addEventListener\("click",\s*\(\)\s*=>\s*void exportCurrentGif\(false\)\)/,
      `${label}: [EXPORT GIF] click handler must open preview without auto-downloading`,
    );
    assert.match(
      src,
      /if\s*\(download\)\s*\{\s*triggerBlobDownload\(blob,\s*filename\);\s*\}/,
      `${label}: exportCurrentGif must only call triggerBlobDownload when download is true`,
    );
    assert.match(
      src,
      /btnGifDownload\.addEventListener\("click",\s*\(\)\s*=>\s*\{[\s\S]*?triggerBlobDownload\(blob,\s*gifPreview\.filename\);/,
      `${label}: [DOWNLOAD .GIF] dialog button must trigger the GIF download`,
    );
  }

  const modalMatch = editorHtml.match(/<div id="gif-modal"[\s\S]*?<\/div>\s*<\/div>\s*<\/div>/);
  assert.ok(modalMatch, "index.html must define #gif-modal");
  assert.ok(
    modalMatch[0].includes('id="btn-gif-download"'),
    "index.html must keep #btn-gif-download inside #gif-modal",
  );
});

test("web GIF optimize helpers normalize options, scale delays, and parse target KB", () => {
  assert.equal(defaultGifDelayCs(15), 7);
  assert.equal(defaultGifDelayCs(30), 3);
  assert.equal(defaultGifDelayCs(60), 2);

  const def = defaultGifOptimizeOptions(15);
  assert.deepEqual(def, {
    delayCs: 7,
    frameSkip: 1,
    colors: 128,
    dither: 0,
    scale: 1,
    lossy: 0,
    frameDiff: false,
    loopCount: 0,
  });
  assert.equal(isDefaultGifOptimizeOptions(def, 15), true);

  const clamped = normalizeGifOptimizeOptions({
    delayCs: 0,
    frameSkip: 9,
    colors: 1,
    dither: 99,
    scale: 8,
    lossy: 999,
    frameDiff: true,
    loopCount: -3,
  });
  assert.deepEqual(clamped, {
    delayCs: 1,
    frameSkip: 4,
    colors: 2,
    dither: 0,
    scale: 4,
    lossy: 200,
    frameDiff: true,
    loopCount: 0,
  });

  for (const mode of [0, 1, 2, 3]) {
    const normalized = normalizeGifOptimizeOptions({ ...def, dither: mode });
    assert.equal(normalized.dither, mode, `dither mode ${mode} must be preserved`);
  }
  assert.equal(isDefaultGifOptimizeOptions({ ...def, dither: 3 }, 15), false);
  assert.equal(normalizeGifOptimizeOptions({ ...def, dither: 4 }).dither, 0);

  assert.equal(scaleDelayCsForFrameSkip(7, 1, 2), 14);
  assert.equal(scaleDelayCsForFrameSkip(14, 2, 1), 7);
  assert.ok(Math.abs(effectiveSpeedMultiplier(15, 7, 1) - 1.0) < 0.01);
  assert.ok(Math.abs(effectiveSpeedMultiplier(15, 14, 2) - 1.0) < 0.01);
  assert.equal(delayCsForSpeed(15, 2.0, 2), 7);

  assert.equal(parseTargetSizeKb("128"), 128 * 1024);
  assert.equal(parseTargetSizeKb("64.5"), Math.round(64.5 * 1024));
  assert.equal(parseTargetSizeKb(""), null);
  assert.equal(parseTargetSizeKb("0"), null);
  assert.equal(parseTargetSizeKb("-10"), null);

  assert.deepEqual(computeOutputDimensions(64, 48, 3), { width: 192, height: 144 });
  assert.equal(computeOutputFrameCount(10, 1), 10);
  assert.equal(computeOutputFrameCount(10, 2), 5);
  assert.equal(computeOutputFrameCount(10, 3), 4);
  assert.equal(computeOutputFrameCount(10, 4), 3);
});

test("hipparchia-wasm GifOptimizeSession matches GifRecorder on defaults and optimizes all options", async () => {
  const wasmMod = await import("../pkg/wasm/hipparchia_wasm.js");
  const wasmBytes = fs.readFileSync(
    path.join(REPO_ROOT, "web", "pkg", "wasm", "hipparchia_wasm_bg.wasm"),
  );
  wasmMod.initSync({ module: wasmBytes });

  const w = 48;
  const h = 48;
  const fps = 15;
  const frameCount = 12;
  const frames = [];
  for (let f = 0; f < frameCount; f++) {
    const rgba = new Uint8Array(w * h * 4);
    const shift = (f * 3) % w;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        if (x >= 4 && x < 12 && y >= 4 && y < 12) {
          // Pure Cyan spot highlight
          rgba[i] = 0;
          rgba[i + 1] = 255;
          rgba[i + 2] = 255;
          rgba[i + 3] = 255;
        } else if (x >= w / 2) {
          const level = (Math.floor(((x + shift) * 127) / w) + Math.floor((y * 127) / h)) % 128;
          const g = Math.round((level * 255) / 127);
          rgba[i] = g;
          rgba[i + 1] = g;
          rgba[i + 2] = g;
          rgba[i + 3] = 255;
        } else {
          const level = (Math.floor((x * 63) / w) + Math.floor((y * 63) / h)) % 128;
          const g = Math.round((level * 255) / 127);
          rgba[i] = g;
          rgba[i + 1] = g;
          rgba[i + 2] = g;
          rgba[i + 3] = 255;
        }
      }
    }
    frames.push(rgba);
  }

  // Legacy GifRecorder output
  const recorder = new wasmMod.GifRecorder(w, h, fps);
  for (const f of frames) recorder.add_frame(f);
  const legacyBytes = recorder.finish();
  recorder.free();

  // GifOptimizeSession with defaults must match byte-for-byte
  const session = new wasmMod.GifOptimizeSession(w, h, fps);
  try {
    for (const f of frames) session.add_frame(f);
    assert.equal(session.width(), w);
    assert.equal(session.height(), h);
    assert.equal(session.fps(), fps);
    assert.equal(session.frame_count(), frameCount);

    const delayCs = wasmMod.default_gif_delay_cs(fps);
    const defaultBytes = session.encode(delayCs, 1, 128, 0, 1, 0, false, 0);
    assert.deepEqual(
      Buffer.from(defaultBytes),
      Buffer.from(legacyBytes),
      "default GifOptimizeSession output must match GifRecorder byte-for-byte",
    );

    // Fewer colors + frame diff + lossy shrink size
    const optDiff = session.encode(delayCs, 1, 16, 1, 1, 0, true, 0);
    assert.ok(optDiff.byteLength < defaultBytes.byteLength, "diff + 16 colors must shrink size");

    const optLossy = session.encode(delayCs, 1, 16, 0, 1, 80, true, 0);
    const optNoLossy = session.encode(delayCs, 1, 16, 0, 1, 0, true, 0);
    assert.ok(optLossy.byteLength <= optNoLossy.byteLength, "lossy must shrink or keep size");

    // BlueNoise dithering (3) produces a valid GIF89a distinct from Off (0) and Bayer (2)
    const optBlueNoise = session.encode(delayCs, 1, 8, 3, 1, 0, false, 0);
    const optOff8 = session.encode(delayCs, 1, 8, 0, 1, 0, false, 0);
    const optBayer8 = session.encode(delayCs, 1, 8, 2, 1, 0, false, 0);
    assert.equal(Buffer.from(optBlueNoise.subarray(0, 6)).toString("ascii"), "GIF89a");
    assert.notDeepEqual(
      Buffer.from(optBlueNoise),
      Buffer.from(optOff8),
      "BlueNoise dither must differ from Off",
    );
    assert.notDeepEqual(
      Buffer.from(optBlueNoise),
      Buffer.from(optBayer8),
      "BlueNoise dither must differ from Bayer",
    );

    // Target size solver preserves BlueNoise dither selection
    const fittedBn = session.fit_target_size(
      Math.floor(defaultBytes.byteLength * 0.5),
      delayCs,
      1,
      128,
      3,
      1,
      0,
      false,
      0,
    );
    try {
      assert.equal(fittedBn.dither, 3, "fit_target_size must preserve BlueNoise dither (3)");
      assert.equal(Buffer.from(fittedBn.bytes().subarray(0, 6)).toString("ascii"), "GIF89a");
    } finally {
      fittedBn.free();
    }

    // Integer scale 3x updates GIF logical screen descriptor header (bytes 6..10 LE u16)
    const scaled = session.encode(delayCs, 2, 16, 2, 3, 0, true, 2);
    const view = new DataView(scaled.buffer, scaled.byteOffset, scaled.byteLength);
    assert.equal(view.getUint16(6, true), w * 3);
    assert.equal(view.getUint16(8, true), h * 3);

    // Target size solver fits reachable budget and reports unreachable budget cleanly
    const targetBytes = Math.floor(defaultBytes.byteLength * 0.35);
    const fitted = session.fit_target_size(targetBytes, delayCs, 1, 128, 0, 1, 0, false, 0);
    try {
      assert.equal(fitted.fits, true, `expected target ${targetBytes} to fit: ${fitted.summary}`);
      assert.ok(fitted.file_size <= targetBytes);
      assert.equal(fitted.bytes().byteLength, fitted.file_size);
      assert.ok(fitted.summary.length > 0);
    } finally {
      fitted.free();
    }

    const impossible = session.fit_target_size(64, delayCs, 1, 128, 0, 1, 0, false, 0);
    try {
      assert.equal(impossible.fits, false);
      assert.ok(impossible.file_size < defaultBytes.byteLength);
      assert.match(impossible.summary, /Could not fit/);
    } finally {
      impossible.free();
    }
  } finally {
    session.free();
  }
});

test("web editor Optimize tab HTML, worker wiring, and service worker precache stay intact", () => {
  const editorHtml = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
  const editorTs = fs.readFileSync(path.join(__dirname, "src", "editor.ts"), "utf8");
  const editorJs = fs.readFileSync(path.join(__dirname, "dist", "editor.js"), "utf8");
  const swJs = fs.readFileSync(path.join(__dirname, "sw.js"), "utf8");

  for (const id of [
    "btn-gif-tab-preview",
    "btn-gif-tab-optimize",
    "gif-optimize-panel",
    "gif-opt-delay",
    "gif-opt-colors",
    "gif-opt-lossy",
    "btn-gif-opt-diff",
    "btn-gif-opt-loop-forever",
    "btn-gif-opt-loop-times",
    "gif-opt-loop-n",
    "gif-opt-target-kb",
    "btn-gif-opt-fit",
    "btn-gif-opt-reset",
    "gif-opt-target-status",
  ]) {
    assert.ok(editorHtml.includes(`id="${id}"`), `index.html must include #${id}`);
  }
  assert.match(editorHtml, />Optimize<\/button>/);
  assert.ok(
    editorHtml.includes('data-gif-dither="3">BlueNoise</button>'),
    'index.html must include BlueNoise dither option (data-gif-dither="3")',
  );

  for (const [label, src] of [
    ["src/editor.ts", editorTs],
    ["dist/editor.js", editorJs],
  ]) {
    assert.match(src, /recordGifFrames/, `${label}: must keep raw frames via recordGifFrames`);
    assert.match(src, /GifOptimizeWorkerClient/, `${label}: must re-encode via GifOptimizeWorkerClient`);
  }

  assert.ok(swJs.includes('"./dist/gif_optimize.js"'), "sw.js must precache gif_optimize.js");
  assert.ok(swJs.includes('"./dist/gif_worker.js"'), "sw.js must precache gif_worker.js");
});

test("web editor Optimize tab uses two-column grid, thin monochrome slider tracks, and stable modal height", () => {
  const editorCss = fs.readFileSync(path.join(__dirname, "style.css"), "utf8");
  const editorTs = fs.readFileSync(path.join(__dirname, "src", "editor.ts"), "utf8");
  const editorJs = fs.readFileSync(path.join(__dirname, "dist", "editor.js"), "utf8");

  assert.match(
    editorCss,
    /\.gif-opt-row\s*\{[^}]*display:\s*grid;[^}]*grid-template-columns:\s*\d+px\s+minmax\(0,\s*1fr\);/,
    "style.css must lay out .gif-opt-row as a two-column grid",
  );
  assert.match(
    editorCss,
    /\.gif-opt-row\s*>\s*:not\(\.gif-opt-label\)\s*\{[^}]*justify-self:\s*end;/,
    "style.css must right-align Optimize controls in the second column",
  );
  assert.match(
    editorCss,
    /\.gif-opt-range::-webkit-slider-runnable-track\s*\{[^}]*height:\s*1px;/,
    "style.css must style WebKit range sliders with a 1px horizontal track",
  );
  assert.match(
    editorCss,
    /\.gif-opt-range::-webkit-slider-thumb\s*\{[^}]*border:\s*1px\s+solid\s+var\(--fg\);/,
    "style.css must style WebKit range thumbs as fg-outlined boxes",
  );
  assert.match(
    editorCss,
    /\.gif-opt-range::-moz-range-track\s*\{[^}]*height:\s*1px;/,
    "style.css must style Firefox range sliders with a 1px horizontal track",
  );
  assert.match(
    editorCss,
    /\.gif-opt-range::-moz-range-progress\s*\{[^}]*height:\s*1px;[^}]*background:\s*var\(--fg\);/,
    "style.css must style Firefox range filled segment with var(--fg)",
  );
  assert.match(
    editorCss,
    /\.gif-main-layout\s*\{[^}]*min-height:\s*\d+px;/,
    "style.css must reserve a stable min-height on .gif-main-layout across tabs",
  );
  assert.match(
    editorCss,
    /\.gif-opt-status\s*\{[^}]*text-align:\s*right;/,
    "style.css must right-align the Target KB status line with the grid",
  );
  for (const [label, src] of [
    ["src/editor.ts", editorTs],
    ["dist/editor.js", editorJs],
  ]) {
    assert.match(src, /--range-pct/, `${label}: must sync --range-pct for slider track fills`);
  }
});
