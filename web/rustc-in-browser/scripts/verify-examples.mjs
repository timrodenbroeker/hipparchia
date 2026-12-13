#!/usr/bin/env -S node --no-warnings
// Verifies that the built in-browser compiler bundle (dist/rustc.wasm,
// dist/sysroot.bundle, dist/riwl_wasm.wasm) cleanly compiles, links, and
// validates every browser-compatible example in examples/*.rs as well as a
// direct user-sketch regression probe for upstream std monomorphizations
// (such as core::slice::copy_from_slice_impl::<u8> in libminiz_oxide).
//
// Usage: node --no-warnings web/rustc-in-browser/scripts/verify-examples.mjs

import { WASI } from "node:wasi";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(__dirname, "..", "dist");
const REPO_ROOT = path.resolve(__dirname, "..", "..", "..");
const EXAMPLES_DIR = path.join(REPO_ROOT, "examples");

const textDecoder = new TextDecoder();
const textEncoder = new TextEncoder();

function parseBundle(bytes) {
  const magic = textDecoder.decode(bytes.subarray(0, 6));
  if (magic !== "HPBR1\n") throw new Error(`Invalid bundle magic: ${JSON.stringify(magic)}`);
  const indexLen = new DataView(bytes.buffer, bytes.byteOffset + 6, 4).getUint32(0, true);
  const index = JSON.parse(textDecoder.decode(bytes.subarray(10, 10 + indexLen)));
  const base = 10 + indexLen;
  return index.files.map((f) => ({
    path: f.p,
    bytes: bytes.subarray(base + f.o, base + f.o + f.l),
  }));
}

function assertRmetaRlibParity(entries) {
  const rmetaCrates = new Set();
  const rlibCrates = new Set();
  for (const e of entries) {
    if (e.path.startsWith("rmeta/") && e.path.endsWith(".rmeta")) {
      rmetaCrates.add(path.basename(e.path, ".rmeta"));
    } else if (e.path.startsWith("link/") && e.path.endsWith(".rlib")) {
      rlibCrates.add(path.basename(e.path, ".rlib"));
    }
  }
  const missingRlibs = [...rmetaCrates].filter((c) => !rlibCrates.has(c)).sort();
  if (missingRlibs.length > 0) {
    throw new Error(
      `sysroot.bundle exposes .rmeta without matching .rlib for: ${missingRlibs.join(", ")}`,
    );
  }
  if (rmetaCrates.size === 0) {
    throw new Error("sysroot.bundle contains no .rmeta entries");
  }
  return rmetaCrates.size;
}

const t0 = performance.now();
const bundleBytes = fs.readFileSync(path.join(DIST_DIR, "sysroot.bundle"));
const entries = parseBundle(bundleBytes);
const crateCount = assertRmetaRlibParity(entries);

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "hipparchia-web-verify-"));
try {
  const sysrootDir = path.join(tmpDir, "sysroot");
  const hipparchiaDir = path.join(tmpDir, "hipparchia");
  const workDir = path.join(tmpDir, "work");
  fs.mkdirSync(workDir, { recursive: true });
  fs.mkdirSync(hipparchiaDir, { recursive: true });

  for (const e of entries) {
    if (e.path.startsWith("rmeta/")) {
      const dst = path.join(sysrootDir, e.path.slice("rmeta/".length));
      fs.mkdirSync(path.dirname(dst), { recursive: true });
      fs.writeFileSync(dst, e.bytes);
    } else if (e.path === "hipparchia/libhipparchia_sketch.rlib") {
      fs.writeFileSync(path.join(hipparchiaDir, "libhipparchia_sketch.rlib"), e.bytes);
    }
  }

  const rustcMod = await WebAssembly.compile(fs.readFileSync(path.join(DIST_DIR, "rustc.wasm")));
  const linkerMod = await WebAssembly.compile(fs.readFileSync(path.join(DIST_DIR, "riwl_wasm.wasm")));
  const linker = new WebAssembly.Instance(linkerMod).exports;

  const writeBuf = (bytes) => {
    const ptr = linker.alloc(bytes.length);
    new Uint8Array(linker.memory.buffer, ptr, bytes.length).set(bytes);
    return [ptr, bytes.length];
  };
  const readErr = () =>
    textDecoder.decode(new Uint8Array(linker.memory.buffer, linker.err_ptr(), linker.err_len()));

  linker.reset_static_pool();
  for (const e of entries) {
    if (e.path === "link/allocator_shim.o") {
      const [np, nl] = writeBuf(textEncoder.encode("allocator_shim.o"));
      const [dp, dl] = writeBuf(e.bytes);
      const r = linker.add_static_object(np, nl, dp, dl);
      linker.dealloc(np, nl);
      linker.dealloc(dp, dl);
      if (r !== 0) throw new Error(`add_static_object failed: ${readErr()}`);
    } else if (e.path === "hipparchia/libhipparchia_sketch.rlib" || e.path.startsWith("link/")) {
      const name = e.path.split("/").pop();
      const [np, nl] = writeBuf(textEncoder.encode(name));
      const [dp, dl] = writeBuf(e.bytes);
      const r = linker.add_static_archive(np, nl, dp, dl);
      linker.dealloc(np, nl);
      linker.dealloc(dp, dl);
      if (r !== 0) throw new Error(`add_static_archive(${name}) failed: ${readErr()}`);
    }
  }

  const targets = [];
  const exampleFiles = fs
    .readdirSync(EXAMPLES_DIR)
    .filter((f) => f.endsWith(".rs"))
    .sort();
  for (const fname of exampleFiles) {
    const srcPath = path.join(EXAMPLES_DIR, fname);
    if (!fs.statSync(srcPath).isFile()) continue;
    const src = fs.readFileSync(srcPath, "utf8");
    if (src.includes("::image::")) continue;
    targets.push({ name: fname, source: src });
  }

  // Ensure examples.json stayed in sync with the discovered browser-compatible examples.
  const examplesJson = JSON.parse(fs.readFileSync(path.join(DIST_DIR, "examples.json"), "utf8"));
  const jsonNames = examplesJson.map((e) => e.filename);
  const diskNames = targets.map((t) => t.name);
  if (JSON.stringify(jsonNames) !== JSON.stringify(diskNames)) {
    throw new Error(
      `dist/examples.json mismatch (${jsonNames.length} entries vs ${diskNames.length} on disk)`,
    );
  }

  // Direct user-sketch regression probe: triggers upstream core::slice::copy_from_slice_impl::<u8>
  // monomorphized in libminiz_oxide even if hipparchia-sketch itself stops calling copy_from_slice.
  targets.push({
    name: "__probe_copy_from_slice.rs",
    source: [
      "use hipparchia::prelude::*;",
      "fn draw() {",
      "    let mut buf = [0u8; 4];",
      "    buf.copy_from_slice(&[12, 34, 56, 78]);",
      "    background(buf[0]);",
      "}",
      "sketch!(fn draw);",
      "",
    ].join("\n"),
  });

  const requiredExports = ["memory", "main", "hp_setup", "hp_draw"];
  const failures = [];
  let minSize = Infinity;
  let maxSize = 0;

  for (const { name, source } of targets) {
    const srcPath = path.join(workDir, name);
    const objPath = path.join(workDir, "sketch.o");
    fs.writeFileSync(srcPath, source);
    if (fs.existsSync(objPath)) fs.unlinkSync(objPath);

    const wasi = new WASI({
      version: "preview1",
      args: [
        "rustc",
        "--sysroot",
        "/sysroot",
        "--edition",
        "2021",
        "--crate-type",
        "bin",
        "--target",
        "wasm32-unknown-unknown",
        "-Cpanic=abort",
        "-Coverflow-checks=off",
        "--emit=obj",
        "--color",
        "never",
        "--extern",
        "hipparchia=/hipparchia/libhipparchia_sketch.rlib",
        `/work/${name}`,
        "-o",
        "/work/sketch.o",
      ],
      env: { CLIF2WASM_OBJECT: "1" },
      preopens: {
        "/sysroot": sysrootDir,
        "/hipparchia": hipparchiaDir,
        "/work": workDir,
      },
    });

    const rustcInst = new WebAssembly.Instance(rustcMod, wasi.getImportObject());
    const rc = wasi.start(rustcInst);
    if (rc !== 0) {
      failures.push({ name, phase: "rustc", detail: `exit code ${rc}` });
      continue;
    }

    const objBytes = fs.readFileSync(objPath);
    const [op, ol] = writeBuf(objBytes);
    const linkRc = linker.link_sketch_object(op, ol);
    linker.dealloc(op, ol);
    if (linkRc !== 0) {
      failures.push({ name, phase: "riwl_wasm", detail: readErr().trim() });
      continue;
    }

    const wasmOut = new Uint8Array(
      linker.memory.buffer,
      linker.out_ptr(),
      linker.out_len(),
    ).slice();

    if (!WebAssembly.validate(wasmOut)) {
      failures.push({ name, phase: "validate", detail: "WebAssembly.validate returned false" });
      continue;
    }

    const mod = new WebAssembly.Module(wasmOut);
    const exportNames = new Set(WebAssembly.Module.exports(mod).map((e) => e.name));
    const missingExports = requiredExports.filter((x) => !exportNames.has(x));
    if (missingExports.length > 0) {
      failures.push({
        name,
        phase: "abi",
        detail: `missing exports: ${missingExports.join(", ")}`,
      });
      continue;
    }
    const foreignImports = WebAssembly.Module.imports(mod).filter(
      (i) => i.module !== "hipparchia",
    );
    if (foreignImports.length > 0) {
      failures.push({
        name,
        phase: "abi",
        detail: `unexpected non-hipparchia imports: ${foreignImports.map((i) => `${i.module}.${i.name}`).join(", ")}`,
      });
      continue;
    }

    minSize = Math.min(minSize, wasmOut.byteLength);
    maxSize = Math.max(maxSize, wasmOut.byteLength);
  }

  const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);
  if (failures.length > 0) {
    console.error(
      `FAIL: ${failures.length}/${targets.length} sketches failed in-browser compile/link (${elapsedSec}s):`,
    );
    for (const f of failures) {
      console.error(`  - ${f.name} [${f.phase}]: ${f.detail}`);
    }
    process.exit(1);
  }

  console.log(
    `PASS: ${targets.length} sketches (${diskNames.length} examples + 1 probe) compiled, linked, and validated against ${crateCount} sysroot crates in ${elapsedSec}s (wasm ${minSize}..${maxSize} bytes).`,
  );
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
