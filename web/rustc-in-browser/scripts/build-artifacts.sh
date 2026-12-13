#!/usr/bin/env bash
# Reproducibly downloads pinned upstream artifacts and builds all runtime
# binaries needed by the in-browser Hipparchia Rust compiler demo into dist/.
#
# Requirements: curl, tar, zstd, xz (or tar -J), python3, node (>= 20), cargo
# with the wasm32-unknown-unknown target installed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../.." && pwd)"

CACHE_DIR="${BUILD_CACHE_DIR:-$EXP_DIR/cache}"
DIST_DIR="$EXP_DIR/dist"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hipparchia-browser-rustc-build.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

# --- Pinned upstream versions & SHA-256 checksums ---
# 1. Prebuilt cranelift-backed rustc.wasm (host: wasm32-wasip1, rustc 1.96.0-dev,
#    Cranelift 0.130.0 + clif2wasm), built from AngelOnFira/rust@riw-wasm20
#    (commit cc6954e02cb99b83a66805a51717c6920915113a, upstream base e6b64a2f).
RUSTC_WASM_URL="https://github.com/AngelOnFira/wasm-rustc/releases/download/artifacts-test-7/rustc-wasm.tar.zst"
RUSTC_WASM_SHA256="a96f6d53afff3c95d6387def27f6ddb53a02575679dc6c981d60797c32dcd022"

# 2. Official Rust std sysroot for wasm32-unknown-unknown from nightly-2026-04-02
#    (commit 7e46c5f6fb87f8cf4353e058479cef15d1d952b4, 3 commits prior to e6b64a2f
#    with identical rustc_metadata binary schema).
RUST_STD_URL="https://static.rust-lang.org/dist/2026-04-02/rust-std-nightly-wasm32-unknown-unknown.tar.xz"
RUST_STD_SHA256="ab3b0ef853d797f78bd262c4fe4ff4f97ce46ff3e432fb9f438e76fe5034b759"

# 3. Pure-JS WASI preview1 shim for browsers (MIT OR Apache-2.0).
WASI_SHIM_URL="https://registry.npmjs.org/@bjorn3/browser_wasi_shim/-/browser_wasi_shim-0.4.2.tgz"
WASI_SHIM_SHA256="9c0281520d0e99f027ec7c1c79b4036c0f8168ed9bf98aba19db4737a1333782"

mkdir -p "$CACHE_DIR" "$DIST_DIR/vendor/browser_wasi_shim"

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

fetch_pinned() {
  local url="$1"
  local dest="$2"
  local expected="$3"
  if [[ ! -f "$dest" ]]; then
    echo "Downloading $(basename "$dest")..."
    curl -fSL -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  if [[ -n "$expected" ]]; then
    local actual
    actual="$(sha256_file "$dest")"
    if [[ "$actual" != "$expected" ]]; then
      echo "ERROR: SHA-256 mismatch for $dest" >&2
      echo "  expected: $expected" >&2
      echo "  actual:   $actual" >&2
      exit 1
    fi
  fi
}

fetch_pinned "$RUSTC_WASM_URL" "$CACHE_DIR/rustc-wasm.tar.zst" "$RUSTC_WASM_SHA256"
fetch_pinned "$RUST_STD_URL" "$CACHE_DIR/rust-std-nightly-2026-04-02-wasm32-unknown-unknown.tar.xz" "$RUST_STD_SHA256"
fetch_pinned "$WASI_SHIM_URL" "$CACHE_DIR/browser_wasi_shim-0.4.2.tgz" "$WASI_SHIM_SHA256"

echo "Extracting rustc.wasm..."
tar --zstd -xf "$CACHE_DIR/rustc-wasm.tar.zst" -C "$WORK_DIR"
cp "$WORK_DIR/rustc/rustc.wasm" "$DIST_DIR/rustc.wasm"

echo "Extracting @bjorn3/browser_wasi_shim@0.4.2..."
mkdir -p "$WORK_DIR/wasi_shim"
tar -xzf "$CACHE_DIR/browser_wasi_shim-0.4.2.tgz" -C "$WORK_DIR/wasi_shim"
rm -rf "$DIST_DIR/vendor/browser_wasi_shim"
mkdir -p "$DIST_DIR/vendor/browser_wasi_shim"
cp -R "$WORK_DIR/wasi_shim/package/dist/." "$DIST_DIR/vendor/browser_wasi_shim/"
cp "$WORK_DIR/wasi_shim/package/LICENSE-MIT" "$DIST_DIR/vendor/browser_wasi_shim/" 2>/dev/null || true
cp "$WORK_DIR/wasi_shim/package/LICENSE-APACHE" "$DIST_DIR/vendor/browser_wasi_shim/" 2>/dev/null || true

echo "Extracting and trimming wasm32-unknown-unknown std sysroot..."
SYSROOT_FULL="$WORK_DIR/sysroot-full"
SYSROOT_TRIM="$WORK_DIR/sysroot-trim"
SYSROOT_LIBDIR="$SYSROOT_TRIM/lib/rustlib/wasm32-unknown-unknown/lib"
mkdir -p "$SYSROOT_FULL" "$SYSROOT_LIBDIR"
tar -xJf "$CACHE_DIR/rust-std-nightly-2026-04-02-wasm32-unknown-unknown.tar.xz" \
  -C "$SYSROOT_FULL" --strip-components=2

# Crates required for std + panic=abort on wasm32-unknown-unknown.
# Every crate exposed to rustc.wasm via .rmeta MUST also have its .rlib bundled
# for riwl_wasm at link time: with default upstream generic sharing, rustc.wasm
# emits references to generic monomorphizations exported in any loaded .rmeta
# (e.g. core::slice::copy_from_slice_impl::<u8> instantiated in libminiz_oxide).
SYSROOT_CRATE_PREFIXES=(
  libstd-
  libpanic_abort-
  libdlmalloc-
  liballoc-
  libcore-
  libcompiler_builtins-
  libhashbrown-
  librustc_demangle-
  libcfg_if-
  libunwind-
  libstd_detect-
  liblibc-
  librustc_std_workspace_core-
  librustc_std_workspace_alloc-
  librustc_std_workspace_std-
  libminiz_oxide-
  libadler2-
  libobject-
  libgimli-
  libaddr2line-
  libmemchr-
)

FULL_LIBDIR="$SYSROOT_FULL/lib/rustlib/wasm32-unknown-unknown/lib"

echo "Aligning sysroot metadata version header & __rustc allocator symbol hash to rustc 1.96.0-dev..."
python3 - "$FULL_LIBDIR" <<'PY'
import glob, os, sys

libdir = sys.argv[1]
target_ver = b"\x10rustc 1.96.0-dev\xc1"
meta_magic = b"rust\x00\x00\x00\n"
old_alloc_hash = b"Csezl0Lmzkq7C_7___rustc"
new_alloc_hash = b"Cs3VXMJi7HSJc_7___rustc"
assert len(old_alloc_hash) == len(new_alloc_hash)

ver_count = 0
hash_count = 0
for path in sorted(glob.glob(os.path.join(libdir, "*.rmeta")) + glob.glob(os.path.join(libdir, "*.rlib"))):
    raw = open(path, "rb").read()
    data = bytearray(raw)
    changed = False

    # 1. Stamp rustc_version string at METADATA_HEADER + 8 without shifting any offsets
    #    (old string is 43 bytes + len + sentinel; new string is 16 bytes + len + sentinel).
    idx = 0
    while True:
        pos = data.find(meta_magic, idx)
        if pos == -1:
            break
        ver_pos = pos + 16
        if ver_pos < len(data):
            ver_len = data[ver_pos]
            ver_str = bytes(data[ver_pos + 1 : ver_pos + 1 + ver_len])
            if ver_str.startswith(b"rustc 1.96.0-nightly"):
                assert len(target_ver) <= 1 + ver_len + 1, (path, ver_len)
                data[ver_pos : ver_pos + len(target_ver)] = target_ver
                changed = True
                ver_count += 1
                idx = ver_pos + len(target_ver)
                continue
        idx = pos + 8

    # 2. Align the 13-byte compiler-version hash on internal `___rustc` allocator symbols
    #    so LLVM-compiled libstd/liballoc link cleanly with rustc.wasm's allocator_shim.o.
    if old_alloc_hash in data:
        data = bytearray(bytes(data).replace(old_alloc_hash, new_alloc_hash))
        changed = True
        hash_count += 1

    if changed:
        open(path, "wb").write(data)

print(f"  aligned version header in {ver_count} locations, __rustc hash in {hash_count} archives")
PY

for p in "${SYSROOT_CRATE_PREFIXES[@]}"; do
  cp "$FULL_LIBDIR/${p}"*.rmeta "$SYSROOT_LIBDIR/"
  cp "$FULL_LIBDIR/${p}"*.rlib "$SYSROOT_LIBDIR/"
done

echo "Precompiling libhipparchia_sketch.rlib and allocator_shim.o with rustc.wasm..."
# Node 20/22 (V8 11/12) can trigger synchronous GC inside node:wasi V8 Fast API
# callbacks (NgLibMemoryManager -> AdjustAmountOfExternalAllocatedMemory ->
# CollectGarbage), crashing with SIGABRT (Node 20) or SIGSEGV (Node 22).
# Disabling TurboFan fast API calls keeps WASI syscalls on safepointed slow paths.
NODE_WASI_FLAGS=(--no-warnings)
if node --no-turbo-fast-api-calls -e "" >/dev/null 2>&1; then
  NODE_WASI_FLAGS+=(--no-turbo-fast-api-calls)
fi
node "${NODE_WASI_FLAGS[@]}" --input-type=module - "$DIST_DIR/rustc.wasm" "$SYSROOT_TRIM" "$WORK_DIR" "$REPO_ROOT" <<'JS'
import { WASI } from "node:wasi";
import { readFileSync, readdirSync, copyFileSync } from "node:fs";
import { join } from "node:path";

const [rustcPath, sysrootDir, workDir, repoRoot] = process.argv.slice(2);
const mod = await WebAssembly.compile(readFileSync(rustcPath));

function runRustc(args) {
  const wasi = new WASI({
    version: "preview1",
    args: ["rustc", ...args],
    env: { CLIF2WASM_OBJECT: "1" },
    preopens: {
      "/sysroot": sysrootDir,
      "/work": workDir,
      "/repo": repoRoot,
    },
  });
  const inst = new WebAssembly.Instance(mod, wasi.getImportObject());
  return wasi.start(inst);
}

// 1. Precompile crates/hipparchia-sketch as rlib for wasm32-unknown-unknown
const rc1 = runRustc([
  "--sysroot", "/sysroot",
  "--edition", "2021",
  "--crate-type", "rlib",
  "--crate-name", "hipparchia_sketch",
  "--target", "wasm32-unknown-unknown",
  "-Cpanic=abort",
  "/repo/crates/hipparchia-sketch/src/lib.rs",
  "-o", "/work/libhipparchia_sketch.rlib",
]);
if (rc1 !== 0) {
  console.error("Failed to compile hipparchia-sketch rlib:", rc1);
  process.exit(1);
}

// 2. Extract the deterministic 892-byte allocator_shim.rcgu.o emitted by rustc.wasm
//    for wasm32-unknown-unknown bin crates (so browser compiles can run with --emit=obj
//    and exit cleanly with status 0 without invoking the in-process riwl stub).
runRustc([
  "--sysroot", "/sysroot",
  "--edition", "2021",
  "--crate-type", "bin",
  "--target", "wasm32-unknown-unknown",
  "-Cpanic=abort",
  "-Csave-temps",
  "--extern", "hipparchia=/work/libhipparchia_sketch.rlib",
  "/repo/examples/rectangle.rs",
  "-o", "/work/probe.wasm",
]);

const shim = readdirSync(workDir).find((f) => f.endsWith("allocator_shim.rcgu.o"));
if (!shim) {
  console.error("Failed to locate allocator_shim.rcgu.o");
  process.exit(1);
}
copyFileSync(join(workDir, shim), join(workDir, "allocator_shim.o"));
console.log("  precompiled libhipparchia_sketch.rlib and allocator_shim.o");
JS

echo "Building hipparchia_riwl_wasm.wasm (wasm32-unknown-unknown static linker)..."
LINKER_TARGET_DIR="${CARGO_TARGET_DIR:-$EXP_DIR/linker/target}"
cargo build \
  --manifest-path "$EXP_DIR/linker/Cargo.toml" \
  --target-dir "$LINKER_TARGET_DIR" \
  --target wasm32-unknown-unknown \
  --release \
  --quiet
cp "$LINKER_TARGET_DIR/wasm32-unknown-unknown/release/hipparchia_riwl_wasm.wasm" \
  "$DIST_DIR/riwl_wasm.wasm"

echo "Packing sysroot.bundle and generating examples.json + manifest.json..."
python3 - "$SYSROOT_LIBDIR" "$WORK_DIR" "$DIST_DIR" "$REPO_ROOT" <<'PY'
import gzip, hashlib, json, os, struct, subprocess, sys, zlib

libdir, work_dir, dist_dir, repo_root = sys.argv[1:5]

entries = []
# 1. .rmeta files mounted into rustc.wasm's WASI /sysroot
for fname in sorted(os.listdir(libdir)):
    if fname.endswith(".rmeta"):
        entries.append((f"rmeta/lib/rustlib/wasm32-unknown-unknown/lib/{fname}", os.path.join(libdir, fname)))

# 2. Precompiled hipparchia-sketch rlib (used by both rustc.wasm and riwl_wasm.wasm)
entries.append(("hipparchia/libhipparchia_sketch.rlib", os.path.join(work_dir, "libhipparchia_sketch.rlib")))

# 3. Precompiled allocator_shim.o + std .rlib archives (loaded once into riwl_wasm.wasm StaticPool)
entries.append(("link/allocator_shim.o", os.path.join(work_dir, "allocator_shim.o")))
for fname in sorted(os.listdir(libdir)):
    if fname.endswith(".rlib"):
        entries.append((f"link/{fname}", os.path.join(libdir, fname)))

payloads = []
index_files = []
offset = 0
for virt_path, disk_path in entries:
    data = open(disk_path, "rb").read()
    index_files.append({"p": virt_path, "o": offset, "l": len(data)})
    payloads.append(data)
    offset += len(data)

index_obj = {
    "format": "HPBR1",
    "rustcVersion": "1.96.0-dev",
    "rustcUpstream": "AngelOnFira/rust@riw-wasm20 (cc6954e02cb99b83a66805a51717c6920915113a)",
    "rustcRelease": "AngelOnFira/wasm-rustc@artifacts-test-7",
    "stdDist": "rust-std-nightly-2026-04-02-wasm32-unknown-unknown (7e46c5f6f)",
    "target": "wasm32-unknown-unknown",
    "totalBytes": offset,
    "files": index_files,
}
index_bytes = json.dumps(index_obj, separators=(",", ":")).encode("utf-8")
bundle_path = os.path.join(dist_dir, "sysroot.bundle")
with open(bundle_path, "wb") as f:
    f.write(b"HPBR1\n")
    f.write(struct.pack("<I", len(index_bytes)))
    f.write(index_bytes)
    for p in payloads:
        f.write(p)

# Export all browser-compatible repo examples (skip any requiring external crates
# not bundled in the browser sysroot, e.g. `::image::`).
examples_dir = os.path.join(repo_root, "examples")
examples = []
for fname in sorted(os.listdir(examples_dir)):
    if not fname.endswith(".rs"):
        continue
    src_path = os.path.join(examples_dir, fname)
    if not os.path.isfile(src_path):
        continue
    src = open(src_path, "r", encoding="utf-8").read()
    if "::image::" in src:
        continue
    name = fname[:-3]
    line_count = len(src.splitlines())
    examples.append({
        "id": name,
        "label": f"{fname} ({line_count} lines)",
        "filename": fname,
        "source": src,
    })
with open(os.path.join(dist_dir, "examples.json"), "w", encoding="utf-8") as f:
    json.dump(examples, f, indent=2)

# Measure exact uncompressed + gzip + brotli + zstd sizes for honest reporting
def measure(path):
    raw = open(path, "rb").read()
    gz = gzip.compress(raw, compresslevel=9)
    # Try brotli via node built-in zlib
    br_len = int(subprocess.check_output([
        "node", "-e",
        "const fs=require('fs'),z=require('zlib');console.log(z.brotliCompressSync(fs.readFileSync(process.argv[1]),{params:{[z.constants.BROTLI_PARAM_QUALITY]:6}}).length)",
        path,
    ]).decode().strip())
    zst_len = None
    try:
        zst_len = len(subprocess.check_output(["zstd", "-q", "-c", "-19", path]))
    except Exception:
        pass
    return {
        "raw": len(raw),
        "gzip": len(gz),
        "brotli": br_len,
        "zstd": zst_len,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }

wasi_js_total = 0
for root, _, files in os.walk(os.path.join(dist_dir, "vendor", "browser_wasi_shim")):
    for fn in files:
        if fn.endswith(".js"):
            wasi_js_total += os.path.getsize(os.path.join(root, fn))

manifest = {
    "rustcVersion": "1.96.0-dev",
    "rustcRelease": "AngelOnFira/wasm-rustc@artifacts-test-7",
    "rustcCommit": "cc6954e02cb99b83a66805a51717c6920915113a",
    "stdDist": "2026-04-02 (commit 7e46c5f6f)",
    "target": "wasm32-unknown-unknown",
    "assets": {
        "rustc.wasm": measure(os.path.join(dist_dir, "rustc.wasm")),
        "sysroot.bundle": measure(bundle_path),
        "riwl_wasm.wasm": measure(os.path.join(dist_dir, "riwl_wasm.wasm")),
    },
    "wasiShimJsBytes": wasi_js_total,
}
totals = {
    k: sum(a[k] for a in manifest["assets"].values() if a[k] is not None)
    for k in ("raw", "gzip", "brotli", "zstd")
}
manifest["totals"] = totals

with open(os.path.join(dist_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print("\n=== Artifact Sizes ===")
for name, m in manifest["assets"].items():
    print(f"  {name:16s}  raw={m['raw']/1e6:6.2f} MB  gzip={m['gzip']/1e6:6.2f} MB  brotli={m['brotli']/1e6:6.2f} MB  zstd={m['zstd']/1e6:6.2f} MB")
print(f"  {'TOTAL':16s}  raw={totals['raw']/1e6:6.2f} MB  gzip={totals['gzip']/1e6:6.2f} MB  brotli={totals['brotli']/1e6:6.2f} MB  zstd={totals['zstd']/1e6:6.2f} MB")
PY

echo "Done! Artifacts written to $DIST_DIR"
