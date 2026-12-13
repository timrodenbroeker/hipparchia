// Opt-in AI Coach for the Hipparchia Web Editor.
//
// - Supports an in-browser WebGPU engine (lazily loaded @mlc-ai/web-llm) and an
//   opt-in remote OpenAI-compatible server engine (which never loads WebLLM).
// - Never imports WebLLM or downloads weights until the user explicitly opts in
//   to the in-browser engine.
// - In-browser model weights are cached lazily by WebLLM (Cache API / IndexedDB)
//   and are never precached by the PWA service worker.
// - Model-agnostic chat messages (no Qwen-specific prompt tokens).

import {
  buildWgslDiagnostics,
  type WgslValidateFn,
} from "./autocomplete.js";
import {
  COACH_API_CARD,
  COACH_REFERENCE_DOCS,
  type CoachRefDoc,
} from "./coach_catalogue.js";
import {
  isThinkingCapableModel,
  splitThinkingOutput,
} from "./coach_format.js";
import type { CompilerDiagnostic } from "./diagnostics.js";

export {
  formatHistoryUserText,
  formatUserTurnLabel,
  isSafeLinkUrl,
  isThinkingCapableModel,
  mdBlockKey,
  parseCoachMarkdown,
  parseInlineMarkdown,
  renderCoachMarkdownToHtml,
  renderHighlightedCodeBlockHtml,
  renderMdBlockToHtml,
  splitThinkingOutput,
  type MdBlock,
  type MdInline,
  type ThinkingSplit,
} from "./coach_format.js";

export type CoachMode = "hint" | "explain" | "code" | "ask";
export type CoachEngineKind = "webllm" | "remote";

export const WEBLLM_VERSION = "0.2.89";
export const WEBLLM_MODULE_URL = `https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@${WEBLLM_VERSION}/+esm`;
export const WEBLLM_RUNTIME_CACHE = "hipparchia-coach-runtime-v1";

/**
 * Base URL for Hipparchia's hosted WebLLM model bundles (weight folders and
 * compiled `.wasm` libraries). Currently points to public Hugging Face repos
 * under `FelixMartinez` and can be moved to an organization or static host
 * (e.g. `"https://huggingface.co/<org>"` or `"https://models.example.org/webllm"`)
 * by updating this constant.
 *
 * Setting this to `""` hides the self-hosted entries and falls back to the
 * prebuilt WebLLM catalog. On localhost only, `?coach_models_url=<url>` (or
 * `?coach_models_url=off`) and `localStorage` key
 * `hipparchia.webEditor.v1.coachModelsUrl` override this value for local testing.
 */
export const SELF_HOSTED_WEBLLM_BASE_URL = "https://huggingface.co/FelixMartinez";

export const DEFAULT_COACH_CONTEXT_WINDOW = 4096;
export const CHAT_FRAMING_OVERHEAD_TOKENS = 64;
export const COACH_FREQUENCY_PENALTY = 0.05;

export const COACH_SHARED_INTRO =
  "You are Coach, a friendly helper inside the Hipparchia editor. Hipparchia is a small Rust creative-coding library, similar to Processing. The person you help is a complete beginner to programming. Keep answers short (about 120 words at most unless they ask for more), plain and kind, and explain any programming word you use. Use only functions from the API card; Hipparchia names use snake_case (stroke_weight, not strokeWeight). Shaders are WGSL, not GLSL. If you are not sure, say so instead of guessing.";

export interface CoachWebModelCustomConfig {
  /** Weight folder path relative to `SELF_HOSTED_WEBLLM_BASE_URL` (or full `http(s)://` URL). */
  readonly modelPath: string;
  /** Compiled WebGPU `.wasm` path relative to `SELF_HOSTED_WEBLLM_BASE_URL` (or full `http(s)://` URL). */
  readonly modelLibPath: string;
  /** Optional MLC package manifest filename inside the weight folder (e.g. `"mlc-model-manifest.json"`). */
  readonly modelManifest?: string;
  /** Optional minimum WebGPU storage buffer binding size in bytes (needed when a weight tensor exceeds 128 MiB). */
  readonly bufferSizeRequiredBytes?: number;
  /** Optional WebGPU device features required by the compiled `.wasm` library (e.g. `["shader-f16"]`). */
  readonly requiredFeatures?: ReadonlyArray<string>;
  /** Optional WebLLM `low_resource_required` flag (default `false`). */
  readonly lowResourceRequired?: boolean;
}

export interface CoachWebModel {
  readonly id: string;
  readonly label: string;
  readonly downloadMB: number;
  readonly vramMB: number;
  readonly contextWindow: number;
  readonly maxContextWindow: number;
  readonly fallbackContextWindow: number;
  readonly license: string;
  readonly recommendedRamGB: number;
  readonly note?: string;
  readonly isDefault?: boolean;
  readonly supportsThinking?: boolean;
  readonly retired?: boolean;
  /** Present for self-hosted models registered via WebLLM `appConfig.model_list`. */
  readonly custom?: CoachWebModelCustomConfig;
}

/**
 * Editable list of prebuilt `@mlc-ai/web-llm@0.2.89` models, ordered best-first.
 * Any model from WebLLM's `prebuiltAppConfig.model_list` can be added here;
 * prompts use standard OpenAI chat messages so each model's own template applies.
 *
 * Context windows and VRAM figures are based on `@mlc-ai/web-llm@0.2.89`'s
 * `prebuiltAppConfig.model_list` plus each model's native `mlc-chat-config.json`:
 * - Qwen3.5 4B (hybrid GQA, max 256K): 8K default with 4K fallback, thinking disabled
 * - Qwen3 4B (GQA, max 40K): 8K default with 4K fallback, thinking disabled
 * - Ministral 3 3B (GQA 8 KV heads, max 256K, 2864 MB @ 4K): keep 4K to stay within ~2.9 GB VRAM
 */
export const COACH_WEB_MODELS: ReadonlyArray<CoachWebModel> = [
  // Hosted Gemma 4 builds compiled for @mlc-ai/web-llm@0.2.89 with 8K context.
  // Gemma 4 E4B is the default for new users and Gemma 4 E2B is listed next;
  // both stay hidden if SELF_HOSTED_WEBLLM_BASE_URL is cleared.
  {
    id: "gemma-4-E4B-it-q4f16_1-MLC",
    label: "Gemma 4 E4B",
    downloadMB: 4252,
    vramMB: 5120,
    contextWindow: 8192,
    maxContextWindow: 131072,
    fallbackContextWindow: 4096,
    license: "Apache-2.0",
    recommendedRamGB: 16,
    note: "default",
    isDefault: true,
    // WebLLM 0.2.89's gemma4_instruction template is already non-thinking, and
    // passing enable_thinking:false in WebLLM 0.2.89 injects Qwen <think> tokens.
    supportsThinking: false,
    custom: {
      modelPath: "gemma-4-E4B-it-q4f16_1-MLC",
      modelLibPath: "gemma-4-E4B-it-q4f16_1-MLC/resolve/main/gemma-4-E4B-it-q4f16_1_cs512-webgpu.wasm",
      modelManifest: "mlc-model-manifest.json",
      bufferSizeRequiredBytes: 335544320,
      requiredFeatures: ["shader-f16"],
      lowResourceRequired: false,
    },
  },
  {
    id: "gemma-4-E2B-it-q4f16_1-8k-MLC",
    label: "Gemma 4 E2B",
    downloadMB: 2712,
    vramMB: 3508,
    contextWindow: 8192,
    maxContextWindow: 131072,
    fallbackContextWindow: 4096,
    license: "Apache-2.0",
    recommendedRamGB: 12,
    note: "lighter",
    supportsThinking: false,
    custom: {
      modelPath: "gemma-4-E2B-it-q4f16_1-8k-MLC",
      modelLibPath: "gemma-4-E2B-it-q4f16_1-8k-MLC/resolve/main/gemma-4-E2B-it-q4f16_1_cs512-webgpu.wasm",
      modelManifest: "mlc-model-manifest.json",
      bufferSizeRequiredBytes: 201326592,
      requiredFeatures: ["shader-f16"],
      lowResourceRequired: false,
    },
  },
  {
    id: "Qwen3.5-4B-q4f16_1-MLC",
    label: "Qwen3.5 4B",
    downloadMB: 2273,
    vramMB: 3868,
    contextWindow: 8192,
    maxContextWindow: 262144,
    fallbackContextWindow: 4096,
    license: "Apache-2.0",
    recommendedRamGB: 12,
    note: "default",
    isDefault: true,
    supportsThinking: true,
  },
  {
    id: "Qwen3-4B-q4f16_1-MLC",
    label: "Qwen3 4B",
    downloadMB: 2171,
    vramMB: 3432,
    contextWindow: 8192,
    maxContextWindow: 40960,
    fallbackContextWindow: 4096,
    license: "Apache-2.0",
    recommendedRamGB: 12,
    supportsThinking: true,
  },
  {
    id: "Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC",
    label: "Ministral 3 3B",
    downloadMB: 1856,
    vramMB: 2864,
    contextWindow: 4096,
    maxContextWindow: 262144,
    fallbackContextWindow: 4096,
    license: "Apache-2.0",
    recommendedRamGB: 12,
    note: "lighter",
  },
];

/**
 * Previously offered models kept only so existing users who already downloaded
 * one are not broken and can see it marked "no longer offered" with [REMOVE].
 */
export const RETIRED_COACH_WEB_MODELS: ReadonlyArray<CoachWebModel> = [
  {
    id: "Qwen2.5-Coder-1.5B-Instruct-q4f16_1-MLC",
    label: "Qwen2.5-Coder 1.5B",
    downloadMB: 840,
    vramMB: 1742,
    contextWindow: 8192,
    maxContextWindow: 32768,
    fallbackContextWindow: 4096,
    license: "Apache-2.0",
    recommendedRamGB: 8,
    note: "no longer offered",
    retired: true,
  },
  {
    id: "Qwen2.5-Coder-0.5B-Instruct-q4f16_1-MLC",
    label: "Qwen2.5-Coder 0.5B",
    downloadMB: 276,
    vramMB: 993,
    contextWindow: 8192,
    maxContextWindow: 32768,
    fallbackContextWindow: 4096,
    license: "Apache-2.0",
    recommendedRamGB: 4,
    note: "no longer offered",
    retired: true,
  },
  {
    id: "Qwen3.5-2B-q4f16_1-MLC",
    label: "Qwen3.5 2B",
    downloadMB: 1030,
    vramMB: 2437,
    contextWindow: 8192,
    maxContextWindow: 262144,
    fallbackContextWindow: 4096,
    license: "Apache-2.0",
    recommendedRamGB: 12,
    note: "no longer offered",
    supportsThinking: true,
    retired: true,
  },
  {
    id: "SmolLM2-1.7B-Instruct-q4f16_1-MLC",
    label: "SmolLM2 1.7B",
    downloadMB: 1000,
    vramMB: 1774,
    contextWindow: 4096,
    maxContextWindow: 8192,
    fallbackContextWindow: 4096,
    license: "Apache-2.0",
    recommendedRamGB: 8,
    note: "no longer offered",
    retired: true,
  },
  {
    id: "Llama-3.2-1B-Instruct-q4f16_1-MLC",
    label: "Llama 3.2 1B",
    downloadMB: 650,
    vramMB: 1007,
    contextWindow: 8192,
    maxContextWindow: 131072,
    fallbackContextWindow: 4096,
    license: "Llama-3.2",
    recommendedRamGB: 4,
    note: "no longer offered",
    retired: true,
  },
];

const COACH_MODELS_URL_STORAGE_KEY = "hipparchia.webEditor.v1.coachModelsUrl";

export function isLocalhostHostname(hostname: string | null | undefined): boolean {
  if (!hostname) return false;
  const h = hostname.trim().toLowerCase();
  return h === "localhost" || h === "127.0.0.1" || h === "::1" || h === "[::1]";
}

export function normalizeHttpBaseUrl(raw: string | null | undefined): string {
  const trimmed = raw?.trim() ?? "";
  if (!trimmed) return "";
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return "";
    }
    return parsed.href.replace(/\/+$/, "");
  } catch {
    return "";
  }
}

export interface SelfHostedUrlResolveOptions {
  readonly search?: string;
  readonly savedOverride?: string | null;
  readonly hostname?: string;
  readonly defaultBaseUrl?: string;
}

/**
 * Resolves the active base URL for self-hosted WebLLM models.
 *
 * Outside localhost, this always returns `SELF_HOSTED_WEBLLM_BASE_URL` (or
 * `defaultBaseUrl` in tests). On localhost only, `?coach_models_url=<url>` or
 * `localStorage["hipparchia.webEditor.v1.coachModelsUrl"]` can override it for
 * local testing.
 */
export function resolveSelfHostedWebLlmBaseUrl(opts?: SelfHostedUrlResolveOptions): string {
  const fallback = normalizeHttpBaseUrl(opts?.defaultBaseUrl ?? SELF_HOSTED_WEBLLM_BASE_URL);
  const hostname =
    opts?.hostname !== undefined
      ? opts.hostname
      : typeof window !== "undefined" && window.location
        ? window.location.hostname
        : "";
  if (!isLocalhostHostname(hostname)) {
    return fallback;
  }

  const search =
    opts?.search !== undefined
      ? opts.search
      : typeof window !== "undefined" && window.location
        ? window.location.search
        : "";
  if (search) {
    try {
      const params = new URLSearchParams(search);
      if (params.has("coach_models_url")) {
        const raw = params.get("coach_models_url")?.trim() ?? "";
        const lower = raw.toLowerCase();
        if (!raw || lower === "off" || lower === "none" || lower === "clear") {
          return "";
        }
        const normalized = normalizeHttpBaseUrl(raw);
        if (normalized) return normalized;
      }
    } catch {
      // Ignore malformed query string.
    }
  }

  let saved = opts?.savedOverride;
  if (saved === undefined && typeof window !== "undefined") {
    try {
      saved = window.localStorage.getItem(COACH_MODELS_URL_STORAGE_KEY);
    } catch {
      saved = null;
    }
  }
  const normalizedSaved = normalizeHttpBaseUrl(saved);
  if (normalizedSaved) {
    return normalizedSaved;
  }
  return fallback;
}

function joinBaseAndPath(baseUrl: string, pathOrUrl: string): string {
  const trimmed = pathOrUrl.trim();
  if (!trimmed) return "";
  if (/^https?:\/\//i.test(trimmed)) {
    return normalizeHttpBaseUrl(trimmed);
  }
  const base = normalizeHttpBaseUrl(baseUrl);
  if (!base) return "";
  const rel = trimmed.replace(/^\/+/, "");
  return `${base}/${rel}`;
}

export function resolveCustomModelUrls(
  model: CoachWebModel,
  baseUrl?: string,
): { modelUrl: string; modelLibUrl: string } | null {
  if (!model.custom) return null;
  const effectiveBase = baseUrl !== undefined ? baseUrl : resolveSelfHostedWebLlmBaseUrl();
  const modelUrl = joinBaseAndPath(effectiveBase, model.custom.modelPath);
  const modelLibUrl = joinBaseAndPath(effectiveBase, model.custom.modelLibPath);
  if (!modelUrl || !modelLibUrl) return null;
  return { modelUrl, modelLibUrl };
}

export function isCoachModelAvailable(model: CoachWebModel, baseUrl?: string): boolean {
  if (!model.custom) return true;
  return resolveCustomModelUrls(model, baseUrl) !== null;
}

export function getAvailableCoachModels(baseUrl?: string): ReadonlyArray<CoachWebModel> {
  const effectiveBase = baseUrl !== undefined ? baseUrl : resolveSelfHostedWebLlmBaseUrl();
  return COACH_WEB_MODELS.filter((m) => isCoachModelAvailable(m, effectiveBase));
}

function getBrowserDeviceMemoryGB(): number | undefined {
  if (
    typeof navigator !== "undefined" &&
    typeof (navigator as Navigator & { deviceMemory?: number }).deviceMemory === "number"
  ) {
    return (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  }
  return undefined;
}

export function defaultCoachModel(
  baseUrl?: string,
  deviceMemoryGB?: number,
): CoachWebModel {
  const available = getAvailableCoachModels(baseUrl);
  const reportedRam =
    deviceMemoryGB !== undefined ? deviceMemoryGB : getBrowserDeviceMemoryGB();
  if (reportedRam !== undefined && reportedRam > 0 && reportedRam <= 8) {
    const lighter = available.find((m) => m.note === "lighter");
    if (lighter) return lighter;
  }
  return available.find((m) => m.isDefault) ?? available[0] ?? COACH_WEB_MODELS[0];
}

export function findCoachModel(
  id: string | null | undefined,
  baseUrl?: string,
): CoachWebModel {
  const available = getAvailableCoachModels(baseUrl);
  if (!id) return defaultCoachModel(baseUrl);
  return (
    available.find((m) => m.id === id) ??
    RETIRED_COACH_WEB_MODELS.find((m) => m.id === id) ??
    defaultCoachModel(baseUrl)
  );
}

/**
 * Resolves the initial web model from saved state:
 * - Offered models are preserved.
 * - Previously downloaded retired models are preserved when the user already
 *   opted in so existing setups keep working until they switch or click [REMOVE].
 * - Fresh setups (not opted in, or no saved model) use the active default
 *   (preferring the lighter model on <=8 GB RAM devices).
 */
export function resolveInitialCoachModel(
  savedId: string | null | undefined,
  optedIn: boolean,
  baseUrl?: string,
  deviceMemoryGB?: number,
): CoachWebModel {
  if (savedId) {
    const offered = getAvailableCoachModels(baseUrl).find((m) => m.id === savedId);
    if (offered) return offered;
    if (optedIn) {
      const retired = RETIRED_COACH_WEB_MODELS.find((m) => m.id === savedId);
      if (retired) return retired;
    }
  }
  return defaultCoachModel(baseUrl, deviceMemoryGB);
}

/**
 * Picks the context window to request from WebLLM for `model` on the current
 * device, falling back to `fallbackContextWindow` on low-RAM devices.
 */
export function resolveTargetContextWindow(
  model: CoachWebModel,
  deviceMemoryGB?: number,
): number {
  const reportedRam =
    deviceMemoryGB !== undefined ? deviceMemoryGB : getBrowserDeviceMemoryGB();
  const clampedTarget = Math.min(model.contextWindow, model.maxContextWindow);
  if (
    reportedRam !== undefined &&
    reportedRam > 0 &&
    reportedRam < model.recommendedRamGB &&
    clampedTarget > model.fallbackContextWindow
  ) {
    return model.fallbackContextWindow;
  }
  return Math.max(model.fallbackContextWindow, clampedTarget);
}

export type AiPolicy = "allowed" | "off";

/**
 * Resolves teacher/instructor switch from URL query (`?ai=off`) and saved
 * preference (`ai=off`). When `"off"`, the Coach UI is hidden completely while
 * static API/WGSL autocomplete stays active.
 */
export function parseAiPolicy(search: string, savedPolicy: string | null): AiPolicy {
  try {
    const params = new URLSearchParams(search);
    const param = params.get("ai")?.trim().toLowerCase();
    if (param === "off" || param === "0" || param === "false" || param === "disabled") {
      return "off";
    }
  } catch {
    // Ignore malformed query string.
  }
  const saved = savedPolicy?.trim().toLowerCase();
  if (saved === "off" || saved === "0" || saved === "false" || saved === "disabled") {
    return "off";
  }
  return "allowed";
}

export interface StorageCheckResult {
  supported: boolean;
  usageBytes: number;
  quotaBytes: number;
  freeBytes: number;
  sufficientForModel: boolean;
  summaryText: string;
}

export function formatSizeMB(mb: number): string {
  if (mb >= 1000) {
    return `${(mb / 1024).toFixed(2)} GB`;
  }
  return `${Math.round(mb)} MB`;
}

export function formatBytesCompact(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }
  return `${Math.round(bytes / (1024 * 1024))} MB`;
}

export async function checkStorageForModel(model: CoachWebModel): Promise<StorageCheckResult> {
  const neededBytes = model.downloadMB * 1024 * 1024 * 1.15;
  if (
    typeof navigator === "undefined" ||
    !navigator.storage ||
    typeof navigator.storage.estimate !== "function"
  ) {
    return {
      supported: false,
      usageBytes: 0,
      quotaBytes: 0,
      freeBytes: 0,
      sufficientForModel: true,
      summaryText: "Browser storage estimate unavailable.",
    };
  }
  try {
    const est = await navigator.storage.estimate();
    const usage = est.usage ?? 0;
    const quota = est.quota ?? 0;
    const free = Math.max(0, quota - usage);
    const sufficient = quota === 0 || free >= neededBytes;
    const summaryText =
      quota > 0
        ? `Storage: ${formatBytesCompact(free)} free (${formatBytesCompact(usage)} used / ${formatBytesCompact(quota)} quota)`
        : "Browser storage quota reported as unknown.";
    return {
      supported: true,
      usageBytes: usage,
      quotaBytes: quota,
      freeBytes: free,
      sufficientForModel: sufficient,
      summaryText,
    };
  } catch {
    return {
      supported: false,
      usageBytes: 0,
      quotaBytes: 0,
      freeBytes: 0,
      sufficientForModel: true,
      summaryText: "Could not read browser storage estimate.",
    };
  }
}

/**
 * Feature-detects WebGPU availability (`navigator.gpu.requestAdapter()`).
 * Returns `false` cleanly when WebGPU is absent or blocked.
 */
export async function detectWebGpuSupport(): Promise<boolean> {
  if (typeof navigator === "undefined") return false;
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    return false;
  }
  try {
    const adapter = await gpu.requestAdapter();
    return adapter !== null && adapter !== undefined;
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------------------
// BM25 reference retrieval & prompt assembly (mirrors desktop coach.rs)
// ---------------------------------------------------------------------------

const STOPWORDS = new Set([
  "the", "and", "for", "with", "that", "this", "from", "into", "your", "have",
  "are", "not", "but", "you", "can", "use", "how", "why", "what", "does",
  "when", "found", "expected", "error", "warning", "help", "note", "line",
  "src", "rs",
  "is", "to", "in", "of", "on", "or", "as", "at", "by", "be", "do", "if",
  "it", "my", "so", "an", "we", "me", "us", "up", "am", "was", "has", "had",
  "its",
]);

function splitCamelCase(word: string): string[] {
  const parts: string[] = [];
  let cur = "";
  let prevLower = false;
  for (let i = 0; i < word.length; i++) {
    const ch = word[i];
    const isUpper = ch >= "A" && ch <= "Z";
    const isLower = ch >= "a" && ch <= "z";
    if (isUpper && prevLower && cur.length > 0) {
      parts.push(cur);
      cur = "";
    }
    prevLower = isLower;
    cur += ch;
  }
  if (cur.length > 0) parts.push(cur);
  return parts;
}

function isAllDigits(word: string): boolean {
  if (word.length === 0) return false;
  for (let i = 0; i < word.length; i++) {
    const c = word.charCodeAt(i);
    if (c < 48 || c > 57) return false;
  }
  return true;
}

function lightQueryStems(tok: string): string[] {
  const out: string[] = [];
  if (tok.length > 5 && tok.endsWith("ing")) {
    const base = tok.slice(0, -3);
    out.push(base, `${base}e`);
    if (base.length >= 3 && base[base.length - 1] === base[base.length - 2]) {
      out.push(base.slice(0, -1));
    }
  } else if (tok.length > 4 && tok.endsWith("ed")) {
    const base = tok.slice(0, -2);
    out.push(base, `${base}e`);
  } else if (tok.length > 5 && tok.endsWith("s") && !tok.endsWith("ss")) {
    out.push(tok.slice(0, -1));
  }
  return out;
}

export function tokenizeBm25(text: string): string[] {
  const tokens: string[] = [];
  const matches = text.match(/[A-Za-z0-9_]+/g);
  if (!matches) return tokens;

  for (const word of matches) {
    if (isAllDigits(word)) continue;
    const lower = word.toLowerCase();
    if (lower.length >= 2 && !STOPWORDS.has(lower)) {
      tokens.push(lower);
    }
    if (lower.includes("_")) {
      for (const part of lower.split("_")) {
        if (part.length >= 2 && !isAllDigits(part) && !STOPWORDS.has(part)) {
          tokens.push(part);
        }
      }
    }
    const camel = splitCamelCase(word);
    if (camel.length > 1) {
      const snake = camel.map((part) => part.toLowerCase()).join("_");
      if (snake.length >= 2 && !STOPWORDS.has(snake) && snake !== lower) {
        tokens.push(snake);
      }
      for (const part of camel) {
        const p = part.toLowerCase();
        if (p.length >= 2 && !isAllDigits(p) && !STOPWORDS.has(p) && p !== lower) {
          tokens.push(p);
        }
      }
    }
  }
  return tokens;
}

interface Bm25Index {
  docTfs: Array<Map<string, number>>;
  docLens: number[];
  df: Map<string, number>;
  avgDl: number;
}

let cachedBm25Index: Bm25Index | null = null;

function getBm25Index(): Bm25Index {
  if (cachedBm25Index) return cachedBm25Index;
  const docTfs: Array<Map<string, number>> = [];
  const docLens: number[] = [];
  const df = new Map<string, number>();

  for (const doc of COACH_REFERENCE_DOCS) {
    const tf = new Map<string, number>();
    let totalLen = 0;

    const addField = (text: string, weight: number): void => {
      for (const tok of tokenizeBm25(text)) {
        tf.set(tok, (tf.get(tok) ?? 0) + weight);
        totalLen += weight;
      }
    };

    const exactTitle = doc.title.replace(/!$/, "").toLowerCase();
    const exactSlug = doc.slug.toLowerCase();
    if (exactTitle.length >= 2) {
      tf.set(exactTitle, (tf.get(exactTitle) ?? 0) + 5);
      totalLen += 5;
    }
    if (exactSlug.length >= 2) {
      tf.set(exactSlug, (tf.get(exactSlug) ?? 0) + 5);
      totalLen += 5;
    }
    addField(doc.title, 1);
    addField(doc.slug, 1);
    addField(doc.category, 2);
    addField(doc.arguments, 2);
    addField(doc.description, 1);
    addField(doc.body, 1);

    for (const term of tf.keys()) {
      df.set(term, (df.get(term) ?? 0) + 1);
    }
    docTfs.push(tf);
    docLens.push(Math.max(1, totalLen));
  }

  const avgDl =
    docLens.length > 0 ? docLens.reduce((a, b) => a + b, 0) / docLens.length : 1;
  cachedBm25Index = { docTfs, docLens, df, avgDl };
  return cachedBm25Index;
}

export function retrieveReferenceDocs(
  query: string,
  topK = 3,
  priorityIdents?: ReadonlySet<string>,
): CoachRefDoc[] {
  if (topK <= 0 || COACH_REFERENCE_DOCS.length === 0) return [];

  let expanded = query;
  const lower = query.toLowerCase();
  const extraPriority = new Set<string>(priorityIdents ?? []);
  if (lower.includes("e0601") || lower.includes("main` function not found")) {
    expanded += " sketch entry point";
    extraPriority.add("sketch");
  }
  if (lower.includes("wgsl") || lower.includes("fn shade") || lower.includes("shader")) {
    expanded += " uniform";
    if (lower.includes("wgsl") || lower.includes("contract") || lower.includes("binding")) {
      expanded += " wgsl_contract";
    }
    if (
      !lower.includes("render_shader") &&
      !lower.includes("rendershader") &&
      !lower.includes("compute_shader") &&
      !lower.includes("computeshader")
    ) {
      expanded += " shaders pixel_shader draw_shader";
      extraPriority.add("pixel_shader");
    }
  }
  if (
    lower.includes("render_shader") ||
    lower.includes("rendershader") ||
    lower.includes("fn vertex") ||
    lower.includes("fn fragment") ||
    lower.includes("varyings") ||
    lower.includes("draw_points") ||
    lower.includes("draw_lines") ||
    lower.includes("draw_triangles") ||
    lower.includes("draw_quads") ||
    lower.includes("clear_depth") ||
    lower.includes("clip space") ||
    lower.includes("clip-space") ||
    lower.includes("depth buffer")
  ) {
    expanded += " render_shader draw_triangles draw_quads clear_depth";
    extraPriority.add("render_shader");
  }
  if (
    lower.includes("compute_shader") ||
    lower.includes("computeshader") ||
    lower.includes("fn main(id") ||
    lower.includes("dispatch") ||
    lower.includes("storage buffer") ||
    lower.includes("buffer::")
  ) {
    expanded += " compute_shader buffer dispatch";
    extraPriority.add("compute_shader");
    extraPriority.add("buffer");
  }
  if (
    lower.includes("texture") ||
    lower.includes("tex_sample") ||
    lower.includes("tex_load") ||
    lower.includes("canvas_to_texture") ||
    lower.includes("texture_to_canvas") ||
    lower.includes("write_")
  ) {
    expanded += " texture canvas_to_texture texture_to_canvas";
    extraPriority.add("texture");
  }

  const rawQueryTokens = tokenizeBm25(expanded);
  if (rawQueryTokens.length === 0) return [];

  const { docTfs, docLens, df, avgDl } = getBm25Index();
  const queryCounts = new Map<string, number>();
  const queryTokens: string[] = [];
  const pushQueryTok = (tok: string): void => {
    const count = queryCounts.get(tok) ?? 0;
    if (count < 2) {
      queryCounts.set(tok, count + 1);
      queryTokens.push(tok);
    }
  };
  for (const tok of rawQueryTokens) {
    pushQueryTok(tok);
    if (!df.has(tok)) {
      for (const stem of lightQueryStems(tok)) {
        if (df.has(stem) && !STOPWORDS.has(stem)) {
          pushQueryTok(stem);
        }
      }
    }
  }

  const nDocs = COACH_REFERENCE_DOCS.length;
  const k1 = 1.5;
  const b = 0.75;
  const uniqueQuery = new Set(queryTokens);

  const scored: Array<{ score: number; idx: number }> = [];
  for (let idx = 0; idx < nDocs; idx++) {
    const tfMap = docTfs[idx];
    const dl = docLens[idx];
    let score = 0;

    for (const term of queryTokens) {
      const tf = tfMap.get(term);
      if (!tf) continue;
      const nQi = df.get(term) ?? 0;
      const idf = Math.log((nDocs - nQi + 0.5) / (nQi + 0.5) + 1.0);
      const denom = tf + k1 * (1.0 - b + b * (dl / avgDl));
      score += (idf * (tf * (k1 + 1.0))) / denom;
    }

    const doc = COACH_REFERENCE_DOCS[idx];
    const cleanTitle = doc.title.replace(/!$/, "").toLowerCase();
    const slugLower = doc.slug.toLowerCase();
    if (uniqueQuery.has(cleanTitle) || uniqueQuery.has(slugLower)) {
      score += 6.0;
    }
    if (extraPriority.has(cleanTitle) || extraPriority.has(slugLower)) {
      score += 10.0;
    }

    if (score > 0) {
      scored.push({ score, idx });
    }
  }

  scored.sort((a, bItem) => bItem.score - a.score || a.idx - bItem.idx);
  return scored.slice(0, topK).map((s) => COACH_REFERENCE_DOCS[s.idx]);
}

export function modeSystemInstruction(
  mode: CoachMode,
  hasErrors = true,
  hasQuestion = false,
): string {
  if (mode === "hint") {
    if (hasErrors) {
      return "Mode: HINT. Give one short hint so they can fix it themselves: say what is wrong, where to look, and name the right Hipparchia function, enum variant, or Rust term inline (for example `sketch!`, `add_thing`, or `RectMode::Center`), in 1-3 sentences. Cover every error in the diagnostics. Do not write the fixed line or a code block. End with the reference link for the function involved from the Hipparchia Reference pages below.";
    }
    if (!hasQuestion) {
      return "Mode: HINT. The sketch works, so do not invent bugs. Say that it works in one sentence, then suggest one small, optional thing they could try next with this sketch (an experiment, not a fix), ending with its reference link from the Hipparchia Reference pages below.";
    }
    return "Mode: HINT. The sketch compiles with no errors, so do not invent compiler bugs. Give one short hint (1-3 sentences) answering their question and naming the right Hipparchia function or Rust idea inline so they can make the change themselves. Do not write a code block. End with the relevant reference link from the Hipparchia Reference pages below.";
  }
  if (mode === "explain") {
    if (hasErrors) {
      return "Mode: EXPLAIN. Explain what the error(s) mean and why they happen, in 2-4 short sentences of plain prose. Name the exact Hipparchia function, enum variant, or Rust term inline (like `circle`, `f32`, or `&mut self`) and explain it in plain words. No code blocks. End with the reference link for the function involved from the Hipparchia Reference pages below.";
    }
    if (!hasQuestion) {
      return "Mode: EXPLAIN. The sketch works, so do not invent bugs. Explain how it works in up to 5 short sentences of plain prose: what `setup()` prepares, what `draw()` does each frame, and what makes it move or change. No code blocks.";
    }
    return "Mode: EXPLAIN. The sketch compiles with no errors, so do not invent compiler bugs. Answer their question in 2-4 short sentences of plain prose, naming the relevant Hipparchia function or concept inline and explaining it in plain words. No code blocks. End with the relevant reference link from the Hipparchia Reference pages below.";
  }
  if (mode === "code") {
    if (hasErrors) {
      return "Mode: CODE. Fix every error with the smallest possible change. Reply with one sentence saying what you changed and why, then one ```rust code block containing only the changed line(s), exactly as they should appear in the sketch (if multiple lines change, show the smallest block or function that contains all the changes). Say nothing after the closing ```.";
    }
    if (!hasQuestion) {
      return "Mode: CODE. The sketch works, so there is nothing to fix. Reply with only: Nothing to fix - the sketch compiles and runs.";
    }
    return "Mode: CODE. The sketch compiles with no errors. Make the change or fix their question asks for: reply with one sentence saying what you changed and why, then one ```rust code block containing only the changed line(s) or updated function (combine all changes into that one code block), and say nothing after the closing ```.";
  }
  return "Mode: ASK. Answer their question about the sketch directly. Trust their description of what they see on the canvas. If they are not reporting a problem, do not look for one and say plainly that nothing needs fixing. Show code only when they ask for it or it is clearly the best answer, and keep it to the lines that matter. Add a reference link from the Hipparchia Reference pages below when it helps.";
}

export function modeExampleReply(
  mode: CoachMode,
  hasErrors = true,
  hasQuestion = false,
): string {
  if (mode === "hint") {
    if (hasErrors) {
      return "Example reply (for a different error):\nOn line 32, `circle()` expects decimal numbers (`f32`) like `40.0`, while `40` is a whole number. Change the whole-number arguments to decimals.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/circle/";
    }
    if (!hasQuestion) {
      return "Example reply:\nYour sketch compiles and runs with no errors. As an optional experiment, you could try adding an outline with `stroke()` to see how it changes the look.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/stroke/";
    }
    return "Example reply (for a different question):\nLook at `fill()` on line 12: Hipparchia uses a single gray level (`0` to `127`) instead of RGB. Try passing one whole number like `100`.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/fill/";
  }
  if (mode === "explain") {
    if (hasErrors) {
      return "Example reply (for a different error):\nRust treats whole numbers like `40` and decimal numbers (`f32`) like `40.0` as different kinds of values. Processing accepts whole numbers here, but Rust asks you to write a decimal point when `circle()` expects a decimal number. Adding `.0` tells Rust you mean a decimal value.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/circle/";
    }
    if (!hasQuestion) {
      return "Example reply:\nYour sketch compiles and runs cleanly. `setup()` runs once at the start to set the canvas size and starting position. Each frame, `draw()` clears the background and draws the circle at its current spot. Updating that position every frame is what makes the circle move.";
    }
    return "Example reply (for a different question):\nIn Hipparchia, `fill()` sets the gray shade for shapes drawn after it, from `0` (black) to `127` (white). Calling `fill()` again later replaces the previous shade for the next shapes.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/fill/";
  }
  if (mode === "code") {
    if (hasErrors) {
      return "Example reply (for a different error):\nChanged `40` to `40.0`, because `circle()` takes decimal numbers (`f32`).\n```rust\ncircle(x, 64.0, 40.0);\n```";
    }
    if (!hasQuestion) {
      return "Example reply:\nNothing to fix - the sketch compiles and runs.";
    }
    return "Example reply (for a different request):\nChanged `40` to `40.0`, because `circle()` takes decimal numbers (`f32`).\n```rust\ncircle(x, 64.0, 40.0);\n```";
  }
  return "Example reply:\nYour sketch is working as intended, so nothing needs fixing. `background(127)` draws the white canvas and `fill(0)` draws the black circle as it moves.";
}

/**
 * Conservative token estimator for Rust/WGSL code + English prompts.
 * Empirical measurements across Gemma 4, Qwen3.5, Qwen3, Qwen2.5, and Ministral
 * show dense Rust/WGSL prompts tokenize as tightly as ~2.40 bytes/token, so
 * `ceil(chars / 2)` (2.0 chars/token) stays safely above real token counts and
 * prevents context-window truncation.
 */
export function estimateTokens(text: string): number {
  if (!text) return 0;
  return Math.ceil(text.length / 2);
}

/**
 * Output tokens reserved for the model's reply per Coach mode.
 */
export function reservedOutputTokens(mode: CoachMode): number {
  switch (mode) {
    case "hint":
      return 384;
    case "explain":
      return 640;
    case "code":
      return 1024;
    case "ask":
      return 512;
  }
}

/**
 * Maximum estimated prompt tokens allowed for a request given `contextWindow`
 * and `mode`, leaving room for the model's reply plus chat-template framing.
 */
export function promptTokenBudget(contextWindow: number, mode: CoachMode): number {
  const ctx = Math.max(512, Math.floor(contextWindow));
  const reserve = Math.min(reservedOutputTokens(mode), Math.floor(ctx / 3));
  const framing = Math.min(CHAT_FRAMING_OVERHEAD_TOKENS, Math.floor(ctx / 8));
  return Math.max(128, ctx - reserve - framing);
}

function maxCharsForTokens(maxTokens: number): number {
  if (maxTokens <= 0) return 0;
  return maxTokens * 2;
}

function truncateToTokenBudget(text: string, maxTokens: number): string {
  if (maxTokens <= 0 || !text) return "";
  if (estimateTokens(text) <= maxTokens) return text;
  const maxChars = maxCharsForTokens(maxTokens);
  if (maxChars <= 4) {
    return text.slice(0, Math.max(0, maxChars));
  }
  const suffix = "...";
  const sliceLimit = Math.max(1, maxChars - suffix.length);
  let cut = text.slice(0, sliceLimit);
  const lastNewline = cut.lastIndexOf("\n");
  if (lastNewline >= Math.floor(sliceLimit * 0.6)) {
    cut = cut.slice(0, lastNewline);
  } else {
    const lastSpace = cut.lastIndexOf(" ");
    if (lastSpace >= Math.floor(sliceLimit * 0.7)) {
      cut = cut.slice(0, lastSpace);
    }
  }
  return `${cut.trimEnd()}${suffix}`;
}

export interface CoachHistoryTurn {
  readonly user: string;
  readonly assistant: string;
}

export interface CoachChatMessage {
  readonly role: "system" | "user" | "assistant";
  readonly content: string;
}

export interface CoachPromptContext {
  mode: CoachMode;
  question: string;
  sketchSource: string;
  diagnostics: ReadonlyArray<CompilerDiagnostic>;
  focusedDiagnostic: CompilerDiagnostic | null;
  contextWindow?: number;
  history?: ReadonlyArray<CoachHistoryTurn>;
}

export interface AssembledPrompt {
  mode: CoachMode;
  systemPrompt: string;
  userPrompt: string;
  historyMessages: ReadonlyArray<CoachChatMessage>;
  retrievedDocs: CoachRefDoc[];
  contextWindow: number;
  promptBudget: number;
  estimatedTokens: number;
  sketchTrimmed: boolean;
  apiCardTrimmed: boolean;
  exampleIncluded: boolean;
}

function formatDiagnosticLine(diag: CompilerDiagnostic, sketchLines?: ReadonlyArray<string>): string {
  const sev = diag.severity.toUpperCase();
  const headline = diag.code ? `[${diag.code}] ${diag.message}` : diag.message;
  const labelPart = diag.label && diag.label !== diag.message ? ` -- ${diag.label}` : "";
  const srcLine = sketchLines?.[Math.max(0, diag.line - 1)]?.trim() ?? "";
  const codePart = srcLine ? ` (code: \`${srcLine}\`)` : "";
  return `[${sev}] line ${diag.line}:${diag.col} ${headline}${labelPart}${codePart}`;
}

function diagnosticQueryText(diag: CompilerDiagnostic, sketchLines: string[]): string {
  const parts: string[] = [];
  if (diag.code) parts.push(diag.code);
  parts.push(diag.message);
  if (diag.label) parts.push(diag.label);
  const srcLine = sketchLines[Math.max(0, diag.line - 1)];
  if (srcLine) parts.push(srcLine);
  return parts.join(" ");
}

function collectIdentifiers(text: string, out: Set<string>): void {
  const matches = text.match(/[A-Za-z_][A-Za-z0-9_]*/g);
  if (!matches) return;
  for (const m of matches) {
    const lower = m.toLowerCase();
    if (lower.length >= 2) {
      out.add(lower);
    }
    const camel = splitCamelCase(m);
    if (camel.length > 1) {
      const snake = camel.map((part) => part.toLowerCase()).join("_");
      if (snake.length >= 2) {
        out.add(snake);
      }
      for (const part of camel) {
        const p = part.toLowerCase();
        if (p.length >= 2 && !STOPWORDS.has(p)) {
          out.add(p);
        }
      }
    }
  }
}

function collectPriorityIdentifiers(text: string, out: Set<string>): void {
  const matches = text.match(/[A-Za-z_][A-Za-z0-9_]*/g);
  if (!matches) return;
  for (const m of matches) {
    const lower = m.toLowerCase();
    if (lower.length >= 2 && !STOPWORDS.has(lower)) {
      out.add(lower);
    }
    const camel = splitCamelCase(m);
    if (camel.length > 1) {
      const snake = camel.map((part) => part.toLowerCase()).join("_");
      if (snake.length >= 2 && !STOPWORDS.has(snake)) {
        out.add(snake);
      }
    }
  }
}

function isSignatureLine(line: string): boolean {
  const t = line.trim();
  if (!t || t.startsWith("//")) return false;
  return (
    t.startsWith("use ") ||
    t.startsWith("#[derive") ||
    t.startsWith("struct ") ||
    t.startsWith("pub struct ") ||
    t.startsWith("enum ") ||
    t.startsWith("pub enum ") ||
    t.startsWith("type ") ||
    t.startsWith("pub type ") ||
    t.startsWith("const ") ||
    t.startsWith("pub const ") ||
    t.startsWith("static ") ||
    t.startsWith("impl ") ||
    t.startsWith("fn ") ||
    t.startsWith("pub fn ") ||
    t.startsWith("sketch!(")
  );
}

function renderNumberedLines(
  lines: string[],
  keptIndices: Set<number>,
  numWidth: number,
  header: string,
): string {
  const sorted = Array.from(keptIndices).sort((a, b) => a - b);
  const padGap = " ".repeat(numWidth);
  const out: string[] = [header, "```rust"];
  let prev = -1;
  for (const idx of sorted) {
    if (prev !== -1 && idx > prev + 1) {
      if (idx === prev + 2) {
        const mid = prev + 1;
        out.push(`${String(mid + 1).padStart(numWidth, " ")} | ${lines[mid]}`);
      } else {
        out.push(`${padGap} | // ... (lines ${prev + 2}-${idx} omitted)`);
      }
    } else if (prev === -1 && idx > 0) {
      out.push(`${padGap} | // ... (lines 1-${idx} omitted)`);
    }
    out.push(`${String(idx + 1).padStart(numWidth, " ")} | ${lines[idx]}`);
    prev = idx;
  }
  if (prev !== -1 && prev < lines.length - 1) {
    out.push(`${padGap} | // ... (lines ${prev + 2}-${lines.length} omitted)`);
  }
  out.push("```", "");
  return out.join("\n");
}

function formatSketchWithinBudget(
  sketchLines: string[],
  ctx: CoachPromptContext,
  budgetTokens: number,
): { text: string; trimmed: boolean } {
  const numWidth = Math.max(3, String(sketchLines.length).length);
  const fullHeader = "Current sketch (with 1-based line numbers):";
  const fullLines: string[] = [fullHeader, "```rust"];
  for (let i = 0; i < sketchLines.length; i++) {
    fullLines.push(`${String(i + 1).padStart(numWidth, " ")} | ${sketchLines[i]}`);
  }
  fullLines.push("```", "");
  const fullText = fullLines.join("\n");
  if (estimateTokens(fullText) <= budgetTokens) {
    return { text: fullText, trimmed: false };
  }

  const trimmedHeader =
    "Current sketch (trimmed to fit context; showing error region and signatures, 1-based line numbers):";
  if (budgetTokens <= 24 || sketchLines.length === 0) {
    return { text: truncateToTokenBudget(fullText, budgetTokens), trimmed: true };
  }

  // Collect priority anchors (0-based line numbers) around diagnostics first.
  const anchors: number[] = [];
  const pushAnchor = (line1: number): void => {
    if (line1 < 1 || line1 > sketchLines.length) return;
    const idx = line1 - 1;
    if (!anchors.includes(idx)) anchors.push(idx);
  };
  if (ctx.focusedDiagnostic) {
    pushAnchor(ctx.focusedDiagnostic.line);
  }
  for (const d of ctx.diagnostics.slice(0, 8)) {
    pushAnchor(d.line);
  }

  // If there are no diagnostics, anchor on lines matching question identifiers or draw/setup.
  if (anchors.length === 0) {
    const qIdents = new Set<string>();
    collectIdentifiers(ctx.question, qIdents);
    for (let i = 0; i < sketchLines.length; i++) {
      const lower = sketchLines[i].toLowerCase();
      if (lower.includes("fn draw") || lower.includes("fn setup")) {
        anchors.push(i);
      } else if (qIdents.size > 0) {
        for (const id of qIdents) {
          if (id.length >= 3 && lower.includes(id)) {
            anchors.push(i);
            break;
          }
        }
      }
      if (anchors.length >= 6) break;
    }
    if (anchors.length === 0) {
      anchors.push(0);
    }
  }

  const kept = new Set<number>();
  const tryAdd = (idx: number): boolean => {
    if (idx < 0 || idx >= sketchLines.length) return false;
    if (kept.has(idx)) return true;
    kept.add(idx);
    const candidate = renderNumberedLines(sketchLines, kept, numWidth, trimmedHeader);
    if (estimateTokens(candidate) <= budgetTokens) {
      return true;
    }
    kept.delete(idx);
    return false;
  };

  // Step 1: Error lines themselves and immediate ±2 context around focused/first anchors.
  for (const a of anchors) {
    tryAdd(a);
  }
  for (const a of anchors.slice(0, 3)) {
    for (let delta = 1; delta <= 2; delta++) {
      tryAdd(a - delta);
      tryAdd(a + delta);
    }
  }

  // Step 2: Structural signatures (use, struct, enum, impl, fn, sketch!) so the model knows types & outline.
  for (let i = 0; i < sketchLines.length; i++) {
    if (isSignatureLine(sketchLines[i])) {
      tryAdd(i);
    }
  }

  // Step 3: Expand outward symmetrically around anchor lines until budget is filled.
  let maxRadius = Math.max(sketchLines.length, 1);
  for (let r = 1; r <= maxRadius; r++) {
    let addedAny = false;
    for (const a of anchors) {
      if (a - r >= 0 && !kept.has(a - r) && tryAdd(a - r)) {
        addedAny = true;
      }
      if (a + r < sketchLines.length && !kept.has(a + r) && tryAdd(a + r)) {
        addedAny = true;
      }
    }
    if (!addedAny) {
      // Stop once expansion cannot fit another line near any anchor.
      const anyInRange = anchors.some((a) => a - r >= 0 || a + r < sketchLines.length);
      if (!anyInRange || r > 8) break;
    }
  }

  if (kept.size === 0) {
    // Pathological single huge line: hard-truncate to budget.
    const anchorIdx = anchors[0] ?? 0;
    const singleLine = `${String(anchorIdx + 1).padStart(numWidth, " ")} | ${sketchLines[anchorIdx] ?? ""}`;
    const wrapper = `${trimmedHeader}\n\`\`\`rust\n`;
    const closer = "\n```\n";
    const lineBudget = Math.max(8, budgetTokens - estimateTokens(wrapper) - estimateTokens(closer));
    return {
      text: `${wrapper}${truncateToTokenBudget(singleLine, lineBudget)}${closer}`,
      trimmed: true,
    };
  }

  const rendered = renderNumberedLines(sketchLines, kept, numWidth, trimmedHeader);
  return {
    text: estimateTokens(rendered) <= budgetTokens ? rendered : truncateToTokenBudget(rendered, budgetTokens),
    trimmed: true,
  };
}

const CORE_PRELUDE_SYMBOLS = new Set([
  "size",
  "background",
  "fill",
  "stroke",
  "no_fill",
  "no_stroke",
  "rect",
  "circle",
  "sketch",
]);

const SHADER_HINT_IDENTIFIERS = new Set([
  "pixelshader",
  "pixel_shader",
  "rendershader",
  "render_shader",
  "computeshader",
  "compute_shader",
  "draw_shader",
  "draw_points",
  "draw_points_instanced",
  "draw_lines",
  "draw_lines_instanced",
  "draw_triangles",
  "draw_triangles_instanced",
  "draw_quads",
  "draw_quads_instanced",
  "dispatch",
  "dispatch_2d",
  "dispatch_3d",
  "buffer",
  "buffer_read",
  "set_buffer",
  "texture",
  "texture_read",
  "set_texture",
  "canvas_to_texture",
  "canvas_to_texture_new",
  "texture_to_canvas",
  "clear_depth",
  "shade",
  "vertex",
  "fragment",
  "varyings",
  "wgsl",
  "uniform",
  "uniformvalue",
  "vec2f",
  "vec3f",
  "vec4f",
  "vec2u",
  "vec3u",
  "vec4u",
  "mat2x2f",
  "mat3x3f",
  "mat4x4f",
  "float",
  "float2",
  "float3",
  "float4",
  "matrix2",
  "matrix3",
  "matrix4",
  "tex_sample",
  "tex_load",
  "tex_gray",
  "tex_is_highlight",
  "tex_alpha",
  "tex_size",
  "tex_pixel",
  "canvas",
  "shader",
  "shaders",
]);

function extractEntryIdentifiers(entry: string): string[] {
  const out: string[] = [];
  const matches = entry.match(/[A-Za-z_][A-Za-z0-9_]*/g);
  if (!matches) return out;
  for (const m of matches) {
    const lower = m.toLowerCase();
    if (
      lower !== "fn" &&
      lower !== "const" &&
      lower !== "type" &&
      lower !== "mut" &&
      lower !== "self" &&
      lower !== "impl" &&
      lower !== "f32" &&
      lower !== "u8" &&
      lower !== "u16" &&
      lower !== "u32" &&
      lower !== "u64" &&
      lower !== "i32" &&
      lower !== "bool" &&
      lower !== "usize" &&
      lower !== "str" &&
      lower !== "wgsl" &&
      lower.length >= 2
    ) {
      out.push(lower);
    }
  }
  return out;
}

let cachedRustOnlyApiCard: string | null = null;

/**
 * Returns `COACH_API_CARD` with its `WGSL ...` sections omitted (keeping 100%
 * of the Rust prelude, enums, and methods). Used when neither the sketch,
 * diagnostics, question, nor history mentions shaders so non-shader 8K prompts
 * avoid prefilling ~3.1 KB of unused WGSL helpers.
 */
export function getRustOnlyApiCard(): string {
  if (cachedRustOnlyApiCard !== null) return cachedRustOnlyApiCard;
  const sections = COACH_API_CARD.split("\n\n").filter(
    (sec) => !sec.trimStart().startsWith("WGSL "),
  );
  cachedRustOnlyApiCard = sections.join("\n\n");
  return cachedRustOnlyApiCard;
}

function hasShaderHintIdentifier(idents: ReadonlySet<string>): boolean {
  for (const h of SHADER_HINT_IDENTIFIERS) {
    if (idents.has(h)) {
      return true;
    }
  }
  return false;
}

function buildTrimmedApiCard(
  relevantIdents: Set<string>,
  budgetTokens: number,
): string {
  if (budgetTokens <= 20) return "";
  const lines = COACH_API_CARD.split("\n");
  const headerLines: string[] = [];
  let i = 0;
  while (i < lines.length && lines[i].trim() !== "") {
    headerLines.push(lines[i]);
    i += 1;
  }
  if (headerLines.length > 0) {
    headerLines[0] = "Hipparchia API Card (trimmed to relevant APIs):";
  }

  const mentionsShader = hasShaderHintIdentifier(relevantIdents);

  const outLines: string[] = [];
  let usedTokens = 0;
  const tryPush = (line: string): boolean => {
    const cost = estimateTokens(outLines.length === 0 ? line : `\n${line}`);
    if (usedTokens + cost > budgetTokens) return false;
    outLines.push(line);
    usedTokens += cost;
    return true;
  };

  for (const hl of headerLines) {
    if (!tryPush(hl)) {
      return outLines.length > 0 ? outLines.join("\n") : truncateToTokenBudget(hl, budgetTokens);
    }
  }

  // Parse remaining sections and collect relevant entries.
  const matchedSections: Array<{ title: string; entries: string[] }> = [];
  const fallbackPrelude: string[] = [];
  let currentSection = "";
  let currentEntries: string[] = [];

  const flushSection = (): void => {
    if (currentSection && currentEntries.length > 0) {
      matchedSections.push({ title: currentSection, entries: currentEntries });
    }
    currentEntries = [];
  };

  for (; i < lines.length; i++) {
    const line = lines[i];
    if (!line.trim()) continue;
    if (!line.startsWith("- ")) {
      flushSection();
      currentSection = line;
      continue;
    }

    const isWgslSection = currentSection.startsWith("WGSL ");
    if (isWgslSection && !mentionsShader) {
      continue;
    }

    // Semicolon-separated grouped lines (Methods & WGSL helpers)
    if (line.includes("; ") && line.includes(": ")) {
      const colonIdx = line.indexOf(": ");
      const prefix = line.slice(0, colonIdx + 2);
      const ownerPart = line.slice(2, colonIdx).trim().toLowerCase();
      const items = line.slice(colonIdx + 2).split("; ");
      const keptItems = items.filter((item) => {
        const nameMatch = item.match(/^([A-Za-z_][A-Za-z0-9_]*)/);
        const primary = nameMatch ? nameMatch[1].toLowerCase() : "";
        return primary.length >= 2 && relevantIdents.has(primary);
      });
      if (keptItems.length > 0) {
        currentEntries.push(`${prefix}${keptItems.join("; ")}`);
      } else if (!isWgslSection && relevantIdents.has(ownerPart)) {
        currentEntries.push(line);
      }
      continue;
    }

    if (isWgslSection) {
      // WGSL uniforms line: keep when shader is mentioned.
      currentEntries.push(line);
      continue;
    }

    // Single entry line (prelude or enum)
    const idents = extractEntryIdentifiers(line);
    const matched = idents.some((id) => relevantIdents.has(id));
    if (matched) {
      currentEntries.push(line);
    } else if (
      currentSection.startsWith("Rust prelude") &&
      idents.some((id) => CORE_PRELUDE_SYMBOLS.has(id))
    ) {
      fallbackPrelude.push(line);
    }
  }
  flushSection();

  for (const sec of matchedSections) {
    if (!tryPush("") || !tryPush(sec.title)) break;
    for (const entry of sec.entries) {
      if (!tryPush(entry)) break;
    }
  }

  // If space remains and very few prelude entries matched, include core essentials.
  if (fallbackPrelude.length > 0 && usedTokens + 32 < budgetTokens) {
    const alreadyHasPrelude = matchedSections.some((s) => s.title.startsWith("Rust prelude"));
    if (!alreadyHasPrelude) {
      if (tryPush("") && tryPush("Rust prelude (core):")) {
        for (const entry of fallbackPrelude) {
          if (!tryPush(entry)) break;
        }
      }
    } else {
      for (const entry of fallbackPrelude) {
        if (!tryPush(entry)) break;
      }
    }
  }

  return outLines.join("\n");
}

function closeUnclosedFence(text: string): string {
  let inFence = false;
  for (const line of text.split("\n")) {
    if (line.trimStart().startsWith("```")) {
      inFence = !inFence;
    }
  }
  return inFence ? `${text}\n\`\`\`` : text;
}

function formatRefDocFull(doc: CoachRefDoc): string {
  const parts: string[] = [`\n### ${doc.title} [${doc.category}] (${doc.url})\n${doc.description}`];
  if (doc.arguments) {
    parts.push(`Arguments: ${doc.arguments}`);
  }
  if (doc.body) {
    parts.push(closeUnclosedFence(doc.body));
  }
  return parts.join("\n");
}

function formatRefDocCompact(doc: CoachRefDoc, maxTokens: number): string {
  const header = `\n### ${doc.title} [${doc.category}] (${doc.url})\n${doc.description}`;
  const withArgs = doc.arguments ? `${header}\nArguments: ${doc.arguments}` : header;
  if (estimateTokens(withArgs) <= maxTokens) {
    if (doc.body) {
      const bodyBudget = maxTokens - estimateTokens(withArgs) - 8;
      if (bodyBudget >= 24) {
        const excerpt = closeUnclosedFence(truncateToTokenBudget(doc.body, bodyBudget));
        if (excerpt && estimateTokens(`${withArgs}\n${excerpt}`) <= maxTokens) {
          return `${withArgs}\n${excerpt}`;
        }
      }
    }
    return withArgs;
  }
  if (estimateTokens(header) <= maxTokens) {
    return header;
  }
  return truncateToTokenBudget(header, maxTokens);
}

export function assembleCoachPrompt(ctx: CoachPromptContext): AssembledPrompt {
  const contextWindow = Math.max(
    512,
    Math.floor(ctx.contextWindow ?? DEFAULT_COACH_CONTEXT_WINDOW),
  );
  const budget = promptTokenBudget(contextWindow, ctx.mode);
  const sketchLines = ctx.sketchSource.split("\n");

  const queryParts: string[] = [];
  const diagPriorityIdents = new Set<string>();
  if (ctx.question.trim()) {
    queryParts.push(ctx.question.trim());
  }
  const queryDiags: CompilerDiagnostic[] = [];
  const sameDiag = (a: CompilerDiagnostic, b: CompilerDiagnostic): boolean =>
    a.line === b.line &&
    a.col === b.col &&
    a.code === b.code &&
    a.message === b.message &&
    a.label === b.label;
  if (ctx.focusedDiagnostic) {
    queryDiags.push(ctx.focusedDiagnostic);
  }
  for (const d of ctx.diagnostics.slice(0, 4)) {
    if (!queryDiags.some((existing) => sameDiag(existing, d))) {
      queryDiags.push(d);
    }
  }
  for (const d of queryDiags) {
    queryParts.push(diagnosticQueryText(d, sketchLines));
    collectPriorityIdentifiers(d.message, diagPriorityIdents);
    if (d.label) {
      collectPriorityIdentifiers(d.label, diagPriorityIdents);
    }
    const srcLine = sketchLines[Math.max(0, d.line - 1)];
    if (srcLine) {
      collectPriorityIdentifiers(srcLine, diagPriorityIdents);
    }
  }
  const query = queryParts.join("\n").trim() || ctx.sketchSource;
  let candidateDocs = retrieveReferenceDocs(query, 3, diagPriorityIdents);
  if (candidateDocs.length === 0 && ctx.sketchSource.trim()) {
    candidateDocs = retrieveReferenceDocs(ctx.sketchSource, 3);
  }

  const hasErrors =
    ctx.focusedDiagnostic !== null ||
    ctx.diagnostics.some((d) => d.severity === "error");
  const trimmedQ = ctx.question.trim();
  const hasQuestion = trimmedQ.length > 0;

  const errorLines: number[] = [];
  if (ctx.focusedDiagnostic && ctx.focusedDiagnostic.line > 0) {
    errorLines.push(ctx.focusedDiagnostic.line);
  }
  for (const d of ctx.diagnostics) {
    if (d.severity === "error" && d.line > 0 && !errorLines.includes(d.line)) {
      errorLines.push(d.line);
      if (errorLines.length >= 6) break;
    }
  }

  // Priority 1: System + mode instructions + situational task line
  const sysCore = `${COACH_SHARED_INTRO}\n${modeSystemInstruction(ctx.mode, hasErrors, hasQuestion)}`;
  const modeExample = modeExampleReply(ctx.mode, hasErrors, hasQuestion);

  const rawFooter = hasQuestion
    ? `Question: ${trimmedQ}`
    : hasErrors
      ? errorLines.length === 1
        ? `There is an error on line ${errorLines[0]}.`
        : errorLines.length > 1
          ? `There are errors on lines ${errorLines.join(", ")}.`
          : "There is an error in the sketch."
      : "The sketch compiles and runs with no errors.";
  const maxFooterTokens = Math.max(48, Math.min(384, Math.floor(budget / 4)));
  const userFooter = truncateToTokenBudget(rawFooter, maxFooterTokens);

  let remaining = Math.max(
    0,
    budget - estimateTokens(sysCore) - estimateTokens(userFooter) - 4,
  );

  // Priority 2: Diagnostics or explicit clean-build status
  const diagParts: string[] = [];
  if (ctx.focusedDiagnostic === null && ctx.diagnostics.length === 0 && remaining > 16) {
    const cleanStatus =
      "Sketch status: The sketch compiles and runs with no errors or warnings.\n\n";
    const cost = estimateTokens(cleanStatus);
    if (cost <= remaining) {
      diagParts.push(cleanStatus);
      remaining -= cost;
    }
  } else if (ctx.focusedDiagnostic === null && !hasErrors && remaining > 16) {
    const warnStatus =
      "Sketch status: The sketch compiles and runs with no errors (only warnings below).\n";
    const cost = estimateTokens(warnStatus);
    if (cost <= remaining) {
      diagParts.push(warnStatus);
      remaining -= cost;
    }
  }
  if (ctx.focusedDiagnostic && remaining > 16) {
    const focusedCap = Math.min(remaining, Math.max(96, Math.floor(remaining / 2)));
    const focusedBlock = truncateToTokenBudget(
      `Focused diagnostic:\n${formatDiagnosticLine(ctx.focusedDiagnostic, sketchLines)}\n\n`,
      focusedCap,
    );
    const cost = estimateTokens(focusedBlock);
    if (cost <= remaining) {
      diagParts.push(focusedBlock);
      remaining -= cost;
    }
  }
  if (ctx.diagnostics.length > 0 && remaining > 24) {
    const diagHeader = "Current compiler/shader diagnostics:\n";
    let diagBlock = diagHeader;
    let added = 0;
    const diagMaxTokens = Math.min(remaining, Math.max(128, Math.floor(budget * 0.35)));
    for (const d of ctx.diagnostics.slice(0, 8)) {
      const line = `- ${formatDiagnosticLine(d, sketchLines)}\n`;
      const next = `${diagBlock}${line}`;
      if (estimateTokens(`${next}\n`) <= diagMaxTokens) {
        diagBlock = next;
        added += 1;
      } else if (added === 0) {
        const clipped = truncateToTokenBudget(
          line,
          Math.max(16, diagMaxTokens - estimateTokens(diagHeader) - 2),
        );
        if (clipped) {
          diagBlock = `${diagBlock}${clipped}\n`;
          added += 1;
        }
        break;
      } else {
        break;
      }
    }
    if (added > 0) {
      diagBlock += "\n";
      const cost = estimateTokens(diagBlock);
      if (cost <= remaining) {
        diagParts.push(diagBlock);
        remaining -= cost;
      }
    }
  }
  const diagnosticsText = diagParts.join("");

  // Priority 3: Optional mode example — dropped BEFORE trimming/dropping the sketch if tight.
  const fullSketchCandidateTokens = estimateTokens(ctx.sketchSource) + sketchLines.length * 3 + 24;
  let sysBase = sysCore;
  let exampleIncluded = false;
  if (modeExample) {
    const exampleBlock = `\n\n${modeExample}`;
    const exampleCost = estimateTokens(exampleBlock);
    if (fullSketchCandidateTokens + exampleCost + 120 <= remaining) {
      sysBase = `${sysCore}${exampleBlock}`;
      remaining = Math.max(0, remaining - exampleCost);
      exampleIncluded = true;
    }
  }

  // Priority 4: The sketch (full if it fits, else error region + signatures)
  // When the sketch itself does not fit and must be trimmed anyway, leave a small
  // slice for the trimmed API card and at least one reference doc.
  let sketchBudget = remaining;
  if (fullSketchCandidateTokens > remaining && remaining > 260) {
    const apiReserve =
      remaining > 400
        ? Math.min(560, Math.floor(remaining * 0.25))
        : Math.min(320, Math.floor(remaining * 0.2));
    sketchBudget = Math.max(128, remaining - apiReserve);
  }
  const sketchResult = formatSketchWithinBudget(sketchLines, ctx, sketchBudget);
  const sketchTokens = estimateTokens(sketchResult.text);
  remaining = Math.max(0, remaining - sketchTokens);

  // Priority 4: Recent conversation history (newest kept, oldest dropped first)
  const HISTORY_MSG_OVERHEAD = 6;
  const historyMessages: CoachChatMessage[] = [];
  if (ctx.history && ctx.history.length > 0 && remaining > 40) {
    const apiReserve =
      remaining > 500
        ? Math.min(480, Math.floor(remaining / 3))
        : remaining > 300
          ? Math.min(240, Math.floor(remaining * 0.25))
          : 0;
    const historyBudget = Math.min(
      Math.max(0, remaining - apiReserve),
      Math.max(64, Math.floor(budget * 0.3)),
    );
    const keptPairs: Array<[CoachChatMessage, CoachChatMessage]> = [];
    let usedHistoryTokens = 0;

    for (let idx = ctx.history.length - 1; idx >= 0; idx--) {
      const turn = ctx.history[idx];
      const u = turn.user.trim();
      const a = splitThinkingOutput(turn.assistant, false).answer.trim();
      if (!u && !a) continue;
      const pairCost = estimateTokens(u) + estimateTokens(a) + HISTORY_MSG_OVERHEAD * 2;
      if (usedHistoryTokens + pairCost <= historyBudget) {
        keptPairs.push([
          { role: "user", content: u },
          { role: "assistant", content: a },
        ]);
        usedHistoryTokens += pairCost;
      } else if (keptPairs.length === 0 && historyBudget >= HISTORY_MSG_OVERHEAD * 2 + 24) {
        const innerBudget = historyBudget - HISTORY_MSG_OVERHEAD * 2;
        const userCap = Math.max(12, Math.floor(innerBudget * 0.35));
        const asstCap = Math.max(12, innerBudget - userCap);
        const uClip = truncateToTokenBudget(u, userCap);
        const aClip = truncateToTokenBudget(a, asstCap);
        const clippedCost =
          estimateTokens(uClip) + estimateTokens(aClip) + HISTORY_MSG_OVERHEAD * 2;
        if (clippedCost <= historyBudget && (uClip || aClip)) {
          keptPairs.push([
            { role: "user", content: uClip },
            { role: "assistant", content: aClip },
          ]);
          usedHistoryTokens += clippedCost;
        }
        break;
      } else {
        break;
      }
    }

    keptPairs.reverse();
    for (const [uMsg, aMsg] of keptPairs) {
      historyMessages.push(uMsg, aMsg);
    }
    remaining = Math.max(0, remaining - usedHistoryTokens);
  }

  // Priority 5: The API card (full if it fits, else trimmed to identifiers in sketch/diagnostics/question/history)
  // Reserve a minimum slice for at least one retrieved reference page when candidate docs exist
  // so the full API card never crowds out all reference docs (especially in CODE mode at 4K).
  const docsHeading = "\n\nRelevant Hipparchia Reference pages:";
  const headingCost = estimateTokens(docsHeading);
  const minDocReserve =
    candidateDocs.length > 0 && remaining > headingCost + 160
      ? Math.min(
          headingCost +
            Math.max(80, Math.min(180, estimateTokens(formatRefDocFull(candidateDocs[0])))),
          Math.floor(remaining / 4),
        )
      : 0;
  const apiCardBudget = Math.max(0, remaining - minDocReserve);

  let apiCardText = "";
  let apiCardTrimmed = false;
  const idents = new Set<string>();
  collectIdentifiers(ctx.sketchSource, idents);
  collectIdentifiers(ctx.question, idents);
  for (const msg of historyMessages) {
    collectIdentifiers(msg.content, idents);
  }
  if (ctx.focusedDiagnostic) {
    collectIdentifiers(formatDiagnosticLine(ctx.focusedDiagnostic), idents);
  }
  for (const d of ctx.diagnostics.slice(0, 8)) {
    collectIdentifiers(formatDiagnosticLine(d), idents);
  }

  const mentionsShader = hasShaderHintIdentifier(idents);
  // Omit the ~3.1 KB WGSL sections on non-shader requests to avoid unnecessary
  // prompt prefill on 8K models while keeping 100% of the Rust Hipparchia API.
  const fullCandidateCard = mentionsShader ? COACH_API_CARD : getRustOnlyApiCard();
  const fullApiCardCost = estimateTokens(`\n\n${fullCandidateCard}`);
  if (fullApiCardCost <= apiCardBudget) {
    apiCardText = fullCandidateCard;
    apiCardTrimmed = !mentionsShader;
    remaining -= fullApiCardCost;
  } else if (apiCardBudget > 24) {
    const trimmedCard = buildTrimmedApiCard(idents, Math.max(0, apiCardBudget - 2));
    if (trimmedCard) {
      const cost = estimateTokens(`\n\n${trimmedCard}`);
      if (cost <= remaining) {
        apiCardText = trimmedCard;
        apiCardTrimmed = true;
        remaining -= cost;
      }
    }
  } else {
    apiCardTrimmed = true;
  }

  // Priority 6: Retrieved reference pages (fewer / shorter as budget tightens)
  const includedDocs: CoachRefDoc[] = [];
  const docBlocks: string[] = [];
  if (candidateDocs.length > 0 && remaining > headingCost + 24) {
    let docsRemaining = remaining - headingCost;
    for (const doc of candidateDocs) {
      if (docsRemaining < 28) break;
      const fullDoc = formatRefDocFull(doc);
      const fullCost = estimateTokens(fullDoc);
      if (fullCost <= docsRemaining) {
        docBlocks.push(fullDoc);
        includedDocs.push(doc);
        docsRemaining -= fullCost;
      } else {
        const compactDoc = formatRefDocCompact(doc, docsRemaining);
        const compactCost = estimateTokens(compactDoc);
        if (compactDoc && compactCost <= docsRemaining) {
          docBlocks.push(compactDoc);
          includedDocs.push(doc);
          docsRemaining -= compactCost;
        }
        break;
      }
    }
  }

  const sysParts: string[] = [sysBase];
  if (apiCardText) {
    sysParts.push("", apiCardText);
  }
  if (docBlocks.length > 0) {
    sysParts.push("", "Relevant Hipparchia Reference pages:");
    for (const block of docBlocks) {
      sysParts.push(block);
    }
  }

  let systemPrompt = sysParts.join("\n");
  let userPrompt = `${diagnosticsText}${sketchResult.text}${userFooter}`;

  const countHistoryTokens = (msgs: ReadonlyArray<CoachChatMessage>): number =>
    msgs.reduce((acc, m) => acc + estimateTokens(m.content) + HISTORY_MSG_OVERHEAD, 0);

  // Final hard invariant guard: never exceed `budget`.
  while (
    historyMessages.length >= 2 &&
    estimateTokens(systemPrompt) + countHistoryTokens(historyMessages) + estimateTokens(userPrompt) >
      budget
  ) {
    // Drop oldest pair first.
    historyMessages.splice(0, 2);
  }

  const histTokens = countHistoryTokens(historyMessages);
  const totalTokens = estimateTokens(systemPrompt) + histTokens + estimateTokens(userPrompt);
  if (totalTokens > budget) {
    const excess = totalTokens - budget;
    const sysTok = estimateTokens(systemPrompt);
    const sysBaseTok = estimateTokens(sysBase);
    if (sysTok - excess >= sysBaseTok) {
      systemPrompt = truncateToTokenBudget(systemPrompt, sysTok - excess);
    } else {
      systemPrompt = sysCore;
      exampleIncluded = false;
      const userAllowed = Math.max(32, budget - estimateTokens(systemPrompt) - histTokens);
      userPrompt = truncateToTokenBudget(userPrompt, userAllowed);
    }
  }

  const finalTokens =
    estimateTokens(systemPrompt) + countHistoryTokens(historyMessages) + estimateTokens(userPrompt);
  return {
    mode: ctx.mode,
    systemPrompt,
    userPrompt,
    historyMessages,
    retrievedDocs: includedDocs,
    contextWindow,
    promptBudget: budget,
    estimatedTokens: finalTokens,
    sketchTrimmed: sketchResult.trimmed,
    apiCardTrimmed,
    exampleIncluded,
  };
}

// ---------------------------------------------------------------------------
// Response formatting: EXPLAIN prose-only & CODE monochrome line diff
// ---------------------------------------------------------------------------

function trimDanglingLeadInLine(line: string): string | null {
  const trimmed = line.trimEnd();
  if (!trimmed.endsWith(":")) {
    return line;
  }
  // If the line ends with a short lead-in sentence introducing a removed code block
  // (e.g. "Use floats. Here's the corrected line:"), keep the earlier sentences
  // and drop the dangling lead-in sentence.
  let lastSentenceEnd = -1;
  for (let i = 0; i < trimmed.length - 1; i++) {
    const ch = trimmed[i];
    if ((ch === "." || ch === "!" || ch === "?") && /\s/.test(trimmed[i + 1])) {
      lastSentenceEnd = i;
    }
  }
  if (lastSentenceEnd >= 0) {
    const kept = trimmed.slice(0, lastSentenceEnd + 1).trimEnd();
    return kept.length > 0 ? kept : null;
  }
  // Standalone lead-in line like "Here's the corrected line:" or "Example:" -> drop it.
  return null;
}

const REPLACE_DIRECTIVE_RE =
  /^\s*`?REPLACE(?:\s+lines?)?\s+(\d+)(?::\d+)?(?:\s*(?:\.\.\.?|\.\.=|-|to)\s*(\d+)(?::\d+)?)?`?\s*:?\s*/i;

function isReplaceDirectiveLine(line: string): boolean {
  const m = line.match(REPLACE_DIRECTIVE_RE);
  if (!m) return false;
  return line.slice(m[0].length).trim().length === 0;
}

/**
 * Splits lines that put a fenced opener inline after a REPLACE directive
 * (e.g. ``REPLACE 32:9 ... 32:9 ```rust``) into two lines so downstream parsers
 * treat both the directive and the code fence uniformly.
 */
function normalizeInlineFences(text: string): string {
  const out: string[] = [];
  for (const line of text.split("\n")) {
    const fenceIdx = line.indexOf("```");
    if (fenceIdx > 0) {
      const before = line.slice(0, fenceIdx).trimEnd();
      const after = line.slice(fenceIdx);
      if (before.length > 0) {
        out.push(before);
      }
      out.push(after);
      continue;
    }
    out.push(line);
  }
  return out.join("\n");
}

/**
 * Strips fenced code blocks from EXPLAIN mode output while preserving prose
 * and inline backtick identifiers. Drops dangling lead-in lines ending with `:`
 * that immediately announced a stripped code block, as well as any unclosed
 * trailing fence while streaming.
 */
export function stripCodeBlocksForExplain(text: string): string {
  const withoutThink = splitThinkingOutput(text, false).answer;
  const lines = normalizeInlineFences(withoutThink).split("\n");
  const out: string[] = [];
  let inFence = false;
  for (const line of lines) {
    if (line.trimStart().startsWith("```")) {
      if (!inFence) {
        // Drop blank lines and any dangling lead-in ending with `:` right before the fence.
        while (out.length > 0 && out[out.length - 1].trim() === "") {
          out.pop();
        }
        while (out.length > 0 && isReplaceDirectiveLine(out[out.length - 1])) {
          out.pop();
          while (out.length > 0 && out[out.length - 1].trim() === "") {
            out.pop();
          }
        }
        if (out.length > 0) {
          const cleaned = trimDanglingLeadInLine(out[out.length - 1]);
          if (cleaned === null) {
            out.pop();
          } else {
            out[out.length - 1] = cleaned;
          }
        }
      }
      inFence = !inFence;
      continue;
    }
    if (!inFence) {
      if (isReplaceDirectiveLine(line)) {
        continue;
      }
      out.push(line);
    }
  }
  return out
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export function formatExplainResponse(raw: string, finished = true): string {
  const cleaned = splitThinkingOutput(raw, !finished).answer;
  const stripped = stripCodeBlocksForExplain(cleaned);
  if (!stripped && finished && cleaned.trim().length > 0) {
    return "The model returned only a code block instead of an explanation. Switch to CODE mode to see a suggested fix.";
  }
  return stripped;
}

function hintBlockIsAllowedOneLiner(bodyLines: ReadonlyArray<string>): boolean {
  const nonEmpty = bodyLines.filter((l) => l.trim().length > 0);
  if (nonEmpty.length !== 1) return false;
  const line = nonEmpty[0].trim();
  if (line.length > 140) return false;
  return !(
    line.includes("use hipparchia::prelude::*") ||
    line.includes("sketch!(") ||
    line.startsWith("impl ") ||
    line.startsWith("struct ") ||
    line.startsWith("fn draw") ||
    line.startsWith("fn setup")
  );
}

function dropPrecedingFenceLeadIn(out: string[]): void {
  while (out.length > 0 && out[out.length - 1].trim() === "") {
    out.pop();
  }
  while (out.length > 0 && isReplaceDirectiveLine(out[out.length - 1])) {
    out.pop();
    while (out.length > 0 && out[out.length - 1].trim() === "") {
      out.pop();
    }
  }
  if (out.length > 0) {
    const cleaned = trimDanglingLeadInLine(out[out.length - 1]);
    if (cleaned === null) {
      out.pop();
    } else {
      out[out.length - 1] = cleaned;
    }
  }
}

/**
 * Strips multi-line / full-sketch fenced code blocks from HINT mode output,
 * keeping at most a single concise one-line snippet (and hiding unclosed
 * fences while streaming).
 */
export function stripLongCodeBlocksForHint(text: string): string {
  const lines = normalizeInlineFences(text).split("\n");
  const out: string[] = [];
  let keptSnippet = false;
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (line.trimStart().startsWith("```")) {
      const openLine = line;
      i += 1;
      const body: string[] = [];
      let closed = false;
      while (i < lines.length) {
        if (lines[i].trimStart().startsWith("```")) {
          closed = true;
          i += 1;
          break;
        }
        body.push(lines[i]);
        i += 1;
      }
      if (closed && !keptSnippet && hintBlockIsAllowedOneLiner(body)) {
        keptSnippet = true;
        out.push(openLine, ...body, "```");
      } else {
        dropPrecedingFenceLeadIn(out);
      }
      continue;
    }
    if (isReplaceDirectiveLine(line)) {
      i += 1;
      continue;
    }
    out.push(line);
    i += 1;
  }

  return out
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export function formatHintResponse(raw: string, finished = true): string {
  const cleaned = splitThinkingOutput(raw, !finished).answer;
  const stripped = stripLongCodeBlocksForHint(cleaned);
  if (!stripped && finished && cleaned.trim().length > 0) {
    return "The model returned a full code block instead of a short hint. Switch to CODE mode to see a suggested fix.";
  }
  return stripped;
}

/**
 * Extracts a short prose rationale from a CODE response (stripping `<think>` blocks,
 * fenced code blocks, and `REPLACE` headers) so failed CODE attempts never dump
 * whole-file listings.
 */
export function formatCodeRationale(raw: string, finished = true): string {
  const cleaned = splitThinkingOutput(raw, !finished).answer;
  const stripped = stripCodeBlocksForExplain(cleaned);
  if (!stripped) return "";
  const lines = stripped.split("\n").filter((l) => l.trim().length > 0);
  if (lines.length <= 3) return stripped;
  return lines.slice(0, 3).join("\n");
}

export interface DiffLine {
  readonly kind: "context" | "del" | "add";
  readonly text: string;
}

export interface DiffHunk {
  readonly header: string;
  readonly oldStart: number;
  readonly oldCount: number;
  readonly newStart: number;
  readonly newCount: number;
  readonly lines: ReadonlyArray<DiffLine>;
}

function splitLinesForDiff(source: string): string[] {
  const normalized = source.replace(/\r\n/g, "\n");
  if (normalized === "") return [];
  const trimmed = normalized.endsWith("\n") ? normalized.slice(0, -1) : normalized;
  return trimmed.split("\n");
}

/**
 * Computes minimal unified-style line diff hunks between `original` and
 * `updated` with `contextLines` unchanged lines around each edit.
 */
export function computeLineDiff(
  original: string,
  updated: string,
  contextLines = 2,
): DiffHunk[] {
  const a = splitLinesForDiff(original);
  const b = splitLinesForDiff(updated);

  // Strip common prefix and suffix to keep the LCS table small even on big sketches.
  let prefix = 0;
  while (prefix < a.length && prefix < b.length && a[prefix] === b[prefix]) {
    prefix += 1;
  }
  let suffix = 0;
  while (
    suffix < a.length - prefix &&
    suffix < b.length - prefix &&
    a[a.length - 1 - suffix] === b[b.length - 1 - suffix]
  ) {
    suffix += 1;
  }

  const aMid = a.slice(prefix, a.length - suffix);
  const bMid = b.slice(prefix, b.length - suffix);
  if (aMid.length === 0 && bMid.length === 0) {
    return [];
  }

  type Op = { kind: "context" | "del" | "add"; text: string; oldLine: number; newLine: number };
  const ops: Op[] = [];

  for (let i = 0; i < prefix; i++) {
    ops.push({ kind: "context", text: a[i], oldLine: i + 1, newLine: i + 1 });
  }

  const m = aMid.length;
  const n = bMid.length;
  if (m * n <= 600_000) {
    const cols = n + 1;
    const dp = new Int32Array((m + 1) * cols);
    for (let i = m - 1; i >= 0; i--) {
      const row = i * cols;
      const nextRow = (i + 1) * cols;
      for (let j = n - 1; j >= 0; j--) {
        if (aMid[i] === bMid[j]) {
          dp[row + j] = dp[nextRow + j + 1] + 1;
        } else {
          const down = dp[nextRow + j];
          const right = dp[row + j + 1];
          dp[row + j] = down >= right ? down : right;
        }
      }
    }
    let i = 0;
    let j = 0;
    while (i < m && j < n) {
      if (aMid[i] === bMid[j]) {
        ops.push({
          kind: "context",
          text: aMid[i],
          oldLine: prefix + i + 1,
          newLine: prefix + j + 1,
        });
        i += 1;
        j += 1;
      } else if (dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)]) {
        ops.push({
          kind: "del",
          text: aMid[i],
          oldLine: prefix + i + 1,
          newLine: prefix + j + 1,
        });
        i += 1;
      } else {
        ops.push({
          kind: "add",
          text: bMid[j],
          oldLine: prefix + i + 1,
          newLine: prefix + j + 1,
        });
        j += 1;
      }
    }
    while (i < m) {
      ops.push({ kind: "del", text: aMid[i], oldLine: prefix + i + 1, newLine: prefix + j + 1 });
      i += 1;
    }
    while (j < n) {
      ops.push({ kind: "add", text: bMid[j], oldLine: prefix + i + 1, newLine: prefix + j + 1 });
      j += 1;
    }
  } else {
    // Fallback for unusually huge diffs without allocating a giant DP matrix.
    for (let i = 0; i < m; i++) {
      ops.push({ kind: "del", text: aMid[i], oldLine: prefix + i + 1, newLine: prefix + 1 });
    }
    for (let j = 0; j < n; j++) {
      ops.push({ kind: "add", text: bMid[j], oldLine: prefix + m + 1, newLine: prefix + j + 1 });
    }
  }

  for (let k = 0; k < suffix; k++) {
    const oldIdx = a.length - suffix + k;
    const newIdx = b.length - suffix + k;
    ops.push({ kind: "context", text: a[oldIdx], oldLine: oldIdx + 1, newLine: newIdx + 1 });
  }

  // Group changed ops with `contextLines` of surrounding context into hunks.
  const ctxN = Math.max(0, contextLines);
  const ranges: Array<{ start: number; end: number }> = [];
  for (let idx = 0; idx < ops.length; idx++) {
    if (ops[idx].kind === "context") continue;
    const start = Math.max(0, idx - ctxN);
    const end = Math.min(ops.length - 1, idx + ctxN);
    const last = ranges[ranges.length - 1];
    if (last && start <= last.end + 1) {
      last.end = Math.max(last.end, end);
    } else {
      ranges.push({ start, end });
    }
  }

  return ranges.map(({ start, end }) => {
    const slice = ops.slice(start, end + 1);
    const oldStart = slice[0]?.oldLine ?? 1;
    const newStart = slice[0]?.newLine ?? 1;
    let oldCount = 0;
    let newCount = 0;
    const lines: DiffLine[] = slice.map((op) => {
      if (op.kind !== "add") oldCount += 1;
      if (op.kind !== "del") newCount += 1;
      return { kind: op.kind, text: op.text };
    });
    const header = `@@ -${oldStart},${oldCount} +${newStart},${newCount} @@`;
    return { header, oldStart, oldCount, newStart, newCount, lines };
  });
}

export function formatLineDiff(hunks: ReadonlyArray<DiffHunk>): string {
  if (hunks.length === 0) {
    return "(No lines changed.)";
  }
  const out: string[] = [];
  for (const h of hunks) {
    out.push(h.header);
    for (const l of h.lines) {
      const marker = l.kind === "add" ? "+" : l.kind === "del" ? "-" : " ";
      out.push(`${marker}${l.text}`);
    }
  }
  return out.join("\n");
}

export function formatCodeDiffSummary(
  rawResponse: string,
  originalSource: string,
  verifiedCode: string,
  contextLines = 2,
): { prose: string; hunks: DiffHunk[]; diffText: string } {
  const prose = stripCodeBlocksForExplain(rawResponse);
  const hunks = computeLineDiff(originalSource, verifiedCode, contextLines);
  const diffText = formatLineDiff(hunks);
  return { prose, hunks, diffText };
}

// ---------------------------------------------------------------------------
// Error mapping (short plain message + raw details)
// ---------------------------------------------------------------------------

export interface CoachErrorDisplay {
  readonly summary: string;
  readonly details: string;
}

export function formatCoachError(err: unknown): CoachErrorDisplay {
  const raw =
    err instanceof Error
      ? err.name && !err.message.startsWith(err.name)
        ? `${err.name}: ${err.message}`
        : err.message
      : String(err ?? "");
  const details = raw.trim();
  const lower = details.toLowerCase();

  if (
    lower.includes("confirmation required before sending sketch code") ||
    lower.includes("mixed content") ||
    lower.includes("only https://") ||
    lower.includes("plain http://") ||
    lower.includes("server url cannot be empty") ||
    lower.includes("invalid server url") ||
    lower.includes("cannot contain embedded credentials") ||
    lower.includes("cannot include query strings") ||
    lower.includes("no model selected")
  ) {
    return {
      summary: details.replace(/^Error:\s*/i, ""),
      details,
    };
  }

  if (
    lower.includes("contextwindowsizeexceedederror") ||
    lower.includes("context window size") ||
    lower.includes("exceeds the available context") ||
    lower.includes("maximum context length") ||
    lower.includes("prompt is too long") ||
    lower.includes("too many tokens") ||
    lower.includes("n_ctx")
  ) {
    return {
      summary:
        "This request is too large for the current model's context window. Try a shorter question, switch to HINT mode, or choose a model with a larger context.",
      details,
    };
  }

  if (
    lower.includes("http 401") ||
    lower.includes("http 403") ||
    lower.includes("cloudflare access") ||
    lower.includes("cloudflareaccess.com") ||
    lower.includes("cf-access") ||
    lower.includes("authentication gate") ||
    lower.includes("opaque redirect")
  ) {
    return {
      summary:
        "The remote server refused the connection (HTTP 401/403). If it is behind Cloudflare Access, allow your IP or add a service token.",
      details,
    };
  }

  if (lower.includes("remote server request failed") || lower.includes("cors")) {
    return {
      summary:
        "Cannot reach the remote model server (unreachable host, TLS error, or blocked by CORS). Check that the server is running and allows this editor's origin (for Ollama: set OLLAMA_ORIGINS).",
      details,
    };
  }

  if (
    lower.includes("http 404") ||
    (lower.includes("remote server") && lower.includes("not found"))
  ) {
    return {
      summary:
        "The selected model was not found on the remote server. Check that it is pulled/loaded and click [REFRESH].",
      details,
    };
  }

  if (
    lower.includes("devicelosterror") ||
    lower.includes("device lost") ||
    lower.includes("out of memory") ||
    lower.includes("oom") ||
    lower.includes("allocation failed") ||
    lower.includes("createbuffer")
  ) {
    return {
      summary:
        "The GPU ran out of memory for this model. Close other GPU tabs or switch to a smaller model (such as Ministral 3 3B).",
      details,
    };
  }

  if (
    lower.includes("webgpunotavailableerror") ||
    lower.includes("webgpunotfounderror") ||
    lower.includes("featuresupporterror") ||
    lower.includes("shader-f16") ||
    lower.includes("webgpu")
  ) {
    return {
      summary:
        "WebGPU is unavailable or missing a GPU feature required by this model. Try another model or check browser WebGPU support.",
      details,
    };
  }

  if (lower.includes("quotaexceedederror") || lower.includes("storage quota")) {
    return {
      summary:
        "Not enough browser storage to cache this model. Free browser storage or pick a smaller model.",
      details,
    };
  }

  if (lower.includes("remote server") && (lower.includes("http 5") || lower.includes("http 4"))) {
    return {
      summary: "The remote model server returned an error. Check your server URL, model name, or server logs.",
      details,
    };
  }

  if (
    lower.includes("failed to fetch") ||
    lower.includes("networkerror") ||
    lower.includes("loading webllm") ||
    lower.includes("http 5") ||
    lower.includes("http 4")
  ) {
    return {
      summary:
        "Could not download the local model files. Check your network connection and try again.",
      details,
    };
  }

  if (lower.includes("reasoning tokens")) {
    return {
      summary:
        "The model spent its reply on hidden reasoning tokens and produced no visible answer. Try again or switch to a non-thinking model.",
      details,
    };
  }

  if (
    lower.includes("modelnotloadederror") ||
    lower.includes("modelnotfounderror") ||
    lower.includes("not loaded yet")
  ) {
    return {
      summary:
        "The selected local model is not loaded yet. Wait for loading to finish or pick a model in [MODEL].",
      details,
    };
  }

  return {
    summary: "The model could not complete this request. Try again or switch models.",
    details,
  };
}

// ---------------------------------------------------------------------------
// CODE mode extraction & compile gate
// ---------------------------------------------------------------------------

export function extractRustCodeBlocks(markdown: string): string[] {
  const rustBlocks: string[] = [];
  const genericBlocks: string[] = [];
  const lines = normalizeInlineFences(markdown).split("\n");
  let i = 0;
  while (i < lines.length) {
    const trimmed = lines[i].trim();
    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim().split(/\s+/)[0]?.toLowerCase() ?? "";
      i += 1;
      const body: string[] = [];
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        body.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      const code = body.join("\n").trim();
      if (!code) continue;
      if (lang === "rust" || lang === "rs") {
        rustBlocks.push(code);
      } else if (lang === "") {
        genericBlocks.push(code);
      }
      continue;
    }
    i += 1;
  }
  return [...rustBlocks, ...genericBlocks];
}

function splitLineNumberPrefix(line: string): string | null {
  const trimmedStart = line.trimStart();
  const pipeIdx = trimmedStart.indexOf("|");
  if (pipeIdx <= 0) return null;
  const digits = trimmedStart.slice(0, pipeIdx).trim();
  if (!/^\d+$/.test(digits)) return null;
  const after = trimmedStart.slice(pipeIdx + 1);
  return after.startsWith(" ") ? after.slice(1) : after;
}

export function stripLineNumberPrefixes(code: string): string {
  const lines = code.split("\n");
  const nonEmpty = lines.filter((l) => l.trim().length > 0);
  if (nonEmpty.length === 0) return code;
  const numbered = nonEmpty.filter((l) => splitLineNumberPrefix(l) !== null).length;
  if (numbered * 2 < nonEmpty.length) return code;
  return lines.map((l) => splitLineNumberPrefix(l) ?? l).join("\n");
}

export type CodeVerifyResult =
  | { ok: true; code: string }
  | { ok: false; reason: string };

export interface CodeSpliceContext {
  readonly originalSource: string;
  readonly errorLine?: number | null;
}

interface ReplacePatch {
  readonly startLine: number;
  readonly endLine: number;
  readonly code: string;
}

function leadingSpaces(line: string): string {
  const m = line.match(/^([ \t]*)/);
  return m ? m[1] : "";
}

function reindentBlockToMatch(code: string, targetIndent: string): string {
  const lines = code.split("\n");
  const nonEmpty = lines.filter((l) => l.trim().length > 0);
  if (nonEmpty.length === 0) return code;
  const minIndent = Math.min(...nonEmpty.map((l) => leadingSpaces(l).length));
  return lines
    .map((l) => {
      if (l.trim().length === 0) return l;
      return `${targetIndent}${l.slice(minIndent)}`;
    })
    .join("\n");
}

function extractReplacePatches(markdown: string): ReplacePatch[] {
  const patches: ReplacePatch[] = [];
  const lines = normalizeInlineFences(markdown).split("\n");
  let i = 0;
  let pendingRange: { startLine: number; endLine: number } | null = null;

  while (i < lines.length) {
    const trimmed = lines[i].trim();
    const dirMatch = trimmed.match(REPLACE_DIRECTIVE_RE);
    if (dirMatch && trimmed.slice(dirMatch[0].length).trim().length === 0) {
      const startLine = Number.parseInt(dirMatch[1], 10);
      const endLine = dirMatch[2] ? Number.parseInt(dirMatch[2], 10) : startLine;
      if (Number.isFinite(startLine) && startLine >= 1 && endLine >= startLine) {
        pendingRange = { startLine, endLine };
      }
      i += 1;
      continue;
    }
    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim().split(/\s+/)[0]?.toLowerCase() ?? "";
      i += 1;
      const body: string[] = [];
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        body.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      if (pendingRange && (lang === "rust" || lang === "rs" || lang === "")) {
        const cleaned = stripLineNumberPrefixes(body.join("\n"));
        if (cleaned.trim().length > 0) {
          patches.push({
            startLine: pendingRange.startLine,
            endLine: pendingRange.endLine,
            code: cleaned,
          });
        }
      }
      pendingRange = null;
      continue;
    }
    if (trimmed.length > 0) {
      pendingRange = null;
    }
    i += 1;
  }
  return patches;
}

function normalizeWhitespace(s: string): string {
  return s.trim().replace(/\s+/g, " ");
}

function splitTopLevelStatements(line: string): string[] {
  const stmts: string[] = [];
  let start = 0;
  let inString = false;
  let escaped = false;
  let parenDepth = 0;
  let braceDepth = 0;
  let bracketDepth = 0;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
      continue;
    }
    if (ch === "(") parenDepth += 1;
    else if (ch === ")" && parenDepth > 0) parenDepth -= 1;
    else if (ch === "{") braceDepth += 1;
    else if (ch === "}" && braceDepth > 0) braceDepth -= 1;
    else if (ch === "[") bracketDepth += 1;
    else if (ch === "]" && bracketDepth > 0) bracketDepth -= 1;
    else if (ch === ";" && parenDepth === 0 && braceDepth === 0 && bracketDepth === 0) {
      const part = line.slice(start, i + 1).trim();
      if (part.length > 0) stmts.push(part);
      start = i + 1;
    }
  }
  const tail = line.slice(start).trim();
  if (tail.length > 0) stmts.push(tail);
  return stmts;
}

/**
 * Drops leading or trailing lines/statements in a spliced snippet that duplicate
 * the immediately adjacent unchanged lines in `origLines` (comparing with
 * normalized whitespace). Prevents e.g. `fill(127); circle(...);` spliced on
 * line 32 from duplicating `fill(127);` already on line 31.
 */
function dedupeAdjacentSpliceSnippet(
  snippet: string,
  origLines: ReadonlyArray<string>,
  startIdx: number,
  endIdx: number,
): string {
  const rawLines = snippet.replace(/\n$/, "").split("\n");
  if (rawLines.length === 0) return snippet;

  const prevNonEmpty: string[] = [];
  for (let i = startIdx - 1; i >= 0 && prevNonEmpty.length < 4; i--) {
    const norm = normalizeWhitespace(origLines[i]);
    if (norm.length > 0) prevNonEmpty.unshift(norm);
  }
  const nextNonEmpty: string[] = [];
  for (let i = endIdx + 1; i < origLines.length && nextNonEmpty.length < 4; i++) {
    const norm = normalizeWhitespace(origLines[i]);
    if (norm.length > 0) nextNonEmpty.push(norm);
  }

  let lines = [...rawLines];

  // 1. Drop leading whole lines that match the immediately preceding unchanged lines.
  if (prevNonEmpty.length > 0 && lines.length > 1) {
    const maxK = Math.min(prevNonEmpty.length, lines.length - 1);
    let dropLead = 0;
    for (let k = maxK; k >= 1; k--) {
      let ok = true;
      for (let j = 0; j < k; j++) {
        if (normalizeWhitespace(lines[j]) !== prevNonEmpty[prevNonEmpty.length - k + j]) {
          ok = false;
          break;
        }
      }
      if (ok) {
        dropLead = k;
        break;
      }
    }
    if (dropLead > 0) {
      lines = lines.slice(dropLead);
    }
  }

  // 2. Drop leading statements on the first line that match preceding unchanged line(s).
  if (prevNonEmpty.length > 0 && lines.length > 0) {
    const stmts = splitTopLevelStatements(lines[0]);
    if (stmts.length > 1) {
      const maxK = Math.min(prevNonEmpty.length, stmts.length - (lines.length === 1 ? 1 : 0));
      let dropStmts = 0;
      for (let k = maxK; k >= 1; k--) {
        let ok = true;
        for (let j = 0; j < k; j++) {
          if (normalizeWhitespace(stmts[j]) !== prevNonEmpty[prevNonEmpty.length - k + j]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          dropStmts = k;
          break;
        }
      }
      if (dropStmts > 0) {
        const rest = stmts.slice(dropStmts).join(" ");
        if (rest.length > 0) {
          lines[0] = rest;
        } else if (lines.length > 1) {
          lines.shift();
        }
      }
    }
  }

  // 3. Drop trailing whole lines that match the immediately following unchanged lines.
  if (nextNonEmpty.length > 0 && lines.length > 1) {
    const maxK = Math.min(nextNonEmpty.length, lines.length - 1);
    let dropTrail = 0;
    for (let k = maxK; k >= 1; k--) {
      let ok = true;
      for (let j = 0; j < k; j++) {
        if (normalizeWhitespace(lines[lines.length - k + j]) !== nextNonEmpty[j]) {
          ok = false;
          break;
        }
      }
      if (ok) {
        dropTrail = k;
        break;
      }
    }
    if (dropTrail > 0) {
      lines = lines.slice(0, lines.length - dropTrail);
    }
  }

  // 4. Drop trailing statements on the last line that match following unchanged line(s).
  if (nextNonEmpty.length > 0 && lines.length > 0) {
    const lastIdx = lines.length - 1;
    const stmts = splitTopLevelStatements(lines[lastIdx]);
    if (stmts.length > 1) {
      const maxK = Math.min(nextNonEmpty.length, stmts.length - (lines.length === 1 ? 1 : 0));
      let dropStmts = 0;
      for (let k = maxK; k >= 1; k--) {
        let ok = true;
        for (let j = 0; j < k; j++) {
          if (normalizeWhitespace(stmts[stmts.length - k + j]) !== nextNonEmpty[j]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          dropStmts = k;
          break;
        }
      }
      if (dropStmts > 0) {
        const kept = stmts.slice(0, stmts.length - dropStmts).join(" ");
        if (kept.length > 0) {
          lines[lastIdx] = kept;
        } else if (lines.length > 1) {
          lines.pop();
        }
      }
    }
  }

  const out = lines.join("\n");
  return out.trim().length > 0 ? out : snippet;
}

function applyReplacePatches(originalSource: string, patches: ReadonlyArray<ReplacePatch>): string | null {
  if (patches.length === 0) return null;
  const origLines = splitLinesForDiff(originalSource);
  if (origLines.length === 0) return null;

  // Apply patches from bottom to top so line numbers stay valid across multiple hunks.
  const sorted = [...patches].sort((a, b) => b.startLine - a.startLine);
  const nextLines = [...origLines];
  let prevStart = Number.POSITIVE_INFINITY;
  for (const p of sorted) {
    // Guard: if the model accidentally put an entire sketch inside a REPLACE block, skip splice.
    if (p.code.includes("sketch!(") && p.endLine - p.startLine < origLines.length / 2) {
      return null;
    }
    if (p.startLine < 1 || p.endLine > nextLines.length || p.endLine >= prevStart) {
      return null;
    }
    const targetIndent = leadingSpaces(nextLines[p.startLine - 1] ?? "");
    const deduped = dedupeAdjacentSpliceSnippet(
      p.code.replace(/\n$/, ""),
      nextLines,
      p.startLine - 1,
      p.endLine - 1,
    );
    const indented = reindentBlockToMatch(deduped, targetIndent);
    const replacementLines = indented.split("\n");
    nextLines.splice(p.startLine - 1, p.endLine - p.startLine + 1, ...replacementLines);
    prevStart = p.startLine;
  }
  return `${nextLines.join("\n")}\n`;
}

function spliceNumberedLinesIntoSketch(originalSource: string, rawBlock: string): string | null {
  const rawLines = rawBlock.split("\n").filter((l) => l.trim().length > 0);
  if (rawLines.length === 0 || rawLines.length > 12) return null;
  const parsed: Array<{ lineNo: number; content: string }> = [];
  for (const line of rawLines) {
    const m = line.match(/^\s*(\d+)\s*\|\s?(.*)$/);
    if (!m) return null;
    parsed.push({ lineNo: Number.parseInt(m[1], 10), content: m[2] });
  }
  const origLines = splitLinesForDiff(originalSource);
  if (parsed.some((p) => !Number.isFinite(p.lineNo) || p.lineNo < 1 || p.lineNo > origLines.length)) {
    return null;
  }
  const nextLines = [...origLines];
  for (const { lineNo, content } of parsed) {
    const indent = leadingSpaces(origLines[lineNo - 1] ?? "");
    nextLines[lineNo - 1] = content.trim().length > 0 ? `${indent}${content.trimStart()}` : "";
  }
  return `${nextLines.join("\n")}\n`;
}

function spliceAppendSketchMacro(originalSource: string, snippet: string): string | null {
  const trimmed = snippet.trim();
  if (
    originalSource.includes("sketch!(") ||
    !trimmed.startsWith("sketch!(") ||
    trimmed.includes("\n")
  ) {
    return null;
  }
  return `${originalSource.trimEnd()}\n\n${trimmed}\n`;
}

function spliceFunctionIntoSketch(originalSource: string, snippet: string): string | null {
  if (snippet.includes("sketch!(")) return null;
  const fnMatch = snippet.trimStart().match(/^(?:pub\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/);
  if (!fnMatch) return null;
  const fnName = fnMatch[1];
  const origLines = splitLinesForDiff(originalSource);
  const fnLineRe = new RegExp(`^\\s*(?:pub\\s+)?fn\\s+${fnName}\\s*\\(`);
  const startIdx = origLines.findIndex((l) => fnLineRe.test(l));
  if (startIdx < 0) return null;

  // Single-line function signature update (e.g. `fn draw(&mut self) {`) without closing `}`.
  const nonEmpty = snippet.split("\n").filter((l) => l.trim().length > 0);
  if (nonEmpty.length === 1 && nonEmpty[0].includes("{") && !nonEmpty[0].includes("}")) {
    const targetIndent = leadingSpaces(origLines[startIdx]);
    const nextLines = [...origLines];
    nextLines[startIdx] = `${targetIndent}${nonEmpty[0].trim()}`;
    return `${nextLines.join("\n")}\n`;
  }

  // Locate matching closing brace of the function in originalSource.
  let depth = 0;
  let sawOpen = false;
  let endIdx = -1;
  for (let i = startIdx; i < origLines.length; i++) {
    for (const ch of origLines[i]) {
      if (ch === "{") {
        depth += 1;
        sawOpen = true;
      } else if (ch === "}") {
        depth -= 1;
        if (sawOpen && depth === 0) {
          endIdx = i;
          break;
        }
      }
    }
    if (endIdx !== -1) break;
  }
  if (endIdx === -1) return null;

  const targetIndent = leadingSpaces(origLines[startIdx]);
  const indented = reindentBlockToMatch(snippet.trimEnd(), targetIndent);
  const nextLines = [
    ...origLines.slice(0, startIdx),
    ...indented.split("\n"),
    ...origLines.slice(endIdx + 1),
  ];
  return `${nextLines.join("\n")}\n`;
}

function spliceStatementAtErrorLine(
  originalSource: string,
  snippet: string,
  errorLine: number,
  replaceCount = 1,
): string | null {
  if (
    snippet.includes("sketch!(") ||
    /^\s*(?:use\s|struct\s|enum\s|impl\s|(?:pub\s+)?fn\s)/m.test(snippet)
  ) {
    return null;
  }
  const snipLines = snippet.trimEnd().split("\n");
  if (snipLines.length === 0 || snipLines.length > 6 || replaceCount <= 0) return null;
  const origLines = splitLinesForDiff(originalSource);
  const endLine = errorLine + replaceCount - 1;
  if (errorLine < 1 || endLine > origLines.length) return null;

  const targetIndent = leadingSpaces(origLines[errorLine - 1]);
  const deduped = dedupeAdjacentSpliceSnippet(
    snippet.trimEnd(),
    origLines,
    errorLine - 1,
    endLine - 1,
  );
  const indented = reindentBlockToMatch(deduped, targetIndent);
  const nextLines = [
    ...origLines.slice(0, errorLine - 1),
    ...indented.split("\n"),
    ...origLines.slice(endLine),
  ];
  return `${nextLines.join("\n")}\n`;
}

function lineMatchKey(line: string): string | null {
  const t = line.trim();
  if (!t) return null;
  let m = t.match(/^let\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\b/);
  if (m) return `let:${m[1]}`;
  m = t.match(/^for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\b/);
  if (m) return `for:${m[1]}`;
  m = t.match(/^(?:pub\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/);
  if (m) return `fn:${m[1]}`;
  m = t.match(/^([A-Za-z_][A-Za-z0-9_]*)\s*\(/);
  if (m) return `call:${m[1].toLowerCase()}`;
  return null;
}

function spliceMatchingLinesIntoSketch(
  originalSource: string,
  snippet: string,
  errorLine?: number | null,
): string | null {
  if (snippet.includes("sketch!(")) return null;
  const snipLines = snippet.split("\n").filter((l) => l.trim().length > 0);
  if (snipLines.length === 0 || snipLines.length > 6) return null;
  const origLines = splitLinesForDiff(originalSource);
  const nextLines = [...origLines];
  const used = new Set<number>();
  let matchedAny = false;

  for (const sl of snipLines) {
    const key = lineMatchKey(sl);
    if (!key) continue;
    const keyNorm = key.replace(/_/g, "");
    const cands: number[] = [];
    for (let idx = 0; idx < origLines.length; idx++) {
      if (used.has(idx)) continue;
      const ok = lineMatchKey(origLines[idx]);
      if (ok && (ok === key || ok.replace(/_/g, "") === keyNorm)) {
        cands.push(idx);
      }
    }
    if (cands.length === 0) continue;
    let target: number;
    if (cands.length === 1) {
      target = cands[0];
    } else if (errorLine && errorLine >= 1) {
      target = cands.reduce((best, idx) =>
        Math.abs(idx + 1 - errorLine) < Math.abs(best + 1 - errorLine) ? idx : best,
      );
    } else {
      continue;
    }
    const indent = leadingSpaces(origLines[target] ?? "");
    nextLines[target] = `${indent}${sl.trim()}`;
    used.add(target);
    matchedAny = true;
  }

  return matchedAny ? `${nextLines.join("\n")}\n` : null;
}

/**
 * Builds candidate full Rust sketch sources from a CODE-mode model response,
 * supporting explicit `REPLACE start..end` blocks, numbered lines, standalone
 * `sketch!(...)` appends, function/signature splices, error-line splices,
 * matching-line splices, and complete sketch blocks.
 */
export function buildCodeFixCandidates(
  responseText: string,
  splice?: CodeSpliceContext,
): string[] {
  const answerText = splitThinkingOutput(responseText, false).answer;
  const candidates: string[] = [];
  const pushUnique = (src: string | null | undefined): void => {
    if (!src || !src.trim()) return;
    if (!candidates.includes(src)) {
      candidates.push(src);
    }
  };

  if (splice?.originalSource) {
    const patches = extractReplacePatches(answerText);
    if (patches.length > 0) {
      pushUnique(applyReplacePatches(splice.originalSource, patches));
    }
  }

  const blocks = extractRustCodeBlocks(answerText);
  for (const raw of blocks) {
    if (splice?.originalSource) {
      pushUnique(spliceNumberedLinesIntoSketch(splice.originalSource, raw));
    }
    const cleaned = stripLineNumberPrefixes(raw);
    if (splice?.originalSource) {
      pushUnique(spliceAppendSketchMacro(splice.originalSource, cleaned));
      if (!cleaned.includes("sketch!(")) {
        pushUnique(spliceFunctionIntoSketch(splice.originalSource, cleaned));
        if (splice.errorLine && splice.errorLine >= 1) {
          pushUnique(spliceStatementAtErrorLine(splice.originalSource, cleaned, splice.errorLine, 1));
          const snipCount = cleaned.trimEnd().split("\n").length;
          if (snipCount >= 2 && snipCount <= 6) {
            pushUnique(
              spliceStatementAtErrorLine(splice.originalSource, cleaned, splice.errorLine, snipCount),
            );
          }
        }
        pushUnique(spliceMatchingLinesIntoSketch(splice.originalSource, cleaned, splice.errorLine));
      }
    }
    pushUnique(cleaned);
  }

  // Fallback for small models that emit the fixed statement in inline backticks
  // (e.g. "The fixed line is `circle(64.0, 64.0, 40.0);`.") without a triple fence.
  if (candidates.length === 0 && splice?.originalSource && splice.errorLine && splice.errorLine >= 1) {
    const inlineMatches = answerText.matchAll(/`([^`\n]+)`/g);
    for (const m of inlineMatches) {
      const stmt = m[1].trim();
      if (stmt.endsWith(";") && stmt.includes("(")) {
        pushUnique(spliceStatementAtErrorLine(splice.originalSource, stmt, splice.errorLine, 1));
      }
    }
  }
  return candidates;
}

// ---------------------------------------------------------------------------
// Streaming repeat guard & CODE first-code-block stop (mirrors desktop coach.rs)
// ---------------------------------------------------------------------------

const LIST_ITEM_PREFIX_RE = /^\s*(?:\d+[.)]|[-*+])\s+/;

function normalizeGuardBlockText(text: string, stripListMarker: boolean): string {
  let s = text.trim();
  if (stripListMarker) {
    s = s.replace(LIST_ITEM_PREFIX_RE, "");
  }
  return s.replace(/\s+/g, " ").trim().toLowerCase();
}

function visibleAnswerStartOffset(text: string): number | null {
  if (text.includes("<think>")) {
    const endThink = text.indexOf("</think>");
    if (endThink === -1) return null;
    return endThink + "</think>".length;
  }
  return 0;
}

/**
 * Detects when a streaming Coach reply repeats an earlier paragraph, fenced
 * code block, or 40+ character sentence (ignoring leading list numbering like
 * `6. ` vs `7. `). Returns the character offset to keep before the repeat.
 */
export function detectStreamingRepeat(text: string): number | null {
  const visibleStart = visibleAnswerStartOffset(text);
  if (visibleStart === null) return null;
  const visible = text.slice(visibleStart);

  type GuardBlock = {
    kind: "para" | "code";
    startOff: number;
    endOff: number;
    norm: string;
    closed: boolean;
  };
  const blocks: GuardBlock[] = [];
  let pos = 0;
  const n = visible.length;
  let inFence = false;
  let fenceStart = 0;
  let fenceBody: string[] = [];
  let paraStart: number | null = null;
  let paraEnd = 0;
  let paraLines: string[] = [];

  const flushPara = (closed: boolean): void => {
    if (paraStart !== null && paraLines.length > 0) {
      blocks.push({
        kind: "para",
        startOff: visibleStart + paraStart,
        endOff: visibleStart + paraEnd,
        norm: normalizeGuardBlockText(paraLines.join("\n"), true),
        closed,
      });
    }
    paraStart = null;
    paraLines = [];
  };

  while (pos < n) {
    const nl = visible.indexOf("\n", pos);
    const hasNl = nl !== -1;
    const lineEnd = hasNl ? nl : n;
    const line = visible.slice(pos, lineEnd);
    const nextPos = hasNl ? lineEnd + 1 : n;
    const trimmed = line.trim();

    if (!inFence) {
      if (trimmed.startsWith("```")) {
        flushPara(true);
        inFence = true;
        fenceStart = pos;
        fenceBody = [];
      } else if (!trimmed) {
        flushPara(true);
      } else {
        if (paraLines.length > 0 && LIST_ITEM_PREFIX_RE.test(line)) {
          flushPara(true);
        }
        if (paraStart === null) {
          paraStart = pos;
        }
        paraLines.push(line);
        paraEnd = lineEnd;
      }
    } else if (trimmed === "```") {
      blocks.push({
        kind: "code",
        startOff: visibleStart + fenceStart,
        endOff: visibleStart + lineEnd,
        norm: normalizeGuardBlockText(fenceBody.join("\n"), false),
        closed: true,
      });
      inFence = false;
      fenceBody = [];
    } else {
      fenceBody.push(line);
    }
    pos = nextPos;
  }

  if (inFence && fenceBody.length > 0) {
    blocks.push({
      kind: "code",
      startOff: visibleStart + fenceStart,
      endOff: visibleStart + n,
      norm: normalizeGuardBlockText(fenceBody.join("\n"), false),
      closed: false,
    });
  } else {
    flushPara(false);
  }

  const seenParas: string[] = [];
  const seenCodes: string[] = [];
  const seenSentences = new Set<string>();

  for (const block of blocks) {
    if (block.kind === "para") {
      const slice = text.slice(block.startOff, block.endOff);
      let sentStart = 0;
      for (let i = 0; i < slice.length; i++) {
        const ch = slice[i];
        const isTerm =
          (ch === "." || ch === "!" || ch === "?") &&
          (i + 1 === slice.length || /\s/.test(slice[i + 1]));
        const isNl = ch === "\n";
        if (isTerm || isNl || i + 1 === slice.length) {
          const sentEnd = isNl ? i : i + 1;
          const rawSent = slice.slice(sentStart, sentEnd);
          const sentNorm = normalizeGuardBlockText(rawSent, true);
          if (sentNorm.length >= 40) {
            if (seenSentences.has(sentNorm)) {
              const cut = block.startOff + sentStart;
              return text.slice(0, cut).trimEnd().length;
            }
            if (isTerm) {
              seenSentences.add(sentNorm);
            }
          }
          sentStart = i + 1;
        }
      }

      if (block.closed && block.norm.length >= 32) {
        if (seenParas.includes(block.norm)) {
          return text.slice(0, block.startOff).trimEnd().length;
        }
        seenParas.push(block.norm);
      } else if (!block.closed && block.norm.length >= 48) {
        for (const prev of seenParas) {
          if (
            block.norm === prev ||
            (prev.length >= 32 && block.norm.startsWith(prev)) ||
            (block.norm.length >= 64 && prev.startsWith(block.norm))
          ) {
            return text.slice(0, block.startOff).trimEnd().length;
          }
        }
      }
    } else if (block.closed && block.norm.length >= 24) {
      if (seenCodes.includes(block.norm)) {
        return text.slice(0, block.startOff).trimEnd().length;
      }
      seenCodes.push(block.norm);
    } else if (!block.closed && block.norm.length >= 48) {
      for (const prev of seenCodes) {
        if (
          block.norm === prev ||
          (prev.length >= 24 && block.norm.startsWith(prev)) ||
          (block.norm.length >= 64 && prev.startsWith(block.norm))
        ) {
          return text.slice(0, block.startOff).trimEnd().length;
        }
      }
    }
  }
  return null;
}

/**
 * In CODE mode, returns the character offset immediately after the closing ```` ``` ````
 * of the first fenced code block once that closing fence line is complete.
 */
export function findFirstClosedCodeBlockEnd(text: string, atEof = false): number | null {
  const visibleStart = visibleAnswerStartOffset(text);
  if (visibleStart === null) return null;
  const visible = text.slice(visibleStart);
  let pos = 0;
  const n = visible.length;
  let inFence = false;

  while (pos < n) {
    const nl = visible.indexOf("\n", pos);
    const hasNl = nl !== -1;
    const lineEnd = hasNl ? nl : n;
    const line = visible.slice(pos, lineEnd);
    const trimmed = line.trim();
    if (!inFence) {
      if (hasNl && line.includes("```")) {
        inFence = true;
      }
    } else if (trimmed === "```" && (hasNl || atEof)) {
      return visibleStart + lineEnd;
    }
    pos = hasNl ? lineEnd + 1 : n;
  }
  return null;
}

function applyStreamGuardChunk(
  accumulated: string,
  chunk: string,
  mode: CoachMode,
  atEof: boolean,
  onDelta: (delta: string) => void,
): { nextAccumulated: string; stopped: boolean } {
  const prevLen = accumulated.length;
  const combined = accumulated + chunk;

  if (mode === "code") {
    const fenceEnd = findFirstClosedCodeBlockEnd(combined, atEof);
    if (fenceEnd !== null) {
      if (fenceEnd > prevLen) {
        onDelta(combined.slice(prevLen, fenceEnd));
      }
      return { nextAccumulated: combined.slice(0, fenceEnd), stopped: true };
    }
  }

  const repeatCut = detectStreamingRepeat(combined);
  if (repeatCut !== null) {
    if (repeatCut > prevLen) {
      onDelta(combined.slice(prevLen, repeatCut));
    }
    return { nextAccumulated: combined.slice(0, repeatCut), stopped: true };
  }

  onDelta(chunk);
  return { nextAccumulated: combined, stopped: false };
}

export async function verifyCodeFixWith(
  responseText: string,
  compileCheck: (candidateSource: string) => Promise<{ ok: boolean; error?: string }>,
  splice?: CodeSpliceContext,
  validateWgsl?: WgslValidateFn | null,
): Promise<CodeVerifyResult> {
  const candidates = buildCodeFixCandidates(responseText, splice);
  if (candidates.length === 0) {
    return { ok: false, reason: "No Rust code block was found in the response." };
  }
  let lastError = "Suggested code did not compile.";
  for (const candidate of candidates) {
    const res = await compileCheck(candidate);
    if (!res.ok) {
      if (res.error) {
        lastError = res.error;
      }
      continue;
    }
    if (validateWgsl) {
      const wgslDiags = buildWgslDiagnostics(candidate, "sketch.rs", validateWgsl);
      if (wgslDiags.length > 0) {
        const first = wgslDiags[0];
        lastError = `line ${first.line}: [WGSL] ${first.message}`;
        continue;
      }
    }
    const normalized = candidate.endsWith("\n") ? candidate : `${candidate}\n`;
    return { ok: true, code: normalized };
  }
  return { ok: false, reason: lastError };
}

// ---------------------------------------------------------------------------
// Lazy WebLLM runtime loader & backend abstraction
// ---------------------------------------------------------------------------

export interface CoachInitProgress {
  progress: number;
  text: string;
}

export interface CoachStreamOptions {
  modelId: string;
  prompt: AssembledPrompt;
  signal: AbortSignal;
  onDelta: (chunk: string) => void;
  /** Optional hook invoked once when prompt prefill finishes and the first stream chunk arrives. */
  onPrefillDone?: () => void;
  /** Optional pacing hook called between decode chunks so an animating WebGPU canvas can render smoothly. */
  paceDecode?: () => Promise<void>;
}

export interface CoachBackend {
  readonly kind: "webllm" | "remote" | "fake";
  isModelLoaded(modelId: string): boolean;
  activeContextWindow(modelId: string): number;
  hasModelCached(modelId: string): Promise<boolean>;
  loadModel(modelId: string, onProgress: (p: CoachInitProgress) => void): Promise<void>;
  streamChat(opts: CoachStreamOptions): Promise<string>;
  interrupt(): void;
  unload(): Promise<void>;
  removeModel(modelId: string): Promise<void>;
}

interface WebLlmChatOpts {
  context_window_size?: number;
}

export interface WebLlmModelRecord {
  readonly model: string;
  readonly model_id: string;
  readonly model_lib: string;
  readonly model_manifest?: string;
  readonly vram_required_MB?: number;
  readonly low_resource_required?: boolean;
  readonly buffer_size_required_bytes?: number;
  readonly required_features?: string[];
  readonly overrides?: {
    readonly context_window_size?: number;
  };
}

export interface WebLlmAppConfig {
  readonly model_list: ReadonlyArray<WebLlmModelRecord>;
  readonly useIndexedDBCache?: boolean;
  readonly cacheBackend?: string;
}

export function buildCustomWebLlmModelRecords(baseUrl?: string): WebLlmModelRecord[] {
  const effectiveBase = baseUrl !== undefined ? baseUrl : resolveSelfHostedWebLlmBaseUrl();
  const records: WebLlmModelRecord[] = [];
  for (const m of COACH_WEB_MODELS) {
    if (!m.custom) continue;
    const urls = resolveCustomModelUrls(m, effectiveBase);
    if (!urls) continue;
    records.push({
      model: urls.modelUrl,
      model_id: m.id,
      model_lib: urls.modelLibUrl,
      vram_required_MB: m.vramMB,
      low_resource_required: m.custom.lowResourceRequired ?? false,
      ...(m.custom.modelManifest ? { model_manifest: m.custom.modelManifest } : {}),
      ...(m.custom.bufferSizeRequiredBytes !== undefined
        ? { buffer_size_required_bytes: m.custom.bufferSizeRequiredBytes }
        : {}),
      ...(m.custom.requiredFeatures && m.custom.requiredFeatures.length > 0
        ? { required_features: [...m.custom.requiredFeatures] }
        : {}),
      overrides: {
        context_window_size: m.contextWindow,
      },
    });
  }
  return records;
}

export function buildWebLlmAppConfig(
  prebuiltAppConfig: WebLlmAppConfig | undefined,
  baseUrl?: string,
): WebLlmAppConfig | undefined {
  const customRecords = buildCustomWebLlmModelRecords(baseUrl);
  if (customRecords.length === 0) {
    return undefined;
  }
  const customIds = new Set(customRecords.map((r) => r.model_id));
  const prebuiltList = (prebuiltAppConfig?.model_list ?? []).filter(
    (entry) => !customIds.has(entry.model_id),
  );
  return {
    ...(prebuiltAppConfig ?? {}),
    model_list: [...customRecords, ...prebuiltList],
  };
}

interface WebLlmWorkerLike {
  postMessage(message: unknown): void;
  terminate(): void;
}

interface WebLlmEngineInitOpts {
  initProgressCallback?: (report: { progress: number; text: string }) => void;
  appConfig?: WebLlmAppConfig;
}

interface WebLlmModuleShape {
  prebuiltAppConfig?: WebLlmAppConfig;
  CreateMLCEngine(
    modelId: string,
    opts?: WebLlmEngineInitOpts,
    chatOpts?: WebLlmChatOpts,
  ): Promise<WebLlmEngineShape>;
  CreateWebWorkerMLCEngine?(
    worker: WebLlmWorkerLike,
    modelId: string,
    opts?: WebLlmEngineInitOpts,
    chatOpts?: WebLlmChatOpts,
  ): Promise<WebLlmEngineShape>;
  hasModelInCache(modelId: string, appConfig?: WebLlmAppConfig): Promise<boolean>;
  deleteModelAllInfoInCache(modelId: string, appConfig?: WebLlmAppConfig): Promise<void>;
}

interface WebLlmEngineShape {
  chat: {
    completions: {
      create(req: {
        messages: Array<{ role: "system" | "user" | "assistant"; content: string }>;
        stream: true;
        temperature: number;
        frequency_penalty?: number;
        extra_body?: { enable_thinking?: boolean };
      }): Promise<
        AsyncIterable<{
          choices?: Array<{
            delta?: { content?: string | null; reasoning_content?: string | null };
          }>;
        }>
      >;
    };
  };
  interruptGenerate(): void;
  unload(): Promise<void>;
}

let cachedWebLlmModule: WebLlmModuleShape | null = null;
let customWebLlmImporter: (() => Promise<WebLlmModuleShape>) | null = null;
let customWorkerFactory: (() => WebLlmWorkerLike) | null = null;

export function isWebLlmRuntimeLoaded(): boolean {
  return cachedWebLlmModule !== null;
}

export function resetWebLlmRuntimeStateForTest(): void {
  cachedWebLlmModule = null;
  customWebLlmImporter = null;
  customWorkerFactory = null;
}

export function setWebLlmImporterForTest(
  importer: (() => Promise<WebLlmModuleShape>) | null,
): void {
  customWebLlmImporter = importer;
}

export function setCoachWorkerFactoryForTest(
  factory: (() => WebLlmWorkerLike) | null,
): void {
  customWorkerFactory = factory;
}

/**
 * Lazily loads `@mlc-ai/web-llm@0.2.89` from the pinned CDN ESM URL ONLY after
 * user opt-in, caching the single self-contained module in a dedicated on-demand
 * Cache API bucket (`hipparchia-coach-runtime-v1`) so offline PWA reloads work
 * without ever precaching WebLLM in the base PWA shell.
 */
export async function loadWebLlmRuntime(): Promise<WebLlmModuleShape> {
  if (cachedWebLlmModule) return cachedWebLlmModule;
  if (customWebLlmImporter) {
    cachedWebLlmModule = await customWebLlmImporter();
    return cachedWebLlmModule;
  }

  let mod: unknown;
  if (typeof caches !== "undefined" && typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
    try {
      const cache = await caches.open(WEBLLM_RUNTIME_CACHE);
      let resp = await cache.match(WEBLLM_MODULE_URL);
      if (!resp) {
        const fetched = await fetch(WEBLLM_MODULE_URL, { mode: "cors" });
        if (!fetched.ok) {
          throw new Error(`HTTP ${fetched.status} loading WebLLM runtime`);
        }
        await cache.put(WEBLLM_MODULE_URL, fetched.clone());
        resp = fetched;
      }
      const source = await resp.text();
      const blob = new Blob([source], { type: "text/javascript" });
      const blobUrl = URL.createObjectURL(blob);
      try {
        mod = await import(/* @vite-ignore */ blobUrl);
      } finally {
        URL.revokeObjectURL(blobUrl);
      }
    } catch {
      // Fallback to direct pinned ESM import if Cache API / Blob import is blocked.
      mod = await import(/* @vite-ignore */ WEBLLM_MODULE_URL);
    }
  } else {
    mod = await import(/* @vite-ignore */ WEBLLM_MODULE_URL);
  }

  cachedWebLlmModule = mod as WebLlmModuleShape;
  return cachedWebLlmModule;
}

function isContextOrMemoryInitError(err: unknown): boolean {
  const lower = String(err ?? "").toLowerCase();
  return (
    lower.includes("devicelost") ||
    lower.includes("device lost") ||
    lower.includes("out of memory") ||
    lower.includes("oom") ||
    lower.includes("allocation") ||
    lower.includes("createbuffer") ||
    lower.includes("context_window_size") ||
    lower.includes("windowsize")
  );
}

export class WebLlmCoachBackend implements CoachBackend {
  readonly kind = "webllm" as const;
  private engine: WebLlmEngineShape | null = null;
  private worker: WebLlmWorkerLike | null = null;
  private loadedModelId: string | null = null;
  private loadedContextWindow: number | null = null;
  private readonly selfHostedBaseUrl?: string;

  constructor(opts?: { selfHostedBaseUrl?: string }) {
    this.selfHostedBaseUrl = opts?.selfHostedBaseUrl;
  }

  private resolveBaseUrl(): string {
    return this.selfHostedBaseUrl !== undefined
      ? this.selfHostedBaseUrl
      : resolveSelfHostedWebLlmBaseUrl();
  }

  private getAppConfig(webllm: WebLlmModuleShape): WebLlmAppConfig | undefined {
    return buildWebLlmAppConfig(webllm.prebuiltAppConfig, this.resolveBaseUrl());
  }

  isModelLoaded(modelId: string): boolean {
    return this.engine !== null && this.loadedModelId === modelId;
  }

  activeContextWindow(modelId: string): number {
    if (this.engine !== null && this.loadedModelId === modelId && this.loadedContextWindow !== null) {
      return this.loadedContextWindow;
    }
    return resolveTargetContextWindow(findCoachModel(modelId, this.resolveBaseUrl()));
  }

  async hasModelCached(modelId: string): Promise<boolean> {
    // Do NOT load WebLLM just to check cache before opt-in; only check if already loaded.
    if (!cachedWebLlmModule) return false;
    try {
      const appConfig = this.getAppConfig(cachedWebLlmModule);
      return appConfig
        ? await cachedWebLlmModule.hasModelInCache(modelId, appConfig)
        : await cachedWebLlmModule.hasModelInCache(modelId);
    } catch {
      return false;
    }
  }

  private createWorkerIfSupported(webllm: WebLlmModuleShape): WebLlmWorkerLike | null {
    if (typeof webllm.CreateWebWorkerMLCEngine !== "function") {
      return null;
    }
    if (customWorkerFactory) {
      return customWorkerFactory();
    }
    if (typeof Worker !== "function") {
      return null;
    }
    try {
      return new Worker(new URL("./coach_worker.js", import.meta.url), { type: "module" });
    } catch {
      return null;
    }
  }

  private terminateWorker(): void {
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // Ignore termination errors.
      }
      this.worker = null;
    }
  }

  private async createEngine(
    webllm: WebLlmModuleShape,
    modelId: string,
    engineOpts: WebLlmEngineInitOpts,
    contextWindowSize: number,
  ): Promise<WebLlmEngineShape> {
    const worker = this.createWorkerIfSupported(webllm);
    if (worker && typeof webllm.CreateWebWorkerMLCEngine === "function") {
      this.worker = worker;
      try {
        return await webllm.CreateWebWorkerMLCEngine(worker, modelId, engineOpts, {
          context_window_size: contextWindowSize,
        });
      } catch (err) {
        this.terminateWorker();
        throw err;
      }
    }
    return webllm.CreateMLCEngine(modelId, engineOpts, {
      context_window_size: contextWindowSize,
    });
  }

  async loadModel(modelId: string, onProgress: (p: CoachInitProgress) => void): Promise<void> {
    if (this.engine && this.loadedModelId === modelId) {
      onProgress({ progress: 1, text: "Model ready." });
      return;
    }
    if (this.engine) {
      await this.unload();
    }
    onProgress({ progress: 0.02, text: `Loading WebLLM ${WEBLLM_VERSION}...` });
    const webllm = await loadWebLlmRuntime();
    const baseUrl = this.resolveBaseUrl();
    const model = findCoachModel(modelId, baseUrl);
    const targetContextWindow = resolveTargetContextWindow(model);
    const appConfig = this.getAppConfig(webllm);
    const engineOpts: WebLlmEngineInitOpts = {
      initProgressCallback: (report: { progress: number; text: string }) => {
        onProgress({
          progress: Number.isFinite(report.progress) ? report.progress : 0,
          text: report.text || "Downloading model weights...",
        });
      },
      ...(appConfig ? { appConfig } : {}),
    };

    try {
      this.engine = await this.createEngine(webllm, modelId, engineOpts, targetContextWindow);
      this.loadedModelId = modelId;
      this.loadedContextWindow = targetContextWindow;
    } catch (err) {
      if (
        targetContextWindow > model.fallbackContextWindow &&
        isContextOrMemoryInitError(err)
      ) {
        onProgress({
          progress: 0.1,
          text: `Retrying with ${model.fallbackContextWindow} context window...`,
        });
        this.engine = await this.createEngine(
          webllm,
          modelId,
          engineOpts,
          model.fallbackContextWindow,
        );
        this.loadedModelId = modelId;
        this.loadedContextWindow = model.fallbackContextWindow;
        return;
      }
      throw err;
    }
  }

  async streamChat(opts: CoachStreamOptions): Promise<string> {
    if (!this.engine || this.loadedModelId !== opts.modelId) {
      throw new Error("Local model is not loaded yet.");
    }
    const messages: Array<{ role: "system" | "user" | "assistant"; content: string }> = [
      { role: "system", content: opts.prompt.systemPrompt },
      ...opts.prompt.historyMessages.map((m) => ({ role: m.role, content: m.content })),
      { role: "user", content: opts.prompt.userPrompt },
    ];
    const model = findCoachModel(opts.modelId, this.resolveBaseUrl());
    const disableThinking =
      model.id === opts.modelId && model.supportsThinking !== undefined
        ? model.supportsThinking
        : isThinkingCapableModel(opts.modelId);
    const req: {
      messages: Array<{ role: "system" | "user" | "assistant"; content: string }>;
      stream: true;
      temperature: number;
      frequency_penalty?: number;
      extra_body?: { enable_thinking?: boolean };
    } = {
      messages,
      stream: true,
      temperature: 0.2,
      frequency_penalty: COACH_FREQUENCY_PENALTY,
    };
    if (disableThinking) {
      req.extra_body = { enable_thinking: false };
    }

    const stream = await this.engine.chat.completions.create(req);

    let accumulated = "";
    let sawReasoningContent = false;
    let notifiedPrefillDone = false;
    for await (const chunk of stream) {
      if (!notifiedPrefillDone) {
        notifiedPrefillDone = true;
        opts.onPrefillDone?.();
      }
      if (opts.signal.aborted) {
        this.interrupt();
        break;
      }
      const deltaObj = chunk.choices?.[0]?.delta;
      if (deltaObj?.reasoning_content) {
        sawReasoningContent = true;
      }
      const delta = deltaObj?.content ?? "";
      if (delta) {
        const guarded = applyStreamGuardChunk(
          accumulated,
          delta,
          opts.prompt.mode,
          false,
          opts.onDelta,
        );
        accumulated = guarded.nextAccumulated;
        if (guarded.stopped) {
          this.interrupt();
          break;
        }
      }
      if (opts.paceDecode && !opts.signal.aborted) {
        await opts.paceDecode();
      }
    }
    if (!opts.signal.aborted && accumulated.trim().length === 0 && sawReasoningContent) {
      throw new Error(
        "The model returned only hidden reasoning tokens and no visible answer.",
      );
    }
    return accumulated;
  }

  interrupt(): void {
    try {
      this.engine?.interruptGenerate();
    } catch {
      // Ignore if no active generation.
    }
  }

  async unload(): Promise<void> {
    if (this.engine) {
      try {
        await this.engine.unload();
      } catch {
        // Ignore unload errors.
      }
      this.engine = null;
      this.loadedModelId = null;
      this.loadedContextWindow = null;
    }
    this.terminateWorker();
  }

  async removeModel(modelId: string): Promise<void> {
    await this.unload();
    if (cachedWebLlmModule) {
      try {
        const appConfig = this.getAppConfig(cachedWebLlmModule);
        if (appConfig) {
          await cachedWebLlmModule.deleteModelAllInfoInCache(modelId, appConfig);
        } else {
          await cachedWebLlmModule.deleteModelAllInfoInCache(modelId);
        }
      } catch {
        // Ignore cache deletion error if not present.
      }
    }
    // Also clean up any WebLLM Cache API buckets and the lazily cached runtime module.
    if (typeof caches !== "undefined") {
      try {
        const names = await caches.keys();
        for (const name of names) {
          if (name === WEBLLM_RUNTIME_CACHE || name.startsWith("webllm/")) {
            await caches.delete(name);
          }
        }
      } catch {
        // Ignore Cache API errors.
      }
    }
    cachedWebLlmModule = null;
  }
}

// ---------------------------------------------------------------------------
// Remote OpenAI-compatible server backend (never imports or loads WebLLM)
// ---------------------------------------------------------------------------

export interface PageLocationLike {
  readonly protocol: string;
  readonly hostname: string;
}

export interface ValidatedWebEndpoint {
  readonly ok: true;
  readonly baseUrl: string;
  readonly protocol: "http:" | "https:";
  readonly hostname: string;
  /** Normalized lowercase host key (`host` or `host:port`, default port omitted). */
  readonly hostKey: string;
  readonly isLoopback: boolean;
}

export type WebEndpointValidationResult =
  | ValidatedWebEndpoint
  | { readonly ok: false; readonly error: string };

export interface CfAccessCredentials {
  readonly hostKey: string;
  readonly clientId: string;
  readonly clientSecret: string;
}

export interface RemoteModelsResult {
  readonly models: string[];
  readonly contextWindows: Map<string, number>;
}

/**
 * Returns true when `hostname` refers to a loopback address (`localhost`,
 * `*.localhost`, `127.0.0.0/8`, or `::1`).
 */
export function isLoopbackHostname(hostname: string): boolean {
  const clean = hostname.trim().replace(/^\[|\]$/g, "").replace(/\.$/, "").toLowerCase();
  if (!clean) return false;
  if (clean === "localhost" || clean.endsWith(".localhost")) {
    return true;
  }
  if (clean === "::1" || clean === "0:0:0:0:0:0:0:1") {
    return true;
  }
  const v4 = clean.split(".");
  if (v4.length === 4 && v4.every((part) => /^\d+$/.test(part) && Number(part) >= 0 && Number(part) <= 255)) {
    return Number(v4[0]) === 127;
  }
  return false;
}

export const COACH_MODES_LEGEND = "HINT nudges · EXPLAIN explains · CODE fixes";

/**
 * Returns the short one-line Coach intro copy for the selected engine and server URL.
 */
export function coachIntroCopy(engine: CoachEngineKind, endpointUrl: string): string {
  if (engine === "webllm") {
    return "Runs on this device. Your code stays here.";
  }
  const trimmed = endpointUrl.trim();
  if (trimmed) {
    try {
      const parsed = new URL(trimmed);
      if ((parsed.protocol === "http:" || parsed.protocol === "https:") && parsed.hostname) {
        if (isLoopbackHostname(parsed.hostname)) {
          return "Runs on this device. Your code stays here.";
        }
        return `Uses ${parsed.host.toLowerCase()}. Your code is sent there.`;
      }
    } catch {
      // Incomplete URL while typing; fall through to generic remote copy.
    }
  }
  return "Uses your server. Your code is sent there.";
}

/**
 * One-time confirmation notice shown before sending sketch code to a remote host.
 */
export function remoteHostNoticeMessage(hostKey: string): string {
  return `Your sketch code and questions will be sent to ${hostKey}. Only use servers you trust.`;
}

/**
 * Parses a persisted trusted-host list from browser storage (JSON array or comma-separated).
 */
export function parseTrustedRemoteHosts(raw: string | null): Set<string> {
  const out = new Set<string>();
  if (!raw || !raw.trim()) return out;
  const trimmed = raw.trim();
  if (trimmed.startsWith("[")) {
    try {
      const parsed = JSON.parse(trimmed) as unknown;
      if (Array.isArray(parsed)) {
        for (const item of parsed) {
          if (typeof item === "string" && item.trim()) {
            out.add(item.trim().toLowerCase());
          }
        }
        return out;
      }
    } catch {
      // Fall through to comma-separated parsing.
    }
  }
  for (const part of trimmed.split(",")) {
    const clean = part.trim().toLowerCase();
    if (clean) out.add(clean);
  }
  return out;
}

export function serializeTrustedRemoteHosts(hosts: ReadonlySet<string>): string {
  const sorted = Array.from(hosts)
    .map((h) => h.trim().toLowerCase())
    .filter((h) => h.length > 0)
    .sort();
  return JSON.stringify(sorted);
}

/**
 * Validates a remote OpenAI-compatible server URL for the web editor:
 * - Requires `https://` when the editor is served over HTTPS (explaining mixed-content).
 * - Allows `http://` only when the editor is served from localhost for development.
 * - Normalizes bare origins (e.g. `https://ollama.example.com`) to `/v1`.
 */
export function validateWebRemoteEndpoint(
  rawEndpoint: string,
  pageLocation?: PageLocationLike,
): WebEndpointValidationResult {
  const trimmed = rawEndpoint.trim();
  if (!trimmed) {
    return { ok: false, error: "Server URL cannot be empty." };
  }
  if (/\s/.test(trimmed)) {
    return { ok: false, error: "Invalid server URL: URL cannot contain whitespace." };
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return {
      ok: false,
      error: "Invalid server URL. Enter a full https:// (or http:// on localhost) URL, e.g. https://ollama.example.com/v1.",
    };
  }

  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    return {
      ok: false,
      error: `Only https:// or http:// server URLs are supported; got '${parsed.protocol}'.`,
    };
  }
  if (parsed.username || parsed.password) {
    return { ok: false, error: "Server URL cannot contain embedded credentials." };
  }
  if (parsed.search || parsed.hash) {
    return { ok: false, error: "Server URL cannot include query strings or fragments." };
  }

  const loc: PageLocationLike = pageLocation ??
    (typeof window !== "undefined" && window.location
      ? { protocol: window.location.protocol, hostname: window.location.hostname }
      : { protocol: "https:", hostname: "timrodenbroeker.github.io" });

  const isPageHttps = loc.protocol.toLowerCase() === "https:";
  const isPageLocalhost = isLoopbackHostname(loc.hostname);

  if (parsed.protocol === "http:") {
    if (isPageHttps) {
      return {
        ok: false,
        error:
          "Plain http:// servers are blocked when the editor is served over HTTPS (browsers block mixed content). Use an https:// server URL, or run the editor locally on http://localhost for development.",
      };
    }
    if (!isPageLocalhost) {
      return {
        ok: false,
        error:
          "Plain http:// model servers are only allowed when the editor is served from localhost for development. Use an https:// server URL.",
      };
    }
  }

  const hostKey = parsed.host.toLowerCase();
  const hostname = parsed.hostname.toLowerCase();
  const cleanPath = parsed.pathname.replace(/\/+$/, "");
  const normalizedPath = cleanPath.length === 0 ? "/v1" : cleanPath;
  const baseUrl = `${parsed.protocol}//${hostKey}${normalizedPath}`;

  return {
    ok: true,
    baseUrl,
    protocol: parsed.protocol,
    hostname,
    hostKey,
    isLoopback: isLoopbackHostname(hostname),
  };
}

/**
 * Returns Cloudflare Access headers ONLY when both ID and Secret are non-empty,
 * contain no CR/LF characters, and `creds.hostKey` matches `targetHostKey`.
 */
export function buildCfAccessHeadersForHost(
  creds: CfAccessCredentials | null | undefined,
  targetHostKey: string,
): Record<string, string> {
  if (!creds) return {};
  const boundHost = creds.hostKey.trim().toLowerCase();
  const target = targetHostKey.trim().toLowerCase();
  const clientId = creds.clientId.trim();
  const clientSecret = creds.clientSecret.trim();
  if (
    !boundHost ||
    boundHost !== target ||
    !clientId ||
    !clientSecret ||
    /[\r\n]/.test(clientId) ||
    /[\r\n]/.test(clientSecret)
  ) {
    return {};
  }
  return {
    "CF-Access-Client-Id": clientId,
    "CF-Access-Client-Secret": clientSecret,
  };
}

function extractModelContextWindow(item: Record<string, unknown>): number | null {
  const meta =
    item.meta && typeof item.meta === "object"
      ? (item.meta as Record<string, unknown>)
      : null;
  const candidates = [
    item.n_ctx,
    meta?.n_ctx,
    item.context_length,
    item.max_model_len,
    item.max_context_length,
    item.context_window,
    meta?.context_length,
  ];
  for (const val of candidates) {
    if (typeof val === "number" && Number.isFinite(val) && val >= 512) {
      return Math.min(262_144, Math.floor(val));
    }
  }
  return null;
}

function looksLikeHtmlAuthGate(contentType: string, body: string): boolean {
  const ct = contentType.toLowerCase();
  const trimmed = body.trimStart().toLowerCase();
  return (
    ct.includes("text/html") ||
    trimmed.startsWith("<!doctype html") ||
    trimmed.startsWith("<html") ||
    trimmed.includes("cloudflareaccess.com") ||
    trimmed.includes("cloudflare access")
  );
}

export interface RemoteCoachBackendOptions {
  endpoint?: string;
  trustedHosts?: Set<string>;
  cfAccess?: CfAccessCredentials | null;
  pageLocation?: PageLocationLike;
  fetchFn?: typeof fetch;
}

/**
 * OpenAI-compatible remote server backend for the web editor.
 * Never imports or loads WebLLM. Enforces HTTPS-only on HTTPS pages,
 * per-host user confirmation before any request, and host-scoped optional
 * Cloudflare Access service-token headers.
 */
export class RemoteCoachBackend implements CoachBackend {
  readonly kind = "remote" as const;
  private endpoint: string;
  private trustedHosts: Set<string>;
  private cfAccess: CfAccessCredentials | null;
  private pageLocation?: PageLocationLike;
  private fetchFn: typeof fetch;
  private availableModels: string[] = [];
  private modelContextWindows = new Map<string, number>();
  private activeAbort: AbortController | null = null;

  constructor(opts: RemoteCoachBackendOptions = {}) {
    this.endpoint = opts.endpoint ?? "";
    this.trustedHosts = opts.trustedHosts ?? new Set<string>();
    this.cfAccess = opts.cfAccess ?? null;
    this.pageLocation = opts.pageLocation;
    this.fetchFn =
      opts.fetchFn ??
      ((input: RequestInfo | URL, init?: RequestInit) => globalThis.fetch(input, init));
  }

  getEndpoint(): string {
    return this.endpoint;
  }

  setEndpoint(endpoint: string): void {
    const trimmed = endpoint.trim();
    if (trimmed !== this.endpoint) {
      this.endpoint = trimmed;
      this.availableModels = [];
      this.modelContextWindows.clear();
    }
  }

  setTrustedHosts(hosts: Set<string>): void {
    this.trustedHosts = hosts;
  }

  trustHost(hostKey: string): void {
    const clean = hostKey.trim().toLowerCase();
    if (clean) {
      this.trustedHosts.add(clean);
    }
  }

  isHostTrusted(hostKey: string): boolean {
    return this.trustedHosts.has(hostKey.trim().toLowerCase());
  }

  setCfAccess(creds: CfAccessCredentials | null): void {
    this.cfAccess = creds;
  }

  getAvailableModels(): string[] {
    return [...this.availableModels];
  }

  validateEndpoint(rawEndpoint = this.endpoint): WebEndpointValidationResult {
    return validateWebRemoteEndpoint(rawEndpoint, this.pageLocation);
  }

  private assertConfirmedEndpoint(rawEndpoint = this.endpoint): ValidatedWebEndpoint {
    const res = this.validateEndpoint(rawEndpoint);
    if (!res.ok) {
      throw new Error(res.error);
    }
    if (!this.trustedHosts.has(res.hostKey)) {
      throw new Error(
        `Confirmation required before sending sketch code to remote host '${res.hostKey}'.`,
      );
    }
    return res;
  }

  isModelLoaded(modelId: string): boolean {
    if (!modelId.trim()) return false;
    const res = this.validateEndpoint();
    return res.ok && this.trustedHosts.has(res.hostKey);
  }

  activeContextWindow(modelId: string): number {
    return this.modelContextWindows.get(modelId.trim()) ?? DEFAULT_COACH_CONTEXT_WINDOW;
  }

  async hasModelCached(_modelId: string): Promise<boolean> {
    return false;
  }

  async loadModel(_modelId: string, onProgress: (p: CoachInitProgress) => void): Promise<void> {
    // Remote server requires no WebLLM download or browser weights.
    this.assertConfirmedEndpoint();
    onProgress({ progress: 1, text: "Remote server ready." });
  }

  async fetchModels(rawEndpoint = this.endpoint): Promise<RemoteModelsResult> {
    const validated = this.assertConfirmedEndpoint(rawEndpoint);
    const cfHeaders = buildCfAccessHeadersForHost(this.cfAccess, validated.hostKey);
    const hasCfAuth = Object.keys(cfHeaders).length > 0;
    const url = `${validated.baseUrl}/models`;

    let resp: Response;
    try {
      resp = await this.fetchFn(url, {
        method: "GET",
        mode: "cors",
        redirect: hasCfAuth ? "manual" : "follow",
        headers: {
          Accept: "application/json",
          ...cfHeaders,
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new Error(`Remote server request failed (${validated.baseUrl}/models): ${msg}`);
    }

    if (resp.type === "opaqueredirect" || (resp.status >= 300 && resp.status < 400)) {
      throw new Error(
        `Remote server at ${validated.baseUrl} returned an authentication redirect (opaque redirect / HTTP ${resp.status}; possible Cloudflare Access).`,
      );
    }
    if (!resp.ok) {
      const detail = (await resp.text().catch(() => "")).trim();
      throw new Error(
        detail
          ? `Remote server at ${validated.baseUrl} returned HTTP ${resp.status} for /models: ${detail}`
          : `Remote server at ${validated.baseUrl} returned HTTP ${resp.status} for /models.`,
      );
    }

    const contentType = resp.headers.get("content-type") ?? "";
    const body = await resp.text();
    if (looksLikeHtmlAuthGate(contentType, body)) {
      throw new Error(
        `Remote server at ${validated.baseUrl} returned an HTML authentication gate instead of /models JSON (possible Cloudflare Access).`,
      );
    }

    let parsed: { data?: unknown };
    try {
      parsed = JSON.parse(body) as { data?: unknown };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new Error(`Unexpected /models JSON from ${validated.baseUrl}: ${msg}`);
    }

    const ids = new Set<string>();
    const contextWindows = new Map<string, number>();
    if (Array.isArray(parsed.data)) {
      for (const rawItem of parsed.data) {
        if (!rawItem || typeof rawItem !== "object") continue;
        const item = rawItem as Record<string, unknown>;
        const id = typeof item.id === "string" ? item.id.trim() : "";
        if (!id) continue;
        ids.add(id);
        const ctx = extractModelContextWindow(item);
        if (ctx !== null) {
          contextWindows.set(id, ctx);
        }
      }
    }

    const sorted = Array.from(ids).sort();
    this.availableModels = sorted;
    this.modelContextWindows = contextWindows;
    return { models: sorted, contextWindows };
  }

  async streamChat(opts: CoachStreamOptions): Promise<string> {
    const validated = this.assertConfirmedEndpoint();
    const modelId = opts.modelId.trim();
    if (!modelId) {
      throw new Error("No model selected. Pick a model from your remote server first.");
    }

    const messages: Array<{ role: "system" | "user" | "assistant"; content: string }> = [
      { role: "system", content: opts.prompt.systemPrompt },
      ...opts.prompt.historyMessages.map((m) => ({ role: m.role, content: m.content })),
      { role: "user", content: opts.prompt.userPrompt },
    ];

    const disableThinking = isThinkingCapableModel(modelId);
    const payload: Record<string, unknown> = {
      model: modelId,
      stream: true,
      temperature: 0.2,
      frequency_penalty: COACH_FREQUENCY_PENALTY,
      messages,
    };
    if (opts.prompt.contextWindow > 0) {
      payload.options = { num_ctx: opts.prompt.contextWindow };
    }
    if (disableThinking) {
      payload.chat_template_kwargs = { enable_thinking: false };
      payload.reasoning_effort = "none";
    }

    const cfHeaders = buildCfAccessHeadersForHost(this.cfAccess, validated.hostKey);
    const hasCfAuth = Object.keys(cfHeaders).length > 0;
    const url = `${validated.baseUrl}/chat/completions`;

    const localAbort = new AbortController();
    this.activeAbort = localAbort;
    const onExternalAbort = (): void => localAbort.abort();
    opts.signal.addEventListener("abort", onExternalAbort, { once: true });

    try {
      let resp: Response;
      try {
        resp = await this.fetchFn(url, {
          method: "POST",
          mode: "cors",
          redirect: hasCfAuth ? "manual" : "follow",
          headers: {
            "Content-Type": "application/json",
            Accept: "text/event-stream, application/json",
            ...cfHeaders,
          },
          body: JSON.stringify(payload),
          signal: localAbort.signal,
        });
      } catch (err) {
        if (opts.signal.aborted || localAbort.signal.aborted) {
          return "";
        }
        const msg = err instanceof Error ? err.message : String(err);
        throw new Error(`Remote server request failed (${validated.baseUrl}/chat/completions): ${msg}`);
      }

      if (resp.type === "opaqueredirect" || (resp.status >= 300 && resp.status < 400)) {
        throw new Error(
          `Remote server at ${validated.baseUrl} returned an authentication redirect (opaque redirect / HTTP ${resp.status}; possible Cloudflare Access).`,
        );
      }
      if (!resp.ok) {
        const detail = (await resp.text().catch(() => "")).trim();
        throw new Error(
          detail
            ? `Remote server at ${validated.baseUrl} returned HTTP ${resp.status} for model '${modelId}': ${detail}`
            : `Remote server at ${validated.baseUrl} returned HTTP ${resp.status} for model '${modelId}'.`,
        );
      }

      const contentType = (resp.headers.get("content-type") ?? "").toLowerCase();
      if (contentType.includes("text/html")) {
        throw new Error(
          `Remote server at ${validated.baseUrl} returned an HTML authentication gate instead of a chat stream (possible Cloudflare Access).`,
        );
      }

      let accumulated = "";
      let sawReasoningContent = false;
      let stoppedByGuard = false;

      const handleParsedChunk = (parsed: unknown, atEof = false): boolean => {
        if (!parsed || typeof parsed !== "object") return false;
        const choices = (parsed as { choices?: unknown }).choices;
        if (!Array.isArray(choices) || choices.length === 0) return false;
        const first = choices[0] as {
          delta?: { content?: string | null; reasoning_content?: string | null };
          message?: { content?: string | null; reasoning_content?: string | null };
        };
        if (first.delta?.reasoning_content || first.message?.reasoning_content) {
          sawReasoningContent = true;
        }
        const piece = first.delta?.content ?? first.message?.content ?? "";
        if (piece) {
          const guarded = applyStreamGuardChunk(
            accumulated,
            piece,
            opts.prompt.mode,
            atEof,
            opts.onDelta,
          );
          accumulated = guarded.nextAccumulated;
          if (guarded.stopped) {
            stoppedByGuard = true;
            localAbort.abort();
            return true;
          }
        }
        return false;
      };

      if (contentType.includes("application/json") && !contentType.includes("event-stream")) {
        const rawText = await resp.text();
        try {
          handleParsedChunk(JSON.parse(rawText), true);
        } catch {
          // Ignore malformed JSON body.
        }
        if (!opts.signal.aborted && accumulated.trim().length === 0 && sawReasoningContent) {
          throw new Error(
            "The model returned only hidden reasoning tokens and no visible answer.",
          );
        }
        return accumulated;
      }

      const processLine = (line: string): boolean => {
        const trimmed = line.trim();
        if (!trimmed || trimmed.startsWith(":")) return false;
        let data: string;
        if (trimmed.startsWith("data:")) {
          data = trimmed.slice(5).trim();
        } else if (trimmed.startsWith("{")) {
          data = trimmed;
        } else {
          return false;
        }
        if (data === "[DONE]") {
          return true;
        }
        try {
          if (handleParsedChunk(JSON.parse(data), false)) {
            return true;
          }
        } catch {
          // Ignore non-JSON keepalive lines.
        }
        return false;
      };

      if (resp.body && typeof resp.body.getReader === "function") {
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let done = false;
        while (!done) {
          if (opts.signal.aborted || localAbort.signal.aborted) {
            try {
              await reader.cancel();
            } catch {
              // Ignore cancel errors.
            }
            break;
          }
          const chunk = await reader.read();
          if (chunk.done) break;
          buffer += decoder.decode(chunk.value, { stream: true });
          let nl = buffer.indexOf("\n");
          while (nl !== -1) {
            const line = buffer.slice(0, nl);
            buffer = buffer.slice(nl + 1);
            if (processLine(line)) {
              done = true;
              break;
            }
            nl = buffer.indexOf("\n");
          }
          if (stoppedByGuard) {
            try {
              await reader.cancel();
            } catch {
              // Ignore cancel errors.
            }
            break;
          }
        }
        buffer += decoder.decode();
        if (!done && buffer.trim()) {
          for (const line of buffer.split("\n")) {
            if (processLine(line)) break;
          }
        }
      } else {
        const fullText = await resp.text();
        for (const line of fullText.split("\n")) {
          if (processLine(line)) break;
        }
      }

      if (!opts.signal.aborted && accumulated.trim().length === 0 && sawReasoningContent) {
        throw new Error(
          "The model returned only hidden reasoning tokens and no visible answer.",
        );
      }
      return accumulated;
    } finally {
      opts.signal.removeEventListener("abort", onExternalAbort);
      if (this.activeAbort === localAbort) {
        this.activeAbort = null;
      }
    }
  }

  interrupt(): void {
    if (this.activeAbort) {
      this.activeAbort.abort();
      this.activeAbort = null;
    }
  }

  async unload(): Promise<void> {
    this.interrupt();
  }

  async removeModel(_modelId: string): Promise<void> {
    this.interrupt();
    this.availableModels = [];
    this.modelContextWindows.clear();
  }
}

/**
 * Deterministic fake backend for unit tests and headless browser checks where
 * WebGPU or model weights are unavailable. Never hits the network.
 */
export class FakeCoachBackend implements CoachBackend {
  readonly kind = "fake" as const;
  private loadedModel: string | null = null;
  private responder: (opts: CoachStreamOptions) => string[];
  private contextWindowOverride?: number;

  constructor(
    responder: (opts: CoachStreamOptions) => string[],
    contextWindowOverride?: number,
  ) {
    this.responder = responder;
    this.contextWindowOverride = contextWindowOverride;
  }

  isModelLoaded(modelId: string): boolean {
    return this.loadedModel === modelId;
  }

  activeContextWindow(modelId: string): number {
    return this.contextWindowOverride ?? findCoachModel(modelId).contextWindow;
  }

  async hasModelCached(_modelId: string): Promise<boolean> {
    return false;
  }

  async loadModel(modelId: string, onProgress: (p: CoachInitProgress) => void): Promise<void> {
    onProgress({ progress: 0.5, text: `Loading ${modelId} (local test backend)...` });
    this.loadedModel = modelId;
    onProgress({ progress: 1, text: "Ready." });
  }

  async streamChat(opts: CoachStreamOptions): Promise<string> {
    const chunks = this.responder(opts);
    let out = "";
    for (const chunk of chunks) {
      if (opts.signal.aborted) break;
      out += chunk;
      opts.onDelta(chunk);
      await Promise.resolve();
    }
    return out;
  }

  interrupt(): void {
    // Handled via AbortSignal.
  }

  async unload(): Promise<void> {
    this.loadedModel = null;
  }

  async removeModel(_modelId: string): Promise<void> {
    this.loadedModel = null;
  }
}
