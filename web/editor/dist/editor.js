import { initHipparchia, loadSketch, validate_compute_wgsl_shader_with_bindings, validate_render_wgsl_shader_with_bindings, validate_wgsl_shader, } from "../../pkg/dist/index.js";
import { applyCompletionInsert, buildWgslDiagnostics, extractWgslBlocks, kindBadge, lookupDocAtCursor, mergeDiagnostics, queryCompletions, } from "./autocomplete.js";
import { assembleCoachPrompt, checkStorageForModel, coachIntroCopy, defaultCoachModel, detectWebGpuSupport, FakeCoachBackend, findCoachModel, resolveInitialCoachModel, formatCoachError, formatCodeDiffSummary, formatCodeRationale, formatExplainResponse, formatHintResponse, formatHistoryUserText, formatSizeMB, formatUserTurnLabel, getAvailableCoachModels, isWebLlmRuntimeLoaded, mdBlockKey, parseAiPolicy, parseCoachMarkdown, parseTrustedRemoteHosts, RemoteCoachBackend, remoteHostNoticeMessage, renderMdBlockToHtml, resolveSelfHostedWebLlmBaseUrl, serializeTrustedRemoteHosts, splitThinkingOutput, verifyCodeFixWith, WebLlmCoachBackend, } from "./coach.js";
import { appendSketchMacro, detectMissingSketchMacro, hasMissingMainError, lineColToOffset, offsetToLineCol, parseRustcDiagnostics, } from "./diagnostics.js";
import { computeOutputDimensions, computeOutputFrameCount, defaultGifOptimizeOptions, delayCsForSpeed, effectiveSpeedMultiplier, GifOptimizeWorkerClient, isDefaultGifOptimizeOptions, normalizeGifOptimizeOptions, parseTargetSizeKb, scaleDelayCsForFrameSkip, } from "./gif_optimize.js";
import { renderHighlightedCodeHtml } from "./syntax.js";
import { computeClosingCharDedent, computeEnterIndent, } from "./indent.js";
import { buildExampleUrl, createShareLink, decodeSharedSketchFromHash, parseSketchFragment, resolveInitialDocument, } from "./deeplink.js";
import { BUNDLED_TEMPLATES, DEFAULT_SKETCH_SOURCE, } from "./templates.js";
import { ensureServiceWorkerReady } from "./pwa.js";
import { CanvasMouseTracker } from "./mouse.js";
const STORAGE_PREFIX = "hipparchia.web.editor.v1";
const AUTO_COMPILE_DEBOUNCE_MS = 550;
const WGSL_VALIDATE_DEBOUNCE_MS = 250;
const HOVER_DOC_DELAY_MS = 350;
const LINE_HEIGHT_PX = 17;
const CODE_PAD_TOP_PX = 4;
const CODE_PAD_LEFT_PX = 8;
const MAX_SKETCH_LOGS = 200;
const GIF_BUDGET_BYTES = 128 * 1024;
const DEFAULT_EXPORT_FPS = 15;
const DEFAULT_EXPORT_FRAMES = 60;
// Top bar
const btnOpen = document.getElementById("btn-open");
const btnNew = document.getElementById("btn-new");
const btnSave = document.getElementById("btn-save");
const btnShare = document.getElementById("btn-share");
const exampleSelect = document.getElementById("example-select");
const btnReset = document.getElementById("btn-reset");
const btnExplorer = document.getElementById("btn-explorer");
const btnAuto = document.getElementById("btn-auto");
const btnAi = document.getElementById("btn-ai");
const btnOutput = document.getElementById("btn-output");
const btnTheme = document.getElementById("btn-theme");
const btnHelp = document.getElementById("btn-help");
const fileOpenInput = document.getElementById("file-open-input");
// Editor notice banner
const editorNoticeEl = document.getElementById("editor-notice");
const editorNoticeTextEl = document.getElementById("editor-notice-text");
const btnNoticeRun = document.getElementById("btn-notice-run");
const btnNoticeOpen = document.getElementById("btn-notice-open");
const btnNoticeDismiss = document.getElementById("btn-notice-dismiss");
// Panes & splitters
const mainSplit = document.getElementById("main-split");
const paneExplorer = document.getElementById("pane-explorer");
const splitExplorerCode = document.getElementById("split-explorer-code");
const paneCode = document.getElementById("pane-code");
const splitCodeRender = document.getElementById("split-code-render");
const paneRender = document.getElementById("pane-render");
const splitRenderCoach = document.getElementById("split-render-coach");
const paneCoach = document.getElementById("pane-coach");
const splitOutput = document.getElementById("split-output");
const paneOutput = document.getElementById("pane-output");
// Explorer
const explorerFilterInput = document.getElementById("explorer-filter");
const btnExplorerNew = document.getElementById("btn-explorer-new");
const btnExplorerOpen = document.getElementById("btn-explorer-open");
const explorerTreeEl = document.getElementById("explorer-tree");
// Code editor
const codeGutter = document.getElementById("code-gutter");
const codeSyntax = document.getElementById("code-syntax");
const codeSyntaxInner = document.getElementById("code-syntax-inner");
const codeEl = document.getElementById("code");
// Render pane
const btnPlay = document.getElementById("btn-play");
const btnRestart = document.getElementById("btn-restart");
const btnStep = document.getElementById("btn-step");
const btnLoop = document.getElementById("btn-loop");
const btnExportGif = document.getElementById("btn-export-gif");
const gifExportStatus = document.getElementById("gif-export-status");
const gifFixedInfo = document.getElementById("gif-fixed-info");
const gifCustomControls = document.getElementById("gif-custom-controls");
const inputGifFps = document.getElementById("input-gif-fps");
const inputGifFrames = document.getElementById("input-gif-frames");
const btnGifPill = document.getElementById("btn-gif-pill");
const selectZoom = document.getElementById("select-zoom");
const selectBackend = document.getElementById("select-backend");
const renderBody = document.getElementById("render-body");
const canvas = document.getElementById("hipparchia-canvas");
const ctx2d = canvas.getContext("2d");
ctx2d.imageSmoothingEnabled = false;
const renderOverlay = document.getElementById("render-overlay");
const renderNotice = document.getElementById("render-notice");
// Output pane
const outputToolbar = document.getElementById("output-toolbar");
const tabProblems = document.getElementById("tab-problems");
const tabRaw = document.getElementById("tab-raw");
const outputToolchainEl = document.getElementById("output-toolchain");
const outputScrollEl = document.getElementById("output-scroll");
const outputProblemsView = document.getElementById("output-problems-view");
const outputRawView = document.getElementById("output-raw-view");
const problemsRuntimeErr = document.getElementById("problems-runtime-err");
const problemsGifErr = document.getElementById("problems-gif-err");
const problemsEmpty = document.getElementById("problems-empty");
const diagListEl = document.getElementById("diag-list");
const btnClearOutput = document.getElementById("btn-clear-output");
const outputRawEl = document.getElementById("output-raw");
// Status bar
const statusLeft = document.getElementById("status-left");
const statusRight = document.getElementById("status-right");
const btnStatusHelp = document.getElementById("btn-status-help");
// Modals
const helpBackdrop = document.getElementById("help-backdrop");
const btnHelpClose = document.getElementById("btn-help-close");
const helpBody = document.getElementById("help-body");
const gifBackdrop = document.getElementById("gif-backdrop");
const gifModal = document.getElementById("gif-modal");
const btnGifClose = document.getElementById("btn-gif-close");
const btnGifTabPreview = document.getElementById("btn-gif-tab-preview");
const btnGifTabOptimize = document.getElementById("btn-gif-tab-optimize");
const gifReencodeStatus = document.getElementById("gif-reencode-status");
const gifSizeLabel = document.getElementById("gif-size-label");
const gifBudgetFill = document.getElementById("gif-budget-fill");
const gifMetaLine = document.getElementById("gif-meta-line");
const gifFilenameLine = document.getElementById("gif-filename-line");
const gifPreviewImg = document.getElementById("gif-preview-img");
const gifOptimizePanel = document.getElementById("gif-optimize-panel");
const gifOptDelayInput = document.getElementById("gif-opt-delay");
const gifOptDelayVal = document.getElementById("gif-opt-delay-val");
const gifOptSkipVal = document.getElementById("gif-opt-skip-val");
const gifOptColorsInput = document.getElementById("gif-opt-colors");
const gifOptColorsVal = document.getElementById("gif-opt-colors-val");
const gifOptScaleVal = document.getElementById("gif-opt-scale-val");
const gifOptLossyInput = document.getElementById("gif-opt-lossy");
const gifOptLossyVal = document.getElementById("gif-opt-lossy-val");
const btnGifOptDiff = document.getElementById("btn-gif-opt-diff");
const btnGifOptLoopForever = document.getElementById("btn-gif-opt-loop-forever");
const btnGifOptLoopTimes = document.getElementById("btn-gif-opt-loop-times");
const gifOptLoopNInput = document.getElementById("gif-opt-loop-n");
const gifOptTargetKbInput = document.getElementById("gif-opt-target-kb");
const btnGifOptFit = document.getElementById("btn-gif-opt-fit");
const btnGifOptReset = document.getElementById("btn-gif-opt-reset");
const gifOptTargetStatus = document.getElementById("gif-opt-target-status");
const btnGifDownload = document.getElementById("btn-gif-download");
const gifFrameSummary = document.getElementById("gif-frame-summary");
// Autocomplete & doc popups
const completionPopupEl = document.getElementById("completion-popup");
const completionListEl = document.getElementById("completion-list");
const completionSigEl = document.getElementById("completion-sig");
const completionDocEl = document.getElementById("completion-doc");
const docPopupEl = document.getElementById("doc-popup");
const docPopupCategoryEl = document.getElementById("doc-popup-category");
const docPopupSigEl = document.getElementById("doc-popup-sig");
const docPopupBodyEl = document.getElementById("doc-popup-body");
// AI Coach panel & opt-in modal
const coachModeHintBtn = document.getElementById("coach-mode-hint");
const coachModeExplainBtn = document.getElementById("coach-mode-explain");
const coachModeCodeBtn = document.getElementById("coach-mode-code");
const btnCoachModel = document.getElementById("btn-coach-model");
const btnCoachClose = document.getElementById("btn-coach-close");
const coachModelLabelEl = document.getElementById("coach-model-label");
const coachRemoteModelBarSelect = document.getElementById("coach-remote-model-bar-select");
const coachStatusLabelEl = document.getElementById("coach-status-label");
const btnCoachRefresh = document.getElementById("btn-coach-refresh");
const btnCoachClear = document.getElementById("btn-coach-clear");
const btnCoachRemove = document.getElementById("btn-coach-remove");
const coachProgressWrap = document.getElementById("coach-progress-wrap");
const coachProgressText = document.getElementById("coach-progress-text");
const coachProgressFill = document.getElementById("coach-progress-fill");
const coachPreviewNoticeEl = document.getElementById("coach-preview-notice");
const coachBodyEl = document.getElementById("coach-body");
const coachRemoteConfirmBanner = document.getElementById("coach-remote-confirm-banner");
const coachRemoteConfirmBannerText = document.getElementById("coach-remote-confirm-banner-text");
const btnCoachBannerConfirm = document.getElementById("btn-coach-banner-confirm");
const btnCoachBannerCancel = document.getElementById("btn-coach-banner-cancel");
const coachErrorBoxEl = document.getElementById("coach-error-box");
const coachIntroEl = document.getElementById("coach-intro");
const coachThreadEl = document.getElementById("coach-thread");
const coachForm = document.getElementById("coach-form");
const coachInputEl = document.getElementById("coach-input");
const btnCoachAsk = document.getElementById("btn-coach-ask");
const btnCoachStop = document.getElementById("btn-coach-stop");
const coachOptInBackdrop = document.getElementById("coach-optin-backdrop");
const btnCoachOptInClose = document.getElementById("btn-coach-optin-close");
const btnCoachEngineWebLlm = document.getElementById("btn-coach-engine-webllm");
const btnCoachEngineRemote = document.getElementById("btn-coach-engine-remote");
const coachOptInIntroEl = document.getElementById("coach-optin-intro");
const coachOptInWebLlmSection = document.getElementById("coach-optin-webllm-section");
const coachWebGpuUnavailableEl = document.getElementById("coach-webgpu-unavailable");
const coachModelListEl = document.getElementById("coach-model-list");
const coachStorageInfoEl = document.getElementById("coach-storage-info");
const coachStorageWarnEl = document.getElementById("coach-storage-warn");
const coachOptInRemoteSection = document.getElementById("coach-optin-remote-section");
const coachRemoteUrlInput = document.getElementById("coach-remote-url");
const btnCoachRemoteLoadModels = document.getElementById("btn-coach-remote-load-models");
const coachRemoteModelSelect = document.getElementById("coach-remote-model-select");
const coachRemoteModelInput = document.getElementById("coach-remote-model-input");
const coachRemoteCfDetails = document.getElementById("coach-remote-cf-details");
const coachCfClientIdInput = document.getElementById("coach-cf-client-id");
const coachCfClientSecretInput = document.getElementById("coach-cf-client-secret");
const coachRemoteConfirmBox = document.getElementById("coach-remote-confirm-box");
const coachRemoteConfirmText = document.getElementById("coach-remote-confirm-text");
const coachRemoteErrorEl = document.getElementById("coach-remote-error");
const btnCoachOptInCancel = document.getElementById("btn-coach-optin-cancel");
const btnCoachOptInRemove = document.getElementById("btn-coach-optin-remove");
const btnCoachOptInEnable = document.getElementById("btn-coach-optin-enable");
// Editor state
let worker = null;
let toolchainReady = false;
let rustcVersion = "1.96.0-dev";
let compiling = false;
let pendingCompile = false;
let nextJobId = 1;
let activeJobId = 0;
let autoCompile = true;
let debounceTimer = null;
let focusedPane = "code";
let explorerOpen = false;
let outputOpen = true;
let outputTab = "problems";
let selectedDiagIdx = 0;
let helpOpen = false;
let gifPreviewOpen = false;
let syntaxMode = "color";
let examples = [];
let userSketches = [];
let activeDoc = null;
let editorNoticeText = null;
let editorNoticeSketchId = null;
let pendingSharedRun = false;
let shareStatusText = null;
let shareStatusTimer = null;
let shareInFlight = false;
// Explorer tree state
let explorerMyOpen = true;
let explorerTemplatesOpen = true;
let explorerExamplesOpen = true;
let explorerCursor = 0;
let lastSubmittedSource = null;
let lastGoodWasmBytes = null;
let lastGoodCompileMs = 0;
let lastCompileOk = null;
let lastCompileStatusText = "LOADING TOOLCHAIN...";
let buildStatusDetail = "Initializing in-browser Rust compiler worker...";
let lastRawCompilerOutput = "";
let compilerDiagnostics = [];
let wgslDiagnostics = [];
let currentDiagnostics = [];
let jumpHighlightLine = null;
// Autocomplete, doc lookup & live WGSL validation state
let completionOpen = false;
let completionItems = [];
let completionSelected = 0;
let completionReplaceStart = 0;
let completionReplaceEnd = 0;
let docPopupOpen = false;
let docPopupPinned = false;
let hoverDocTimer = null;
let wgslValidateTimer = null;
let wgslWasmReady = false;
let wgslCacheKey = "";
let cachedCharWidth = null;
let measureCanvasCtx = null;
let runtimeError = null;
let gifExportError = null;
let sketchLogs = [];
let preloadedImages = [];
const COACH_STREAM_RENDER_INTERVAL_MS = 45;
const COACH_PREFILL_SKETCH_INTERVAL_MS = 67;
let aiPolicy = "allowed";
let webGpuAvailable = false;
let coachSelfHostedBaseUrl = "";
let webLlmCoachBackend = new WebLlmCoachBackend();
const remoteCoachBackend = new RemoteCoachBackend();
let coachFakeBackend = null;
let coachEngine = "webllm";
let coachDraftEngine = "webllm";
let coachOptedIn = false;
let coachOpen = false;
let coachOptInOpen = false;
let coachMode = "hint";
let coachSelectedModelId = defaultCoachModel().id;
let coachDraftModelId = coachSelectedModelId;
let coachRemoteEndpoint = "";
let coachRemoteModel = "";
let coachRemoteAvailableModels = [];
let coachRemoteLoadingModels = false;
let coachTrustedHosts = new Set();
let coachCfAccessHost = "";
let coachCfAccessClientId = "";
let coachCfAccessClientSecret = "";
let coachPendingModalConfirm = null;
let coachModalRemoteError = null;
let coachPendingBannerConfirm = null;
let coachLoadingModel = false;
let coachPrefilling = false;
let coachPausedSketch = false;
let coachStreaming = false;
let coachVerifying = false;
let coachRequestSeq = 0;
let coachNextTurnId = 1;
let coachAbortController = null;
let coachGlobalError = null;
let coachActiveSketchKey = "default";
let coachRenderedSketchKey = "";
let coachAutoScroll = true;
let coachActiveStreamingTurn = null;
let coachStreamRafId = null;
let coachStreamTimerId = null;
let coachLastStreamFlushMs = 0;
const coachHistories = new Map();
const coachTurnDomMap = new Map();
const coachVerifyJobs = new Map();
// Runner & playback state
let runner = null;
let lastFrame = null;
let playing = true;
let loopPlayback = true;
let rafId = null;
let lastTickMs = 0;
let accumulatorMs = 0;
let stepInFlight = false;
let stepDoneWaiters = [];
let pointerDown = false;
const canvasMouse = new CanvasMouseTracker();
let swapGeneration = 0;
let frameTimestamps = [];
// GIF export state
let exportFps = DEFAULT_EXPORT_FPS;
let exportFrames = DEFAULT_EXPORT_FRAMES;
let gifExporting = false;
let gifPreview = null;
const gifOptimizeClient = new GifOptimizeWorkerClient();
let gifOptimizeGeneration = 0;
let gifOptimizeInFlight = false;
let gifOptimizePending = null;
let compileWaiters = [];
function fmtBytes(n) {
    if (n >= 1e6)
        return `${(n / 1e6).toFixed(1)} MB`;
    if (n >= 1e3)
        return `${(n / 1e3).toFixed(1)} KB`;
    return `${n} B`;
}
function fmtKb(bytes) {
    return `${(bytes / 1024).toFixed(1)} KB`;
}
function fmtSecs(ms) {
    return `${(ms / 1000).toFixed(2)}s`;
}
function isWithinGifBudget(bytes) {
    return bytes <= GIF_BUDGET_BYTES;
}
function storageGet(key) {
    try {
        return window.localStorage.getItem(`${STORAGE_PREFIX}.${key}`);
    }
    catch {
        return null;
    }
}
function storageSet(key, value) {
    try {
        window.localStorage.setItem(`${STORAGE_PREFIX}.${key}`, value);
    }
    catch {
        // Ignore quota/private-mode errors.
    }
}
function storageRemove(key) {
    try {
        window.localStorage.removeItem(`${STORAGE_PREFIX}.${key}`);
    }
    catch {
        // Ignore storage errors.
    }
}
function loadUserSketches() {
    const raw = storageGet("userSketches");
    if (!raw) {
        userSketches = [];
        return;
    }
    try {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
            userSketches = parsed.filter((item) => typeof item === "object" &&
                item !== null &&
                typeof item.id === "string" &&
                typeof item.filename === "string" &&
                typeof item.source === "string");
        }
    }
    catch {
        userSketches = [];
    }
}
function saveUserSketches() {
    storageSet("userSketches", JSON.stringify(userSketches));
}
function sanitizeStem(raw) {
    const trimmed = raw.trim().replace(/\.rs$/i, "");
    let out = "";
    for (const ch of trimmed) {
        if (/[a-zA-Z0-9_-]/.test(ch)) {
            out += ch;
        }
        else if (/\s/.test(ch) && !out.endsWith("_")) {
            out += "_";
        }
    }
    return out || "sketch";
}
function nextAvailableFilenameFromSet(baseStem, existingLower) {
    const stem = sanitizeStem(baseStem);
    const first = `${stem}.rs`;
    if (!existingLower.has(first.toLowerCase()))
        return first;
    let idx = 2;
    while (existingLower.has(`${stem}_${idx}.rs`.toLowerCase())) {
        idx += 1;
    }
    return `${stem}_${idx}.rs`;
}
function nextAvailableFilename(baseStem) {
    const existing = new Set(userSketches.map((s) => s.filename.toLowerCase()));
    return nextAvailableFilenameFromSet(baseStem, existing);
}
function hideEditorNotice() {
    editorNoticeText = null;
    editorNoticeSketchId = null;
    editorNoticeEl.hidden = true;
    editorNoticeTextEl.textContent = "";
    btnNoticeRun.hidden = true;
    btnNoticeOpen.hidden = true;
    btnNoticeOpen.textContent = "";
    applyCanvasSize();
}
function showEditorNotice(message, options) {
    editorNoticeText = message;
    editorNoticeTextEl.textContent = message;
    editorNoticeTextEl.title = message;
    btnNoticeRun.hidden = !options?.showRunButton;
    const openSketch = options?.openSketch ?? null;
    if (openSketch) {
        editorNoticeSketchId = openSketch.id;
        btnNoticeOpen.textContent = `[OPEN ${openSketch.filename}]`;
        btnNoticeOpen.title = `Switch to ${openSketch.filename} in MY SKETCHES`;
        btnNoticeOpen.hidden = false;
    }
    else {
        editorNoticeSketchId = null;
        btnNoticeOpen.hidden = true;
        btnNoticeOpen.textContent = "";
    }
    editorNoticeEl.hidden = false;
    applyCanvasSize();
}
function setShareStatus(message, durationMs = 6000) {
    if (shareStatusTimer !== null) {
        window.clearTimeout(shareStatusTimer);
        shareStatusTimer = null;
    }
    shareStatusText = message;
    if (message && durationMs > 0) {
        shareStatusTimer = window.setTimeout(() => {
            shareStatusTimer = null;
            shareStatusText = null;
            updateStatusBar();
        }, durationMs);
    }
    updateStatusBar();
}
async function copyTextToClipboard(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        try {
            await navigator.clipboard.writeText(text);
            return true;
        }
        catch {
            // Fall through to execCommand fallback.
        }
    }
    try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.top = "-9999px";
        ta.style.left = "-9999px";
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand("copy");
        ta.remove();
        return ok;
    }
    catch {
        return false;
    }
}
async function shareCurrentSketch() {
    if (shareInFlight)
        return;
    shareInFlight = true;
    btnShare.disabled = true;
    try {
        const res = await createShareLink(window.location.href, codeEl.value);
        if (!res.ok) {
            setShareStatus(res.message, 10000);
            if (!editorNoticeSketchId && !pendingSharedRun) {
                showEditorNotice(res.message);
            }
            return;
        }
        try {
            if (res.url !== window.location.href) {
                window.history.replaceState(null, "", res.url);
            }
        }
        catch {
            // Ignore restricted history environments.
        }
        const copied = await copyTextToClipboard(res.url);
        const lenLabel = `${res.length.toLocaleString("en-US")} chars`;
        if (res.warning) {
            const statusMsg = copied
                ? `LINK COPIED (${lenLabel}) -- ${res.warning}`
                : `LINK IN ADDRESS BAR (${lenLabel}) -- ${res.warning} (CLIPBOARD UNAVAILABLE)`;
            setShareStatus(statusMsg, 10000);
            if (!editorNoticeSketchId && !pendingSharedRun) {
                showEditorNotice(copied
                    ? `Share link copied (${lenLabel}) -- ${res.warning}`
                    : `Share link ready in address bar (${lenLabel}) -- ${res.warning}`);
            }
        }
        else {
            const statusMsg = copied
                ? `LINK COPIED (${lenLabel})`
                : `LINK IN ADDRESS BAR (${lenLabel}) -- CLIPBOARD UNAVAILABLE`;
            setShareStatus(statusMsg, 6000);
        }
    }
    catch {
        const msg = "Could not build share link.";
        setShareStatus(msg, 8000);
    }
    finally {
        shareInFlight = false;
        btnShare.disabled = false;
    }
}
function syncBrowserUrl(exampleId) {
    try {
        const nextHref = buildExampleUrl(window.location.href, exampleId);
        if (nextHref !== window.location.href) {
            window.history.replaceState(null, "", nextHref);
        }
    }
    catch {
        // Ignore restricted history environments.
    }
}
function isPageReload() {
    try {
        const entries = performance.getEntriesByType("navigation");
        const first = entries[0];
        return first?.type === "reload";
    }
    catch {
        return false;
    }
}
function currentFilename() {
    if (!activeDoc)
        return "untitled.rs";
    if (activeDoc.kind === "example")
        return activeDoc.example.filename;
    if (activeDoc.kind === "user")
        return activeDoc.sketch.filename;
    return activeDoc.filename;
}
function currentSketchStem() {
    return currentFilename().replace(/\.rs$/i, "") || "sketch";
}
function isSourceModifiedFromExample() {
    if (!activeDoc || activeDoc.kind !== "example")
        return false;
    return codeEl.value !== activeDoc.example.source;
}
function isSourceDirtySinceCompile() {
    if (lastSubmittedSource === null)
        return false;
    return codeEl.value !== lastSubmittedSource;
}
function setFocusedPane(which) {
    focusedPane = which;
    paneExplorer.classList.toggle("is-focused", which === "explorer");
    paneCode.classList.toggle("is-focused", which === "code");
    paneRender.classList.toggle("is-focused", which === "render");
    paneOutput.classList.toggle("is-focused", which === "output");
    if (which === "explorer") {
        renderExplorerTree();
    }
    if (which === "output") {
        renderDiagnosticsList();
    }
}
function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    storageSet("theme", theme);
    updateTopBarButtons();
}
function currentTheme() {
    return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}
function toggleTheme() {
    applyTheme(currentTheme() === "dark" ? "light" : "dark");
}
function applySyntaxMode(mode) {
    syntaxMode = mode;
    document.documentElement.dataset.syntax = mode;
    storageSet("syntaxMode", mode);
}
function toggleSyntaxMode() {
    applySyntaxMode(syntaxMode === "color" ? "mono" : "color");
}
function setExplorerOpen(open) {
    explorerOpen = open;
    paneExplorer.classList.toggle("is-hidden", !open);
    splitExplorerCode.classList.toggle("is-hidden", !open);
    updateTopBarButtons();
    if (open) {
        renderExplorerTree();
    }
    applyCanvasSize();
}
function setOutputOpen(open) {
    outputOpen = open;
    paneOutput.classList.toggle("is-hidden", !open);
    splitOutput.classList.toggle("is-hidden", !open);
    updateTopBarButtons();
    applyCanvasSize();
}
function setOutputTab(tab) {
    outputTab = tab;
    outputProblemsView.hidden = tab !== "problems";
    outputRawView.hidden = tab !== "raw";
    updateOutputToolbar();
    if (tab === "raw") {
        outputScrollEl.scrollTop = outputScrollEl.scrollHeight;
    }
}
function setHelpOpen(open) {
    helpOpen = open;
    helpBackdrop.hidden = !open;
    updateTopBarButtons();
}
function setGifPreviewOpen(open) {
    gifPreviewOpen = open && gifPreview !== null;
    gifBackdrop.hidden = !gifPreviewOpen;
}
function updateTopBarButtons() {
    const dirty = isSourceDirtySinceCompile();
    btnSave.disabled = !toolchainReady;
    btnSave.textContent = compiling ? "[COMPILING]" : dirty ? "[SAVE*]" : "[SAVE]";
    btnReset.hidden = !isSourceModifiedFromExample();
    btnExplorer.textContent = explorerOpen ? "[EXPLORER*]" : "[EXPLORER]";
    btnAuto.textContent = autoCompile ? "[AUTO:ON]" : "[AUTO:OFF]";
    const showAi = isCoachAvailable();
    btnAi.hidden = !showAi;
    btnAi.textContent = coachOpen ? "[AI:ON]" : "[AI:OFF]";
    btnOutput.textContent = outputOpen ? "[OUTPUT*]" : "[OUTPUT]";
    btnTheme.textContent = currentTheme() === "dark" ? "[THEME:DARK]" : "[THEME:LIGHT]";
    btnHelp.textContent = helpOpen ? "[HELP*]" : "[HELP:F1]";
}
// ---------------------------------------------------------------------------
// AI Coach (opt-in WebLLM over WebGPU OR remote OpenAI-compatible server)
// ---------------------------------------------------------------------------
function activeCoachBackend() {
    if (coachFakeBackend)
        return coachFakeBackend;
    return coachEngine === "remote" ? remoteCoachBackend : webLlmCoachBackend;
}
function activeCoachModelId() {
    if (coachFakeBackend || coachEngine === "webllm") {
        return coachSelectedModelId;
    }
    return coachRemoteModel;
}
function isCoachAvailable() {
    return aiPolicy !== "off";
}
function syncRemoteBackendConfig() {
    remoteCoachBackend.setEndpoint(coachRemoteEndpoint);
    remoteCoachBackend.setTrustedHosts(coachTrustedHosts);
    if (coachCfAccessHost && coachCfAccessClientId && coachCfAccessClientSecret) {
        const creds = {
            hostKey: coachCfAccessHost,
            clientId: coachCfAccessClientId,
            clientSecret: coachCfAccessClientSecret,
        };
        remoteCoachBackend.setCfAccess(creds);
    }
    else {
        remoteCoachBackend.setCfAccess(null);
    }
}
function saveCfAccessForHost(hostKey, clientId, clientSecret) {
    const idClean = clientId.trim();
    const secretClean = clientSecret.trim();
    const hostClean = hostKey.trim().toLowerCase();
    if (hostClean && idClean && secretClean) {
        coachCfAccessHost = hostClean;
        coachCfAccessClientId = idClean;
        coachCfAccessClientSecret = secretClean;
        storageSet("coachCfAccessHost", hostClean);
        storageSet("coachCfAccessClientId", idClean);
        storageSet("coachCfAccessClientSecret", secretClean);
    }
    else {
        coachCfAccessHost = "";
        coachCfAccessClientId = "";
        coachCfAccessClientSecret = "";
        storageRemove("coachCfAccessHost");
        storageRemove("coachCfAccessClientId");
        storageRemove("coachCfAccessClientSecret");
    }
    syncRemoteBackendConfig();
}
function trustRemoteHost(hostKey) {
    const clean = hostKey.trim().toLowerCase();
    if (!clean)
        return;
    coachTrustedHosts.add(clean);
    remoteCoachBackend.trustHost(clean);
    storageSet("coachTrustedHosts", serializeTrustedRemoteHosts(coachTrustedHosts));
}
function currentCoachSketchKey() {
    if (!activeDoc)
        return "default";
    if (activeDoc.kind === "example")
        return `example:${activeDoc.example.id}`;
    if (activeDoc.kind === "user")
        return `user:${activeDoc.sketch.id}`;
    return "shared";
}
function getCoachTurns(sketchKey = coachActiveSketchKey) {
    return coachHistories.get(sketchKey) ?? [];
}
function clearCoachStreamSchedule() {
    if (coachStreamRafId !== null) {
        cancelAnimationFrame(coachStreamRafId);
        coachStreamRafId = null;
    }
    if (coachStreamTimerId !== null) {
        window.clearTimeout(coachStreamTimerId);
        coachStreamTimerId = null;
    }
}
function cancelActiveCoachRequest() {
    coachRequestSeq += 1;
    clearCoachStreamSchedule();
    if (coachAbortController) {
        coachAbortController.abort();
        coachAbortController = null;
    }
    activeCoachBackend().interrupt();
    if (coachActiveStreamingTurn) {
        const t = coachActiveStreamingTurn;
        t.streaming = false;
        t.verifyingCode = false;
        syncTurnDerivedFields(t);
        coachActiveStreamingTurn = null;
    }
    coachPrefilling = false;
    coachStreaming = false;
    coachVerifying = false;
}
async function pauseSketchForCoachLoad() {
    if (!playing || !runner || coachPausedSketch)
        return;
    coachPausedSketch = true;
    stopLoop();
    frameTimestamps = [];
    updatePlaybackHud();
    await waitForSketchStepDone(120);
}
function resumeSketchAfterCoachLoad() {
    if (!coachPausedSketch)
        return;
    coachPausedSketch = false;
    if (playing && runner && !document.hidden) {
        startLoop();
    }
    updatePlaybackHud();
}
function waitForSketchStepDone(timeoutMs) {
    if (!stepInFlight)
        return Promise.resolve();
    return new Promise((resolve) => {
        let settled = false;
        const finish = () => {
            if (settled)
                return;
            settled = true;
            window.clearTimeout(timer);
            resolve();
        };
        const timer = window.setTimeout(finish, timeoutMs);
        stepDoneWaiters.push(finish);
    });
}
/**
 * Yields briefly between WebLLM worker decode steps when a WebGPU sketch is
 * actively animating so the sketch's 128x128 render pass gets timely GPU access.
 */
async function paceCoachDecodeForSketch() {
    if (!playing || !runner || document.hidden || runner.backendName !== "webgpu") {
        return;
    }
    if (stepInFlight) {
        await waitForSketchStepDone(40);
        return;
    }
    const intervalMs = 1000 / Math.max(1, runner.targetFps);
    if (accumulatorMs >= intervalMs * 0.65) {
        await new Promise((resolve) => {
            requestAnimationFrame(() => resolve());
        });
        if (stepInFlight) {
            await waitForSketchStepDone(40);
        }
    }
}
function setCoachOpen(open) {
    const next = open && isCoachAvailable();
    if (!next) {
        cancelActiveCoachRequest();
    }
    coachOpen = next;
    paneCoach.classList.toggle("is-hidden", !next);
    splitRenderCoach.classList.toggle("is-hidden", !next);
    updateTopBarButtons();
    renderDiagnosticsList();
    renderCoachPane();
    applyCanvasSize();
}
function setCoachOptInOpen(open) {
    coachOptInOpen = open && isCoachAvailable();
    coachOptInBackdrop.hidden = !coachOptInOpen;
    if (coachOptInOpen) {
        coachDraftEngine = coachOptedIn
            ? coachEngine
            : webGpuAvailable
                ? "webllm"
                : "remote";
        coachDraftModelId = coachSelectedModelId;
        coachPendingModalConfirm = null;
        coachModalRemoteError = null;
        coachRemoteUrlInput.value = coachRemoteEndpoint;
        coachRemoteModelInput.value = coachRemoteModel;
        coachCfClientIdInput.value = coachCfAccessClientId;
        coachCfClientSecretInput.value = coachCfAccessClientSecret;
        coachRemoteCfDetails.open = Boolean(coachCfAccessClientId || coachCfAccessClientSecret);
        if (window.location.protocol === "http:") {
            coachRemoteUrlInput.placeholder = "http://127.0.0.1:11434/v1";
        }
        else {
            coachRemoteUrlInput.placeholder = "https://ollama.example.com/v1";
        }
        renderCoachOptInDialog();
        if (coachDraftEngine === "webllm") {
            void updateCoachStorageEstimate();
        }
    }
}
function populateModalRemoteModelSelect(models) {
    coachRemoteModelSelect.replaceChildren();
    coachRemoteModelSelect.hidden = models.length === 0;
    if (models.length === 0)
        return;
    for (const id of models) {
        const opt = document.createElement("option");
        opt.value = id;
        opt.textContent = id;
        coachRemoteModelSelect.appendChild(opt);
    }
    const current = coachRemoteModelInput.value.trim();
    if (current && models.includes(current)) {
        coachRemoteModelSelect.value = current;
    }
    else {
        coachRemoteModelSelect.value = models[0];
        if (!current) {
            coachRemoteModelInput.value = models[0];
        }
    }
}
function renderCoachOptInDialog() {
    const isRemote = coachDraftEngine === "remote";
    btnCoachEngineWebLlm.textContent = !isRemote
        ? "[In-browser (WebGPU)*]"
        : "[In-browser (WebGPU)]";
    btnCoachEngineRemote.textContent = isRemote
        ? "[Remote server (OpenAI-compatible)*]"
        : "[Remote server (OpenAI-compatible)]";
    btnCoachEngineWebLlm.classList.toggle("muted-btn", isRemote);
    btnCoachEngineRemote.classList.toggle("muted-btn", !isRemote);
    coachOptInIntroEl.textContent = coachIntroCopy(coachDraftEngine, coachRemoteUrlInput.value);
    coachOptInWebLlmSection.hidden = isRemote;
    coachOptInRemoteSection.hidden = !isRemote;
    if (!isRemote) {
        coachWebGpuUnavailableEl.hidden = webGpuAvailable || coachFakeBackend !== null;
        const frag = document.createDocumentFragment();
        const lowRam = typeof navigator !== "undefined" &&
            typeof navigator.deviceMemory === "number" &&
            (navigator.deviceMemory ?? 16) <= 8;
        const activeDefaultId = defaultCoachModel(coachSelfHostedBaseUrl).id;
        const dialogModels = [...getAvailableCoachModels(coachSelfHostedBaseUrl)];
        const currentSelected = findCoachModel(coachSelectedModelId, coachSelfHostedBaseUrl);
        if (coachOptedIn &&
            currentSelected.retired &&
            !dialogModels.some((m) => m.id === currentSelected.id)) {
            dialogModels.push(currentSelected);
        }
        for (const m of dialogModels) {
            const label = document.createElement("label");
            label.className =
                m.id === coachDraftModelId ? "coach-model-option is-selected" : "coach-model-option";
            const radio = document.createElement("input");
            radio.type = "radio";
            radio.name = "coach-model";
            radio.value = m.id;
            radio.checked = m.id === coachDraftModelId;
            radio.addEventListener("change", () => {
                coachDraftModelId = m.id;
                renderCoachOptInDialog();
                void updateCoachStorageEstimate();
            });
            const main = document.createElement("div");
            main.className = "coach-model-option-main";
            const title = document.createElement("div");
            const effectiveNote = m.id === activeDefaultId ? "default" : m.note === "default" ? undefined : m.note;
            const tag = effectiveNote ? ` [${effectiveNote}]` : "";
            const lowRamTip = lowRam && effectiveNote === "lighter" ? " (recommended for <=8 GB RAM)" : "";
            title.textContent = `${m.label}${tag}${lowRamTip}`;
            const meta = document.createElement("div");
            meta.className = "small muted";
            const ctxLabel = `${Math.round(m.contextWindow / 1024)}K ctx`;
            meta.textContent = m.retired
                ? `Installed earlier (no longer offered) | ${ctxLabel} | ${m.license}`
                : `Download: ~${formatSizeMB(m.downloadMB)} | VRAM: ~${formatSizeMB(m.vramMB)} | ${ctxLabel} | ${m.recommendedRamGB}+ GB RAM | ${m.license}`;
            main.append(title, meta);
            label.append(radio, main);
            if (m.retired) {
                const removeBtn = document.createElement("button");
                removeBtn.type = "button";
                removeBtn.className = "btn btn-sm";
                removeBtn.textContent = "[REMOVE]";
                removeBtn.addEventListener("click", (ev) => {
                    ev.preventDefault();
                    ev.stopPropagation();
                    void removeCoachModel();
                });
                label.append(removeBtn);
            }
            frag.appendChild(label);
        }
        coachModelListEl.replaceChildren(frag);
        const canUseWebGpu = webGpuAvailable || coachFakeBackend !== null;
        btnCoachOptInEnable.disabled = !canUseWebGpu;
        btnCoachOptInRemove.hidden = !(coachOptedIn && coachEngine === "webllm");
        btnCoachOptInEnable.textContent = (coachFakeBackend ?? webLlmCoachBackend).isModelLoaded(coachDraftModelId)
            ? "[ENABLE]"
            : "[DOWNLOAD & ENABLE]";
        return;
    }
    // Remote server section
    populateModalRemoteModelSelect(coachRemoteAvailableModels);
    btnCoachRemoteLoadModels.disabled = coachRemoteLoadingModels;
    btnCoachRemoteLoadModels.textContent = coachRemoteLoadingModels
        ? "[LOADING...]"
        : coachPendingModalConfirm?.intent === "load_models"
            ? "[CONFIRM & LOAD]"
            : "[LOAD MODELS]";
    if (coachPendingModalConfirm) {
        coachRemoteConfirmBox.hidden = false;
        coachRemoteConfirmText.textContent = remoteHostNoticeMessage(coachPendingModalConfirm.hostKey);
    }
    else {
        coachRemoteConfirmBox.hidden = true;
        coachRemoteConfirmText.textContent = "";
    }
    renderErrorBoxInto(coachRemoteErrorEl, coachModalRemoteError);
    btnCoachOptInRemove.hidden = true;
    btnCoachOptInEnable.disabled = coachRemoteLoadingModels;
    btnCoachOptInEnable.textContent = coachPendingModalConfirm
        ? "[CONFIRM & ENABLE]"
        : "[CONNECT & ENABLE]";
}
async function updateCoachStorageEstimate() {
    const model = findCoachModel(coachDraftModelId, coachSelfHostedBaseUrl);
    coachStorageInfoEl.textContent = "Checking browser storage...";
    coachStorageWarnEl.hidden = true;
    const est = await checkStorageForModel(model);
    coachStorageInfoEl.textContent = est.summaryText;
    if (!est.sufficientForModel) {
        coachStorageWarnEl.hidden = false;
        coachStorageWarnEl.textContent = `Low free browser storage for ${model.label} (~${formatSizeMB(model.downloadMB)} needed). Pick a smaller model or free space first.`;
    }
}
async function loadModalRemoteModels() {
    if (!isCoachAvailable())
        return;
    const rawUrl = coachRemoteUrlInput.value.trim();
    const validated = remoteCoachBackend.validateEndpoint(rawUrl);
    if (!validated.ok) {
        coachPendingModalConfirm = null;
        coachModalRemoteError = formatCoachError(new Error(validated.error));
        renderCoachOptInDialog();
        return;
    }
    if (!coachTrustedHosts.has(validated.hostKey)) {
        if (coachPendingModalConfirm &&
            coachPendingModalConfirm.hostKey === validated.hostKey &&
            coachPendingModalConfirm.intent === "load_models") {
            trustRemoteHost(validated.hostKey);
            coachPendingModalConfirm = null;
        }
        else {
            coachModalRemoteError = null;
            coachPendingModalConfirm = {
                hostKey: validated.hostKey,
                baseUrl: validated.baseUrl,
                intent: "load_models",
            };
            renderCoachOptInDialog();
            return;
        }
    }
    coachModalRemoteError = null;
    coachRemoteLoadingModels = true;
    renderCoachOptInDialog();
    try {
        remoteCoachBackend.setEndpoint(validated.baseUrl);
        remoteCoachBackend.setTrustedHosts(coachTrustedHosts);
        const id = coachCfClientIdInput.value.trim();
        const sec = coachCfClientSecretInput.value.trim();
        remoteCoachBackend.setCfAccess(id && sec ? { hostKey: validated.hostKey, clientId: id, clientSecret: sec } : null);
        const res = await remoteCoachBackend.fetchModels(validated.baseUrl);
        coachRemoteAvailableModels = res.models;
        if (res.models.length > 0 && !coachRemoteModelInput.value.trim()) {
            coachRemoteModelInput.value = res.models[0];
        }
        coachRemoteUrlInput.value = validated.baseUrl;
    }
    catch (err) {
        coachRemoteAvailableModels = [];
        coachModalRemoteError = formatCoachError(err);
    }
    finally {
        coachRemoteLoadingModels = false;
        renderCoachOptInDialog();
    }
}
async function refreshRemoteCoachModels() {
    if (!isCoachAvailable() || !coachOpen || coachEngine !== "remote" || coachFakeBackend) {
        return;
    }
    const validated = remoteCoachBackend.validateEndpoint(coachRemoteEndpoint);
    if (!validated.ok) {
        coachGlobalError = formatCoachError(new Error(validated.error));
        renderCoachPane();
        return;
    }
    if (!coachTrustedHosts.has(validated.hostKey)) {
        coachPendingBannerConfirm = { hostKey: validated.hostKey, baseUrl: validated.baseUrl };
        coachGlobalError = null;
        renderCoachPane();
        return;
    }
    coachPendingBannerConfirm = null;
    coachRemoteEndpoint = validated.baseUrl;
    syncRemoteBackendConfig();
    coachRemoteLoadingModels = true;
    coachGlobalError = null;
    renderCoachPane();
    try {
        const res = await remoteCoachBackend.fetchModels(validated.baseUrl);
        coachRemoteAvailableModels = res.models;
        if (res.models.length > 0 && (!coachRemoteModel.trim() || !res.models.includes(coachRemoteModel))) {
            if (!coachRemoteModel.trim()) {
                coachRemoteModel = res.models[0];
                storageSet("coachRemoteModel", coachRemoteModel);
            }
        }
    }
    catch (err) {
        coachRemoteAvailableModels = [];
        coachGlobalError = formatCoachError(err);
    }
    finally {
        coachRemoteLoadingModels = false;
        renderCoachPane();
    }
}
async function confirmCoachOptIn() {
    if (!isCoachAvailable())
        return;
    if (coachDraftEngine === "remote") {
        const rawUrl = coachRemoteUrlInput.value.trim();
        const validated = remoteCoachBackend.validateEndpoint(rawUrl);
        if (!validated.ok) {
            coachPendingModalConfirm = null;
            coachModalRemoteError = formatCoachError(new Error(validated.error));
            renderCoachOptInDialog();
            return;
        }
        if (!coachTrustedHosts.has(validated.hostKey)) {
            if (coachPendingModalConfirm && coachPendingModalConfirm.hostKey === validated.hostKey) {
                trustRemoteHost(validated.hostKey);
                coachPendingModalConfirm = null;
            }
            else {
                coachModalRemoteError = null;
                coachPendingModalConfirm = {
                    hostKey: validated.hostKey,
                    baseUrl: validated.baseUrl,
                    intent: "enable",
                };
                renderCoachOptInDialog();
                return;
            }
        }
        cancelActiveCoachRequest();
        if (coachEngine === "webllm") {
            void webLlmCoachBackend.unload();
        }
        coachEngine = "remote";
        coachRemoteEndpoint = validated.baseUrl;
        coachRemoteModel =
            coachRemoteModelInput.value.trim() || coachRemoteAvailableModels[0] || "";
        coachOptedIn = true;
        coachPendingBannerConfirm = null;
        coachModalRemoteError = null;
        coachGlobalError = null;
        saveCfAccessForHost(validated.hostKey, coachCfClientIdInput.value, coachCfClientSecretInput.value);
        storageSet("coachOptedIn", "true");
        storageSet("coachEngine", "remote");
        storageSet("coachRemoteEndpoint", coachRemoteEndpoint);
        if (coachRemoteModel) {
            storageSet("coachRemoteModel", coachRemoteModel);
        }
        else {
            storageRemove("coachRemoteModel");
        }
        setCoachOptInOpen(false);
        setCoachOpen(true);
        await refreshRemoteCoachModels();
        return;
    }
    // In-browser WebGPU (WebLLM) engine
    if (!webGpuAvailable && !coachFakeBackend)
        return;
    cancelActiveCoachRequest();
    coachEngine = "webllm";
    const model = findCoachModel(coachDraftModelId, coachSelfHostedBaseUrl);
    coachSelectedModelId = model.id;
    coachOptedIn = true;
    coachPendingBannerConfirm = null;
    storageSet("coachOptedIn", "true");
    storageSet("coachEngine", "webllm");
    storageSet("coachModel", model.id);
    setCoachOptInOpen(false);
    setCoachOpen(true);
    await ensureCoachModelLoaded();
}
async function ensureCoachModelLoaded() {
    if (!isCoachAvailable())
        return false;
    const backend = activeCoachBackend();
    const modelId = activeCoachModelId();
    if (backend.kind === "remote") {
        const validated = remoteCoachBackend.validateEndpoint(coachRemoteEndpoint);
        if (!validated.ok) {
            coachGlobalError = formatCoachError(new Error(validated.error));
            renderCoachPane();
            return false;
        }
        if (!coachTrustedHosts.has(validated.hostKey)) {
            coachPendingBannerConfirm = { hostKey: validated.hostKey, baseUrl: validated.baseUrl };
            coachGlobalError = null;
            renderCoachPane();
            return false;
        }
        syncRemoteBackendConfig();
        if (!modelId.trim()) {
            await refreshRemoteCoachModels();
            if (!coachRemoteModel.trim()) {
                coachGlobalError = formatCoachError(new Error("No model selected. Pick a model from your remote server first."));
                renderCoachPane();
                return false;
            }
        }
        return true;
    }
    const model = findCoachModel(modelId, coachSelfHostedBaseUrl);
    if (backend.isModelLoaded(model.id)) {
        return true;
    }
    coachLoadingModel = true;
    coachGlobalError = null;
    coachProgressWrap.hidden = false;
    coachProgressText.textContent = `Loading ${model.label}...`;
    coachProgressFill.style.width = "4%";
    if (backend.kind === "webllm") {
        await pauseSketchForCoachLoad();
    }
    renderCoachPane();
    try {
        await backend.loadModel(model.id, (p) => {
            const pct = Math.max(0, Math.min(100, Math.round(p.progress * 100)));
            coachProgressText.textContent = p.text || `Downloading ${model.label}... ${pct}%`;
            coachProgressFill.style.width = `${Math.max(2, pct)}%`;
        });
        coachLoadingModel = false;
        coachProgressWrap.hidden = true;
        resumeSketchAfterCoachLoad();
        renderCoachPane();
        return true;
    }
    catch (err) {
        coachLoadingModel = false;
        coachProgressWrap.hidden = true;
        resumeSketchAfterCoachLoad();
        coachGlobalError = formatCoachError(err);
        renderCoachPane();
        return false;
    }
}
function clearCurrentCoachHistory() {
    cancelActiveCoachRequest();
    coachGlobalError = null;
    const turns = coachHistories.get(coachActiveSketchKey);
    if (turns) {
        for (const t of turns) {
            coachTurnDomMap.delete(t.id);
        }
        coachHistories.delete(coachActiveSketchKey);
    }
    coachRenderedSketchKey = "";
    coachAutoScroll = true;
    coachThreadEl.replaceChildren();
    renderCoachPane();
}
async function removeCoachModel() {
    cancelActiveCoachRequest();
    const modelId = coachSelectedModelId;
    coachLoadingModel = false;
    coachProgressWrap.hidden = true;
    resumeSketchAfterCoachLoad();
    await activeCoachBackend().removeModel(modelId);
    const removed = findCoachModel(modelId, coachSelfHostedBaseUrl);
    if (removed.retired) {
        coachSelectedModelId = defaultCoachModel(coachSelfHostedBaseUrl).id;
        coachDraftModelId = coachSelectedModelId;
        storageRemove("coachModel");
    }
    coachOptedIn = false;
    coachGlobalError = null;
    coachHistories.clear();
    coachTurnDomMap.clear();
    coachRenderedSketchKey = "";
    coachThreadEl.replaceChildren();
    storageRemove("coachOptedIn");
    setCoachOptInOpen(false);
    setCoachOpen(false);
}
function toggleCoachButton() {
    if (!isCoachAvailable())
        return;
    if (coachOpen) {
        setCoachOpen(false);
        return;
    }
    if (!coachOptedIn) {
        setCoachOptInOpen(true);
        return;
    }
    if (coachEngine === "remote" && !coachFakeBackend) {
        const validated = remoteCoachBackend.validateEndpoint(coachRemoteEndpoint);
        if (!validated.ok) {
            setCoachOptInOpen(true);
            return;
        }
        setCoachOpen(true);
        void refreshRemoteCoachModels();
        return;
    }
    if (!activeCoachBackend().isModelLoaded(coachSelectedModelId)) {
        setCoachOptInOpen(true);
        return;
    }
    setCoachOpen(true);
}
function validateWgslViaWasm(wgslSrc, uniformsSpec, bindings) {
    const err = bindings?.kind === "render"
        ? validate_render_wgsl_shader_with_bindings(wgslSrc, uniformsSpec, bindings.buffersSpec)
        : bindings?.kind === "compute"
            ? validate_compute_wgsl_shader_with_bindings(wgslSrc, uniformsSpec, bindings.buffersSpec, bindings.texturesSpec)
            : validate_wgsl_shader(wgslSrc, uniformsSpec);
    if (!err)
        return null;
    try {
        return {
            message: err.message,
            line: err.line,
            column: err.column,
        };
    }
    finally {
        err.free();
    }
}
function compileCandidateViaWorker(candidateSource) {
    if (!toolchainReady || !worker) {
        return Promise.resolve({
            ok: false,
            error: "In-browser Rust compiler is not ready yet.",
        });
    }
    return new Promise((resolve) => {
        const id = nextJobId++;
        coachVerifyJobs.set(id, resolve);
        worker.postMessage({
            type: "compile",
            id,
            source: candidateSource,
            filename: currentFilename(),
        });
    });
}
function buildRecentCoachHistory(sketchKey) {
    const turns = getCoachTurns(sketchKey);
    const out = [];
    for (const t of turns) {
        if (t.streaming || t.error)
            continue;
        const cleanedAnswer = splitThinkingOutput(t.rawResponse, false).answer.trim();
        if (!cleanedAnswer)
            continue;
        out.push({
            user: t.historyUserText,
            assistant: cleanedAnswer,
        });
    }
    return out;
}
function syncTurnDerivedFields(turn) {
    const split = splitThinkingOutput(turn.rawResponse, turn.streaming);
    turn.isThinking = split.isThinking;
    turn.thoughts = split.thoughts;
    if (turn.mode === "hint") {
        turn.answerText = formatHintResponse(turn.rawResponse, !turn.streaming);
    }
    else if (turn.mode === "explain") {
        turn.answerText = formatExplainResponse(turn.rawResponse, !turn.streaming);
    }
    else if (turn.mode === "code") {
        if (turn.codeDiff !== null) {
            turn.answerText = turn.codeDiff.prose;
        }
        else if (turn.streaming || turn.verifyingCode) {
            turn.answerText =
                formatCodeRationale(turn.rawResponse, false) ||
                    (turn.isThinking ? "" : "Generating minimal fix...");
        }
        else {
            turn.answerText = formatCodeRationale(turn.rawResponse, true);
        }
    }
    else {
        turn.answerText = split.answer;
    }
}
function scheduleCoachStreamRender() {
    if (coachStreamRafId !== null || coachStreamTimerId !== null) {
        return;
    }
    const now = performance.now();
    const elapsed = now - coachLastStreamFlushMs;
    const runFlush = () => {
        coachStreamRafId = null;
        coachStreamTimerId = null;
        coachLastStreamFlushMs = performance.now();
        if (coachActiveStreamingTurn) {
            syncTurnDerivedFields(coachActiveStreamingTurn);
            updateCoachTurnDom(coachActiveStreamingTurn);
            if (coachAutoScroll) {
                coachBodyEl.scrollTop = coachBodyEl.scrollHeight;
            }
        }
    };
    if (elapsed >= COACH_STREAM_RENDER_INTERVAL_MS) {
        coachStreamRafId = requestAnimationFrame(runFlush);
    }
    else {
        coachStreamTimerId = window.setTimeout(() => {
            coachStreamTimerId = null;
            coachStreamRafId = requestAnimationFrame(runFlush);
        }, COACH_STREAM_RENDER_INTERVAL_MS - elapsed);
    }
}
async function runCoachRequest(mode, question, focusedDiagnostic) {
    if (!isCoachAvailable() || !coachOpen)
        return;
    cancelActiveCoachRequest();
    if (mode !== "ask") {
        coachMode = mode;
    }
    coachGlobalError = null;
    const sketchKey = currentCoachSketchKey();
    coachActiveSketchKey = sketchKey;
    const priorHistory = buildRecentCoachHistory(sketchKey);
    const mySeq = coachRequestSeq;
    const abort = new AbortController();
    coachAbortController = abort;
    const backend = activeCoachBackend();
    const modelIdAtStart = activeCoachModelId();
    if (backend.kind === "remote") {
        const validated = remoteCoachBackend.validateEndpoint(coachRemoteEndpoint);
        if (!validated.ok) {
            coachGlobalError = formatCoachError(new Error(validated.error));
            renderCoachPane();
            return;
        }
        if (!coachTrustedHosts.has(validated.hostKey)) {
            coachPendingBannerConfirm = { hostKey: validated.hostKey, baseUrl: validated.baseUrl };
            coachGlobalError = null;
            renderCoachPane();
            return;
        }
    }
    const sketchAtRequest = codeEl.value;
    const basePromptCtx = {
        mode,
        question,
        sketchSource: sketchAtRequest,
        diagnostics: [...currentDiagnostics],
        focusedDiagnostic,
        contextWindow: backend.activeContextWindow(modelIdAtStart),
        history: priorHistory,
    };
    let assembled = assembleCoachPrompt(basePromptCtx);
    const turn = {
        id: coachNextTurnId++,
        mode,
        userLabel: formatUserTurnLabel(mode, question, focusedDiagnostic),
        historyUserText: formatHistoryUserText(mode, question, focusedDiagnostic),
        rawResponse: "",
        thoughts: "",
        answerText: "",
        isThinking: false,
        thoughtsOpen: false,
        streaming: true,
        verifyingCode: false,
        retrievedDocs: assembled.retrievedDocs,
        codeVerify: null,
        codeDiff: null,
        error: null,
    };
    let list = coachHistories.get(sketchKey);
    if (!list) {
        list = [];
        coachHistories.set(sketchKey, list);
    }
    list.push(turn);
    coachActiveStreamingTurn = turn;
    coachAutoScroll = true;
    renderCoachPane();
    coachBodyEl.scrollTop = coachBodyEl.scrollHeight;
    const ready = await ensureCoachModelLoaded();
    if (!ready || mySeq !== coachRequestSeq || abort.signal.aborted) {
        turn.streaming = false;
        if (coachActiveStreamingTurn === turn)
            coachActiveStreamingTurn = null;
        renderCoachPane();
        return;
    }
    const modelId = activeCoachModelId();
    // Re-assemble if loading fell back to a smaller context window or server reported one.
    const activeCtx = backend.activeContextWindow(modelId);
    if (activeCtx !== assembled.contextWindow) {
        const updatedCtx = { ...basePromptCtx, contextWindow: activeCtx };
        assembled = assembleCoachPrompt(updatedCtx);
        turn.retrievedDocs = assembled.retrievedDocs;
    }
    coachStreaming = true;
    coachPrefilling = backend.kind === "webllm";
    renderCoachPane();
    try {
        const full = await backend.streamChat({
            modelId,
            prompt: assembled,
            signal: abort.signal,
            onPrefillDone: () => {
                if (mySeq !== coachRequestSeq || abort.signal.aborted)
                    return;
                if (coachPrefilling) {
                    coachPrefilling = false;
                    renderCoachPane();
                }
            },
            onDelta: (chunk) => {
                if (mySeq !== coachRequestSeq || abort.signal.aborted)
                    return;
                if (coachPrefilling) {
                    coachPrefilling = false;
                    renderCoachPane();
                }
                turn.rawResponse += chunk;
                scheduleCoachStreamRender();
            },
            paceDecode: backend.kind === "webllm" ? paceCoachDecodeForSketch : undefined,
        });
        if (mySeq !== coachRequestSeq || abort.signal.aborted) {
            return;
        }
        clearCoachStreamSchedule();
        coachPrefilling = false;
        coachStreaming = false;
        turn.streaming = false;
        if (full) {
            turn.rawResponse = full;
        }
        if (mode === "code") {
            coachVerifying = true;
            turn.verifyingCode = true;
            syncTurnDerivedFields(turn);
            renderCoachPane();
            const errorLine = focusedDiagnostic?.line ??
                basePromptCtx.diagnostics.find((d) => d.severity === "error")?.line ??
                basePromptCtx.diagnostics[0]?.line ??
                null;
            const verify = await verifyCodeFixWith(turn.rawResponse, compileCandidateViaWorker, {
                originalSource: sketchAtRequest,
                errorLine,
            }, wgslWasmReady ? validateWgslViaWasm : null);
            if (mySeq !== coachRequestSeq || abort.signal.aborted) {
                return;
            }
            coachVerifying = false;
            turn.verifyingCode = false;
            turn.codeVerify = verify;
            if (verify.ok) {
                turn.codeDiff = formatCodeDiffSummary(turn.rawResponse, sketchAtRequest, verify.code, 2);
            }
        }
        syncTurnDerivedFields(turn);
        if (coachActiveStreamingTurn === turn) {
            coachActiveStreamingTurn = null;
        }
        renderCoachPane();
        if (coachAutoScroll) {
            coachBodyEl.scrollTop = coachBodyEl.scrollHeight;
        }
    }
    catch (err) {
        if (mySeq !== coachRequestSeq || abort.signal.aborted) {
            return;
        }
        clearCoachStreamSchedule();
        coachPrefilling = false;
        coachStreaming = false;
        coachVerifying = false;
        turn.streaming = false;
        turn.verifyingCode = false;
        turn.error = formatCoachError(err);
        syncTurnDerivedFields(turn);
        if (coachActiveStreamingTurn === turn) {
            coachActiveStreamingTurn = null;
        }
        renderCoachPane();
    }
}
function renderErrorBoxInto(container, err) {
    container.replaceChildren();
    container.hidden = err === null;
    if (err === null)
        return;
    const summaryEl = document.createElement("div");
    summaryEl.className = "coach-error-summary";
    summaryEl.textContent = err.summary;
    container.appendChild(summaryEl);
    if (err.details && err.details !== err.summary) {
        const detailsEl = document.createElement("details");
        detailsEl.className = "coach-error-details";
        const toggleEl = document.createElement("summary");
        toggleEl.textContent = "[DETAILS]";
        const preEl = document.createElement("pre");
        preEl.className = "coach-error-raw";
        preEl.textContent = err.details;
        detailsEl.append(toggleEl, preEl);
        container.appendChild(detailsEl);
    }
}
function createMdBlockElement(block) {
    const tpl = document.createElement("template");
    tpl.innerHTML = renderMdBlockToHtml(block);
    const el = tpl.content.firstElementChild;
    if (el)
        return el;
    const fallback = document.createElement("div");
    fallback.className = "coach-md-p";
    return fallback;
}
/**
 * Incrementally patches a turn's Markdown container so unchanged leading blocks
 * stay untouched in the DOM while only the active trailing block updates.
 */
function patchTurnMarkdownDom(dom, markdownText) {
    if (dom.lastMarkdownText === markdownText) {
        return;
    }
    dom.lastMarkdownText = markdownText;
    const blocks = parseCoachMarkdown(markdownText);
    if (blocks.length === 0) {
        if (dom.mdBlockKeys.length > 0) {
            dom.mdEl.replaceChildren();
            dom.mdBlockKeys = [];
        }
        dom.mdEl.hidden = true;
        return;
    }
    dom.mdEl.hidden = false;
    const nextKeys = blocks.map(mdBlockKey);
    for (let idx = 0; idx < blocks.length; idx++) {
        const existing = dom.mdEl.children[idx];
        if (existing && dom.mdBlockKeys[idx] === nextKeys[idx]) {
            continue;
        }
        const nextEl = createMdBlockElement(blocks[idx]);
        if (existing) {
            dom.mdEl.replaceChild(nextEl, existing);
        }
        else {
            dom.mdEl.appendChild(nextEl);
        }
    }
    while (dom.mdEl.children.length > blocks.length) {
        dom.mdEl.lastElementChild?.remove();
    }
    dom.mdBlockKeys = nextKeys;
}
function applyVerifiedCoachCode(code) {
    if (code !== codeEl.value) {
        const prevCursor = codeEl.selectionStart ?? codeEl.value.length;
        applyTextareaEdit(codeEl, {
            replaceStart: 0,
            replaceEnd: codeEl.value.length,
            insertText: code,
            cursor: Math.min(prevCursor, code.length),
        });
        closeCompletionPopup();
    }
    persistCurrentCode();
    jumpHighlightLine = null;
    wgslCacheKey = "";
    runWgslValidationNow();
    updateCodeView();
    updateTopBarButtons();
    updateStatusBar();
    if (toolchainReady) {
        requestCompile();
    }
}
function createCoachTurnDom(turn) {
    const rootEl = document.createElement("div");
    rootEl.className = "coach-turn";
    rootEl.dataset.turnId = String(turn.id);
    // User question / trigger label
    const userEl = document.createElement("div");
    userEl.className = "coach-turn-user";
    const promptMark = document.createElement("span");
    promptMark.className = "coach-turn-user-tag";
    promptMark.textContent = ">";
    const userText = document.createElement("span");
    userText.className = "coach-turn-user-text";
    userText.textContent = turn.userLabel;
    userEl.append(promptMark, userText);
    // Assistant reply container
    const assistantEl = document.createElement("div");
    assistantEl.className = "coach-turn-assistant";
    const thoughtsWrapEl = document.createElement("div");
    thoughtsWrapEl.hidden = true;
    const thinkingEl = document.createElement("div");
    thinkingEl.className = "coach-thinking-indicator small muted";
    thinkingEl.textContent = "Thinking...";
    thinkingEl.hidden = true;
    const mdEl = document.createElement("div");
    mdEl.className = "coach-md";
    mdEl.hidden = true;
    const diffEl = document.createElement("div");
    diffEl.hidden = true;
    const errorEl = document.createElement("div");
    errorEl.className = "coach-error-box small";
    errorEl.hidden = true;
    const refsEl = document.createElement("div");
    refsEl.className = "coach-turn-refs small";
    refsEl.hidden = true;
    const verifyEl = document.createElement("div");
    verifyEl.className = "coach-turn-verify small";
    verifyEl.hidden = true;
    assistantEl.append(thoughtsWrapEl, thinkingEl, mdEl, diffEl, errorEl, refsEl, verifyEl);
    rootEl.append(userEl, assistantEl);
    const dom = {
        rootEl,
        thoughtsWrapEl,
        thinkingEl,
        mdEl,
        mdBlockKeys: [],
        lastMarkdownText: "",
        diffEl,
        errorEl,
        refsEl,
        verifyEl,
        lastThoughtsText: "",
        lastDiffKey: "",
        lastErrorKey: "",
        lastRefsKey: "",
        lastVerifyKey: "",
    };
    coachTurnDomMap.set(turn.id, dom);
    updateCoachTurnDom(turn);
    return dom;
}
function updateCoachTurnDom(turn) {
    const dom = coachTurnDomMap.get(turn.id);
    if (!dom)
        return;
    // 1. Collapsed [THOUGHTS] toggle (hidden while still inside an open <think> or if empty)
    const showThoughts = !turn.isThinking && turn.thoughts.length > 0;
    dom.thoughtsWrapEl.hidden = !showThoughts;
    if (showThoughts && dom.lastThoughtsText !== turn.thoughts) {
        dom.lastThoughtsText = turn.thoughts;
        const details = document.createElement("details");
        details.className = "coach-thoughts";
        details.open = turn.thoughtsOpen;
        details.addEventListener("toggle", () => {
            turn.thoughtsOpen = details.open;
        });
        const summary = document.createElement("summary");
        summary.textContent = "[THOUGHTS]";
        const pre = document.createElement("pre");
        pre.className = "coach-thoughts-body";
        pre.textContent = turn.thoughts;
        details.append(summary, pre);
        dom.thoughtsWrapEl.replaceChildren(details);
    }
    // 2. Thinking / reading indicator while waiting for first visible answer text
    const showThinking = turn.streaming && turn.isThinking && turn.answerText.length === 0;
    const showReading = !showThinking &&
        turn.streaming &&
        coachPrefilling &&
        turn.rawResponse.length === 0 &&
        turn.answerText.length === 0;
    dom.thinkingEl.hidden = !(showThinking || showReading);
    if (showThinking) {
        dom.thinkingEl.textContent = "Thinking...";
    }
    else if (showReading) {
        dom.thinkingEl.textContent = "Reading sketch...";
    }
    // 3. Markdown prose / answer body (incremental block diffing)
    patchTurnMarkdownDom(dom, turn.answerText);
    // 4. CODE mode verified diff hunks
    const diffKey = turn.codeDiff ? turn.codeDiff.diffText : "";
    if (dom.lastDiffKey !== diffKey) {
        dom.lastDiffKey = diffKey;
        dom.diffEl.replaceChildren();
        if (turn.codeDiff) {
            dom.diffEl.hidden = false;
            const pre = document.createElement("pre");
            pre.className = "coach-diff-pre";
            if (turn.codeDiff.hunks.length === 0) {
                const noneSpan = document.createElement("span");
                noneSpan.className = "coach-diff-hunk";
                noneSpan.textContent = "(No lines changed.)";
                pre.appendChild(noneSpan);
            }
            else {
                for (let hIdx = 0; hIdx < turn.codeDiff.hunks.length; hIdx++) {
                    const hunk = turn.codeDiff.hunks[hIdx];
                    if (hIdx > 0) {
                        pre.appendChild(document.createTextNode("\n"));
                    }
                    const headerEl = document.createElement("span");
                    headerEl.className = "coach-diff-hunk";
                    headerEl.textContent = `${hunk.header}\n`;
                    pre.appendChild(headerEl);
                    for (let lIdx = 0; lIdx < hunk.lines.length; lIdx++) {
                        const line = hunk.lines[lIdx];
                        const prefix = line.kind === "add" ? "+" : line.kind === "del" ? "-" : " ";
                        const span = document.createElement("span");
                        span.className = `coach-diff-line is-${line.kind}`;
                        const newline = lIdx < hunk.lines.length - 1 || hIdx < turn.codeDiff.hunks.length - 1 ? "\n" : "";
                        span.textContent = `${prefix}${line.text}${newline}`;
                        pre.appendChild(span);
                    }
                }
            }
            dom.diffEl.appendChild(pre);
        }
        else {
            dom.diffEl.hidden = true;
        }
    }
    // 5. Turn error box with [DETAILS]
    const errKey = turn.error ? `${turn.error.summary}\0${turn.error.details}` : "";
    if (dom.lastErrorKey !== errKey) {
        dom.lastErrorKey = errKey;
        renderErrorBoxInto(dom.errorEl, turn.error);
    }
    // 6. Reference links
    const refsKey = turn.retrievedDocs.map((d) => d.slug).join(",");
    if (dom.lastRefsKey !== refsKey) {
        dom.lastRefsKey = refsKey;
        dom.refsEl.replaceChildren();
        dom.refsEl.hidden = turn.retrievedDocs.length === 0;
        if (turn.retrievedDocs.length > 0) {
            const lbl = document.createElement("span");
            lbl.className = "muted";
            lbl.textContent = "REF:";
            dom.refsEl.appendChild(lbl);
            for (const doc of turn.retrievedDocs) {
                const a = document.createElement("a");
                a.className = "coach-ref-link";
                a.href = doc.url;
                a.target = "_blank";
                a.rel = "noopener noreferrer";
                a.textContent = `[${doc.title}]`;
                dom.refsEl.appendChild(a);
            }
        }
    }
    // 7. CODE compile-gate verification & [APPLY]
    const verifyKey = turn.mode === "code"
        ? turn.verifyingCode
            ? "verifying"
            : turn.codeVerify
                ? turn.codeVerify.ok
                    ? `ok:${turn.codeVerify.code.length}`
                    : `fail:${turn.codeVerify.reason}`
                : ""
        : "";
    if (dom.lastVerifyKey !== verifyKey) {
        dom.lastVerifyKey = verifyKey;
        dom.verifyEl.replaceChildren();
        if (!verifyKey) {
            dom.verifyEl.hidden = true;
            dom.verifyEl.classList.remove("is-verified");
        }
        else {
            dom.verifyEl.hidden = false;
            const row = document.createElement("div");
            row.className = "coach-verify-row";
            const statusSpan = document.createElement("span");
            if (turn.verifyingCode) {
                dom.verifyEl.classList.remove("is-verified");
                statusSpan.textContent = "[VERIFYING FIX WITH RUSTC...]";
                row.appendChild(statusSpan);
                dom.verifyEl.appendChild(row);
            }
            else if (turn.codeVerify?.ok) {
                const verifiedCode = turn.codeVerify.code;
                dom.verifyEl.classList.add("is-verified");
                statusSpan.textContent = "[BUILDS OK]";
                const applyBtn = document.createElement("button");
                applyBtn.type = "button";
                applyBtn.className = "tbtn small coach-apply-btn";
                applyBtn.textContent = "[APPLY]";
                applyBtn.addEventListener("click", () => applyVerifiedCoachCode(verifiedCode));
                row.append(statusSpan, applyBtn);
                dom.verifyEl.appendChild(row);
            }
            else if (turn.codeVerify && !turn.codeVerify.ok) {
                dom.verifyEl.classList.remove("is-verified");
                statusSpan.textContent = "No building fix was found.";
                row.appendChild(statusSpan);
                const detail = document.createElement("div");
                detail.className = "small muted";
                detail.textContent = turn.codeVerify.reason;
                dom.verifyEl.append(row, detail);
            }
        }
    }
}
function renderCoachPane() {
    const backend = activeCoachBackend();
    const isRemote = backend.kind === "remote";
    if (isRemote) {
        if (coachRemoteAvailableModels.length > 0) {
            coachModelLabelEl.hidden = true;
            coachRemoteModelBarSelect.hidden = false;
            const currentOptions = Array.from(coachRemoteModelBarSelect.options).map((o) => o.value);
            const needsRebuild = currentOptions.length !== coachRemoteAvailableModels.length ||
                currentOptions.some((v, idx) => v !== coachRemoteAvailableModels[idx]);
            if (needsRebuild) {
                coachRemoteModelBarSelect.replaceChildren();
                for (const m of coachRemoteAvailableModels) {
                    const opt = document.createElement("option");
                    opt.value = m;
                    opt.textContent = m;
                    coachRemoteModelBarSelect.appendChild(opt);
                }
            }
            if (coachRemoteModel && coachRemoteAvailableModels.includes(coachRemoteModel)) {
                coachRemoteModelBarSelect.value = coachRemoteModel;
            }
        }
        else {
            coachModelLabelEl.hidden = false;
            coachRemoteModelBarSelect.hidden = true;
            coachModelLabelEl.textContent = coachRemoteModel || "(no model)";
        }
        btnCoachRefresh.hidden = false;
        btnCoachRemove.hidden = true;
    }
    else {
        const model = findCoachModel(coachSelectedModelId, coachSelfHostedBaseUrl);
        coachModelLabelEl.hidden = false;
        coachRemoteModelBarSelect.hidden = true;
        coachModelLabelEl.textContent = model.retired
            ? `${model.label} (no longer offered)`
            : model.label;
        btnCoachRefresh.hidden = true;
        btnCoachRemove.hidden = false;
    }
    coachModeHintBtn.textContent = coachMode === "hint" ? "[HINT*]" : "[HINT]";
    coachModeExplainBtn.textContent = coachMode === "explain" ? "[EXPLAIN*]" : "[EXPLAIN]";
    coachModeCodeBtn.textContent = coachMode === "code" ? "[CODE*]" : "[CODE]";
    coachModeHintBtn.classList.toggle("muted-btn", coachMode !== "hint");
    coachModeExplainBtn.classList.toggle("muted-btn", coachMode !== "explain");
    coachModeCodeBtn.classList.toggle("muted-btn", coachMode !== "code");
    if (isRemote) {
        coachStatusLabelEl.textContent = coachRemoteLoadingModels
            ? "CONNECTING..."
            : coachStreaming
                ? "STREAMING..."
                : coachVerifying
                    ? "VERIFYING..."
                    : coachPendingBannerConfirm
                        ? "CONFIRM"
                        : coachGlobalError
                            ? "OFFLINE"
                            : "REMOTE";
    }
    else {
        const model = findCoachModel(coachSelectedModelId, coachSelfHostedBaseUrl);
        coachStatusLabelEl.textContent = coachLoadingModel
            ? "LOADING..."
            : coachPrefilling
                ? "READING..."
                : coachStreaming
                    ? "STREAMING..."
                    : coachVerifying
                        ? "VERIFYING..."
                        : backend.isModelLoaded(model.id)
                            ? "READY"
                            : "LOCAL";
    }
    if (!isRemote && coachLoadingModel && coachPausedSketch) {
        coachPreviewNoticeEl.hidden = false;
        coachPreviewNoticeEl.textContent = "Preview paused while local model loads.";
    }
    else if (!isRemote && coachPrefilling && playing && runner?.backendName === "webgpu") {
        coachPreviewNoticeEl.hidden = false;
        coachPreviewNoticeEl.textContent = "Reading prompt (preview throttled on shared GPU)...";
    }
    else {
        coachPreviewNoticeEl.hidden = true;
        coachPreviewNoticeEl.textContent = "";
    }
    if (isRemote && coachPendingBannerConfirm) {
        coachRemoteConfirmBanner.hidden = false;
        coachRemoteConfirmBannerText.textContent = remoteHostNoticeMessage(coachPendingBannerConfirm.hostKey);
    }
    else {
        coachRemoteConfirmBanner.hidden = true;
        coachRemoteConfirmBannerText.textContent = "";
    }
    renderErrorBoxInto(coachErrorBoxEl, coachGlobalError);
    const inputBlocked = isRemote && coachPendingBannerConfirm !== null;
    coachInputEl.disabled = inputBlocked;
    btnCoachAsk.disabled = inputBlocked;
    coachInputEl.placeholder = inputBlocked
        ? "Confirm remote server above first..."
        : "Ask about your sketch...";
    const turns = getCoachTurns(coachActiveSketchKey);
    btnCoachClear.hidden = turns.length === 0;
    if (coachRenderedSketchKey !== coachActiveSketchKey) {
        coachRenderedSketchKey = coachActiveSketchKey;
        coachThreadEl.replaceChildren();
        for (const turn of turns) {
            const dom = coachTurnDomMap.get(turn.id) ?? createCoachTurnDom(turn);
            coachThreadEl.appendChild(dom.rootEl);
            updateCoachTurnDom(turn);
        }
    }
    else {
        for (const turn of turns) {
            let dom = coachTurnDomMap.get(turn.id);
            if (!dom) {
                dom = createCoachTurnDom(turn);
                coachThreadEl.appendChild(dom.rootEl);
            }
            else {
                if (!dom.rootEl.isConnected) {
                    coachThreadEl.appendChild(dom.rootEl);
                }
                updateCoachTurnDom(turn);
            }
        }
    }
    coachThreadEl.hidden = turns.length === 0;
    coachIntroEl.hidden = turns.length > 0 || coachStreaming || coachLoadingModel;
    if (!coachIntroEl.hidden) {
        coachIntroEl.textContent =
            coachMode === "hint"
                ? "HINT mode: short nudge + reference link (no full code).\nClick [EXPLAIN] on any problem below, or ask about your sketch."
                : coachMode === "explain"
                    ? "EXPLAIN mode: beginner-friendly prose explanation of errors and Hipparchia APIs.\nClick [EXPLAIN] on any problem below, or ask a question."
                    : "CODE mode: suggests a minimal fix, shows changed lines, and compiles with rustc before [APPLY] appears.";
    }
    btnCoachAsk.hidden = coachStreaming;
    btnCoachStop.hidden = !coachStreaming;
}
function rebuildQuickSelect() {
    exampleSelect.replaceChildren();
    if (activeDoc?.kind === "shared") {
        const sharedGroup = document.createElement("optgroup");
        sharedGroup.label = "SHARED";
        const opt = document.createElement("option");
        opt.value = "shared";
        opt.textContent = activeDoc.filename;
        sharedGroup.appendChild(opt);
        exampleSelect.appendChild(sharedGroup);
    }
    if (userSketches.length > 0) {
        const userGroup = document.createElement("optgroup");
        userGroup.label = "MY SKETCHES";
        for (const sk of userSketches) {
            const opt = document.createElement("option");
            opt.value = `user:${sk.id}`;
            opt.textContent = sk.filename;
            userGroup.appendChild(opt);
        }
        exampleSelect.appendChild(userGroup);
    }
    const exGroup = document.createElement("optgroup");
    exGroup.label = "EXAMPLES";
    for (const ex of examples) {
        const opt = document.createElement("option");
        opt.value = `example:${ex.id}`;
        opt.textContent = ex.filename;
        exGroup.appendChild(opt);
    }
    exampleSelect.appendChild(exGroup);
    if (activeDoc) {
        exampleSelect.value =
            activeDoc.kind === "example"
                ? `example:${activeDoc.example.id}`
                : activeDoc.kind === "user"
                    ? `user:${activeDoc.sketch.id}`
                    : "shared";
    }
}
function updateStatusBar() {
    const dirtyMark = isSourceDirtySinceCompile() ? " [+]" : "";
    const fname = `${currentFilename()}${dirtyMark}`;
    let buildPart;
    if (shareStatusText) {
        buildPart = shareStatusText;
    }
    else if (!toolchainReady) {
        buildPart = lastCompileStatusText;
    }
    else if (runtimeError) {
        buildPart = "RUNTIME ERR";
    }
    else if (gifExporting) {
        buildPart = "EXPORTING GIF...";
    }
    else {
        buildPart = lastCompileStatusText;
    }
    const leftText = `HIPPARCHIA | ${fname} | ${buildPart}`;
    statusLeft.textContent = leftText;
    statusLeft.title = leftText;
    const pos = offsetToLineCol(codeEl.value, codeEl.selectionStart ?? 0);
    const loopText = loopPlayback ? "LOOP:ON" : "LOOP:OFF";
    let playbackPart;
    if (runner) {
        const fc = runner.frameCount;
        const tfps = runner.targetFps;
        const framePart = runner.duration !== undefined ? `F:${fc}/${runner.duration}` : `F:${fc}`;
        const active = playing && !document.hidden && !coachPausedSketch;
        const stateTag = !playing
            ? "PAUSED"
            : coachPausedSketch
                ? "PAUSED (AI)"
                : document.hidden
                    ? "IDLE"
                    : "PLAY";
        const fpsPart = active
            ? `${measuredFps().toFixed(1)}/${tfps}fps`
            : `0.0/${tfps}fps`;
        const zoomVal = effectiveZoomFactor();
        playbackPart = `${stateTag} ${framePart} ${fpsPart} ${runner.width}x${runner.height}@${zoomVal.toFixed(1)}x`;
    }
    else {
        playbackPart = "NO SKETCH";
    }
    statusRight.textContent = `${playbackPart} | ${loopText} | Ln ${pos.line}, Col ${pos.col} |`;
}
function recordFrameTimestamp(nowMs) {
    frameTimestamps.push(nowMs);
    const cutoff = nowMs - 1000;
    while (frameTimestamps.length > 0 && frameTimestamps[0] < cutoff) {
        frameTimestamps.shift();
    }
}
function measuredFps() {
    const len = frameTimestamps.length;
    if (len < 2)
        return 0;
    const spanSec = (frameTimestamps[len - 1] - frameTimestamps[0]) / 1000;
    if (spanSec <= 1e-6)
        return 0;
    return (len - 1) / spanSec;
}
function updateCodeView() {
    const text = codeEl.value;
    const lines = text.split("\n");
    const lineCount = Math.max(1, lines.length);
    // Match desktop gutter sizing: space for E/W tag + right-aligned line digits
    const digits = Math.max(2, String(lineCount).length);
    const gutterWidth = Math.max(58, 26 + digits * 8 + 10);
    codeGutter.style.flexBasis = `${gutterWidth}px`;
    // Map 1-based line number -> highest severity + hover diagnostic summary
    const lineDiag = new Map();
    for (const d of currentDiagnostics) {
        const existing = lineDiag.get(d.line);
        const prefix = d.severity === "error" ? "[ERR]" : "[WRN]";
        const detail = d.label && d.label !== d.message ? `${d.message} -- ${d.label}` : d.message;
        const summary = `${prefix} ${d.code ? `[${d.code}] ` : ""}${detail} (${d.line}:${d.col})`;
        if (!existing) {
            lineDiag.set(d.line, { severity: d.severity, messages: [summary] });
        }
        else {
            if (d.severity === "error")
                existing.severity = "error";
            existing.messages.push(summary);
        }
    }
    const gutterFrag = document.createDocumentFragment();
    for (let ln = 1; ln <= lineCount; ln++) {
        const info = lineDiag.get(ln);
        const isJump = jumpHighlightLine === ln;
        const gRow = document.createElement("div");
        gRow.className = "gutter-row";
        if (info?.severity === "error")
            gRow.classList.add("is-error");
        else if (info?.severity === "warning")
            gRow.classList.add("is-warning");
        else if (isJump)
            gRow.classList.add("is-jump");
        if (info)
            gRow.title = info.messages.join("\n");
        const tag = document.createElement("span");
        tag.className = "gutter-tag";
        tag.textContent =
            info?.severity === "error" ? "E" : info?.severity === "warning" ? "W" : "";
        const num = document.createElement("span");
        num.className = "gutter-num";
        num.textContent = String(ln);
        gRow.append(tag, num);
        gRow.addEventListener("click", () => jumpToLineCol(ln, 1));
        gutterFrag.appendChild(gRow);
    }
    // Vim-style `~` tildes on empty rows below EOF (right-aligned like desktop)
    const visibleRows = Math.ceil(codeEl.clientHeight / LINE_HEIGHT_PX) + 2;
    const tildeCount = Math.max(0, visibleRows - lineCount);
    for (let i = 0; i < tildeCount; i++) {
        const tRow = document.createElement("div");
        tRow.className = "gutter-tilde";
        tRow.textContent = "~";
        gutterFrag.appendChild(tRow);
    }
    codeGutter.replaceChildren(gutterFrag);
    codeSyntaxInner.innerHTML = renderHighlightedCodeHtml(text, currentDiagnostics, jumpHighlightLine);
    syncCodeScroll();
}
function syncCodeScroll() {
    codeGutter.scrollTop = codeEl.scrollTop;
    codeSyntax.scrollTop = codeEl.scrollTop;
    codeSyntax.scrollLeft = codeEl.scrollLeft;
    if (completionOpen) {
        positionCompletionPopup();
    }
    if (docPopupOpen && !docPopupPinned) {
        closeDocPopup();
    }
}
// ---------------------------------------------------------------------------
// Autocomplete popup, doc lookup (F2 + hover) & live WGSL validation
// ---------------------------------------------------------------------------
function measureCodeCharWidth() {
    if (cachedCharWidth !== null && cachedCharWidth > 0) {
        return cachedCharWidth;
    }
    if (!measureCanvasCtx) {
        measureCanvasCtx = document.createElement("canvas").getContext("2d");
    }
    if (measureCanvasCtx) {
        const style = window.getComputedStyle(codeEl);
        measureCanvasCtx.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
        const w = measureCanvasCtx.measureText("MMMMMMMMMM").width / 10;
        if (Number.isFinite(w) && w > 2) {
            cachedCharWidth = w;
            return w;
        }
    }
    return 7.8;
}
function visualColumnForOffset(text, offset) {
    const clamped = Math.max(0, Math.min(offset, text.length));
    let line = 1;
    let lineStart = 0;
    for (let i = 0; i < clamped; i++) {
        if (text.charCodeAt(i) === 10) {
            line += 1;
            lineStart = i + 1;
        }
    }
    let visualCol = 0;
    for (let i = lineStart; i < clamped; i++) {
        if (text.charCodeAt(i) === 9 /* '\t' */) {
            visualCol += 4 - (visualCol % 4);
        }
        else {
            visualCol += 1;
        }
    }
    return { line, visualCol };
}
function caretClientRect(offset) {
    const rect = codeEl.getBoundingClientRect();
    const { line, visualCol } = visualColumnForOffset(codeEl.value, offset);
    const charW = measureCodeCharWidth();
    const left = rect.left + CODE_PAD_LEFT_PX + visualCol * charW - codeEl.scrollLeft;
    const top = rect.top + CODE_PAD_TOP_PX + (line - 1) * LINE_HEIGHT_PX - codeEl.scrollTop;
    return { left, top, bottom: top + LINE_HEIGHT_PX };
}
function positionFixedBox(box, anchorLeft, anchorTop, anchorBottom) {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const boxW = Math.min(460, Math.max(240, box.offsetWidth || 440));
    const boxH = box.offsetHeight || 190;
    const x = Math.max(8, Math.min(anchorLeft, vw - boxW - 8));
    const rawY = anchorBottom + boxH + 8 <= vh
        ? anchorBottom + 2
        : anchorTop - boxH - 2;
    const y = Math.max(8, Math.min(rawY, vh - boxH - 8));
    box.style.left = `${Math.round(x)}px`;
    box.style.top = `${Math.round(y)}px`;
}
function positionCompletionPopup() {
    if (!completionOpen)
        return;
    const anchor = caretClientRect(codeEl.selectionStart ?? 0);
    positionFixedBox(completionPopupEl, anchor.left, anchor.top, anchor.bottom);
}
function closeCompletionPopup() {
    completionOpen = false;
    completionItems = [];
    completionSelected = 0;
    completionPopupEl.hidden = true;
}
function closeDocPopup() {
    if (hoverDocTimer !== null) {
        window.clearTimeout(hoverDocTimer);
        hoverDocTimer = null;
    }
    docPopupOpen = false;
    docPopupPinned = false;
    docPopupEl.hidden = true;
}
function renderCompletionPopup() {
    if (!completionOpen || completionItems.length === 0) {
        closeCompletionPopup();
        return;
    }
    if (completionSelected >= completionItems.length) {
        completionSelected = 0;
    }
    const frag = document.createDocumentFragment();
    for (let i = 0; i < completionItems.length; i++) {
        const item = completionItems[i];
        const row = document.createElement("div");
        row.className = i === completionSelected ? "completion-row is-selected" : "completion-row";
        row.setAttribute("role", "option");
        row.setAttribute("aria-selected", i === completionSelected ? "true" : "false");
        const left = document.createElement("span");
        left.className = "completion-row-left";
        const kind = document.createElement("span");
        kind.className = "completion-kind";
        kind.textContent = `[${kindBadge(item.kind).padEnd(4, " ")}]`;
        const lbl = document.createElement("span");
        lbl.className = "completion-label";
        lbl.textContent = item.label;
        left.append(kind, lbl);
        const sig = document.createElement("span");
        sig.className = "completion-row-sig";
        sig.textContent = item.signature;
        row.append(left, sig);
        row.addEventListener("mousedown", (ev) => {
            ev.preventDefault();
            acceptCompletion(i);
        });
        frag.appendChild(row);
    }
    completionListEl.replaceChildren(frag);
    const selected = completionItems[completionSelected];
    completionSigEl.textContent = selected.signature;
    completionDocEl.textContent = selected.doc;
    completionDocEl.hidden = selected.doc.length === 0;
    completionPopupEl.hidden = false;
    positionCompletionPopup();
    const selRow = completionListEl.children[completionSelected];
    selRow?.scrollIntoView({ block: "nearest" });
}
function updateCompletions(manual) {
    closeDocPopup();
    const selStart = codeEl.selectionStart ?? 0;
    const selEnd = codeEl.selectionEnd ?? selStart;
    if (!manual && selStart !== selEnd) {
        closeCompletionPopup();
        return;
    }
    const query = queryCompletions(codeEl.value, selStart, manual);
    if (!query || query.items.length === 0) {
        closeCompletionPopup();
        return;
    }
    if (!manual && query.items.length === 1 && query.items[0].label === query.prefix && query.prefix.length > 0) {
        closeCompletionPopup();
        return;
    }
    completionOpen = true;
    completionItems = query.items;
    completionSelected = manual ? 0 : Math.min(completionSelected, query.items.length - 1);
    completionReplaceStart = query.replaceStart;
    completionReplaceEnd = query.replaceEnd;
    renderCompletionPopup();
}
function acceptCompletion(indexOverride) {
    if (!completionOpen || completionItems.length === 0)
        return;
    const idx = Math.max(0, Math.min(indexOverride ?? completionSelected, completionItems.length - 1));
    const item = completionItems[idx];
    const { nextCode, nextCursor } = applyCompletionInsert(codeEl.value, completionReplaceStart, completionReplaceEnd, item.insert);
    closeCompletionPopup();
    codeEl.value = nextCode;
    codeEl.focus();
    codeEl.setSelectionRange(nextCursor, nextCursor);
    persistCurrentCode();
    jumpHighlightLine = null;
    updateCodeView();
    updateTopBarButtons();
    updateStatusBar();
    scheduleWgslValidation();
    scheduleAutoCompile();
}
function showDocPopupForItem(item, anchorLeft, anchorTop, anchorBottom, pinned) {
    docPopupCategoryEl.textContent = `[${item.category}]`;
    docPopupSigEl.textContent = item.signature;
    const body = item.details || item.doc;
    docPopupBodyEl.textContent = body;
    docPopupBodyEl.hidden = body.length === 0;
    docPopupOpen = true;
    docPopupPinned = pinned;
    docPopupEl.hidden = false;
    positionFixedBox(docPopupEl, anchorLeft, anchorTop, anchorBottom);
}
function toggleDocPopupAtCaret() {
    closeCompletionPopup();
    if (docPopupOpen && docPopupPinned) {
        closeDocPopup();
        return;
    }
    const pos = codeEl.selectionStart ?? 0;
    const item = lookupDocAtCursor(codeEl.value, pos);
    if (!item) {
        closeDocPopup();
        return;
    }
    const anchor = caretClientRect(pos);
    showDocPopupForItem(item, anchor.left, anchor.top, anchor.bottom, true);
}
function offsetFromClientPoint(clientX, clientY) {
    const rect = codeEl.getBoundingClientRect();
    const relX = clientX - rect.left + codeEl.scrollLeft - CODE_PAD_LEFT_PX;
    const relY = clientY - rect.top + codeEl.scrollTop - CODE_PAD_TOP_PX;
    if (relX < 0 || relY < 0)
        return null;
    const lineIdx = Math.floor(relY / LINE_HEIGHT_PX);
    const lines = codeEl.value.split("\n");
    if (lineIdx < 0 || lineIdx >= lines.length)
        return null;
    const targetVisualCol = Math.floor(relX / measureCodeCharWidth());
    const lineText = lines[lineIdx];
    let visual = 0;
    let colIdx = 0;
    while (colIdx < lineText.length && visual < targetVisualCol) {
        if (lineText.charCodeAt(colIdx) === 9) {
            visual += 4 - (visual % 4);
        }
        else {
            visual += 1;
        }
        colIdx += 1;
    }
    let offset = 0;
    for (let i = 0; i < lineIdx; i++) {
        offset += lines[i].length + 1;
    }
    return offset + colIdx;
}
function refreshMergedDiagnostics() {
    currentDiagnostics = mergeDiagnostics(compilerDiagnostics, wgslDiagnostics);
    updateCodeView();
    renderOutputPane();
}
function runWgslValidationNow() {
    if (!wgslWasmReady)
        return;
    const source = codeEl.value;
    const blocks = extractWgslBlocks(source);
    const nextKey = blocks
        .map((b) => `${b.startLine}:${b.startCol}:${b.wgslSource}\0${b.uniforms
        .map((u) => `${u.name}:${u.wgslType}`)
        .join(",")}`)
        .join("\u0001");
    if (nextKey === wgslCacheKey) {
        return;
    }
    wgslCacheKey = nextKey;
    const nextDiags = buildWgslDiagnostics(source, currentFilename(), validateWgslViaWasm);
    const changed = nextDiags.length !== wgslDiagnostics.length ||
        nextDiags.some((d, idx) => d.line !== wgslDiagnostics[idx]?.line ||
            d.col !== wgslDiagnostics[idx]?.col ||
            d.message !== wgslDiagnostics[idx]?.message);
    wgslDiagnostics = nextDiags;
    if (changed) {
        refreshMergedDiagnostics();
    }
}
function scheduleWgslValidation() {
    if (wgslValidateTimer !== null) {
        window.clearTimeout(wgslValidateTimer);
    }
    wgslValidateTimer = window.setTimeout(() => {
        wgslValidateTimer = null;
        runWgslValidationNow();
    }, WGSL_VALIDATE_DEBOUNCE_MS);
}
function jumpToLineCol(line, col) {
    const offset = lineColToOffset(codeEl.value, line, col);
    jumpHighlightLine = line;
    setFocusedPane("code");
    codeEl.focus();
    codeEl.setSelectionRange(offset, offset);
    const targetScrollTop = Math.max(0, (line - 1) * LINE_HEIGHT_PX - codeEl.clientHeight / 3);
    codeEl.scrollTop = targetScrollTop;
    updateCodeView();
    updateStatusBar();
}
function jumpDiagnostic(forward) {
    if (currentDiagnostics.length === 0)
        return;
    const len = currentDiagnostics.length;
    selectedDiagIdx = forward
        ? (selectedDiagIdx + 1) % len
        : (selectedDiagIdx + len - 1) % len;
    const d = currentDiagnostics[selectedDiagIdx];
    if (d) {
        jumpToLineCol(d.line, d.col);
        renderDiagnosticsList();
    }
}
function updateOutputToolbar() {
    const count = currentDiagnostics.length;
    tabProblems.textContent =
        outputTab === "problems" ? `[PROBLEMS (${count})*]` : `[PROBLEMS (${count})]`;
    tabRaw.textContent = outputTab === "raw" ? "[RAW*]" : "[RAW]";
    outputToolchainEl.textContent = `rustc ${rustcVersion}`;
}
function applyMissingSketchMacroFix(snippet) {
    const nextSource = appendSketchMacro(codeEl.value, snippet);
    codeEl.value = nextSource;
    persistCurrentCode();
    const lines = nextSource.replace(/\n$/, "").split("\n");
    const lastLine = Math.max(1, lines.length);
    jumpToLineCol(lastLine, 1);
    updateTopBarButtons();
    if (toolchainReady) {
        requestCompile();
    }
}
function renderDiagnosticsList() {
    if (currentDiagnostics.length > 0 && selectedDiagIdx >= currentDiagnostics.length) {
        selectedDiagIdx = currentDiagnostics.length - 1;
    }
    problemsRuntimeErr.hidden = runtimeError === null;
    if (runtimeError !== null) {
        problemsRuntimeErr.textContent = `[RUNTIME] ${runtimeError}`;
    }
    problemsGifErr.hidden = gifExportError === null;
    if (gifExportError !== null) {
        problemsGifErr.textContent = `[GIF] ${gifExportError}`;
    }
    diagListEl.replaceChildren();
    if (currentDiagnostics.length === 0) {
        problemsEmpty.hidden = false;
        problemsEmpty.textContent = buildStatusDetail;
        return;
    }
    const missingMainFix = hasMissingMainError(currentDiagnostics)
        ? detectMissingSketchMacro(codeEl.value)
        : null;
    problemsEmpty.hidden = true;
    for (let idx = 0; idx < currentDiagnostics.length; idx++) {
        const diag = currentDiagnostics[idx];
        const li = document.createElement("li");
        li.className = "diag-row";
        if (focusedPane === "output" && idx === selectedDiagIdx) {
            li.classList.add("is-selected");
        }
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "diag-item";
        btn.title = "Click or press Enter to jump to line";
        const tag = diag.severity === "error" ? "[ERR]" : "[WRN]";
        const headline = diag.code ? `[${diag.code}] ${diag.message}` : diag.message;
        const detail = diag.label && diag.label !== diag.message
            ? `${headline} -- ${diag.label}`
            : headline;
        const lineStr = String(diag.line).padStart(4, " ");
        const colStr = String(diag.col).padEnd(3, " ");
        btn.textContent = `${tag} ${lineStr}:${colStr} ${detail}`;
        btn.addEventListener("click", () => {
            selectedDiagIdx = idx;
            jumpToLineCol(diag.line, diag.col);
        });
        li.appendChild(btn);
        if (diag.severity === "error" && diag.code === "E0601" && missingMainFix !== null) {
            const fixBtn = document.createElement("button");
            fixBtn.type = "button";
            fixBtn.className = "diag-fix-btn";
            fixBtn.textContent = `[ADD ${missingMainFix}]`;
            fixBtn.title = `Append \`${missingMainFix}\` to this file`;
            fixBtn.addEventListener("click", (ev) => {
                ev.stopPropagation();
                applyMissingSketchMacroFix(missingMainFix);
            });
            li.appendChild(fixBtn);
        }
        if (isCoachAvailable() && coachOpen) {
            const explainBtn = document.createElement("button");
            explainBtn.type = "button";
            explainBtn.className = "diag-explain-btn";
            explainBtn.textContent = "[EXPLAIN]";
            explainBtn.title = "Ask local AI Coach to explain this diagnostic";
            explainBtn.addEventListener("click", (ev) => {
                ev.stopPropagation();
                selectedDiagIdx = idx;
                void runCoachRequest("explain", "", diag);
            });
            li.appendChild(explainBtn);
        }
        diagListEl.appendChild(li);
    }
}
function renderOutputPane() {
    updateOutputToolbar();
    renderDiagnosticsList();
    const sections = [];
    if (runtimeError) {
        sections.push(`[RUNTIME ERROR]\n${runtimeError}`);
    }
    if (gifExportError) {
        sections.push(`[GIF EXPORT ERROR]\n${gifExportError}`);
    }
    if (sketchLogs.length > 0) {
        sections.push(`[SKETCH LOG]\n${sketchLogs.join("\n")}`);
    }
    if (lastRawCompilerOutput.trim().length > 0) {
        sections.push(lastRawCompilerOutput.trim());
    }
    else {
        sections.push(buildStatusDetail);
    }
    outputRawEl.textContent = sections.join("\n\n");
    if (outputTab === "raw") {
        outputScrollEl.scrollTop = outputScrollEl.scrollHeight;
    }
}
function effectiveZoomFactor() {
    if (selectZoom.value !== "auto") {
        const manual = Number(selectZoom.value);
        if (Number.isFinite(manual) && manual > 0)
            return manual;
    }
    return runner ? Math.max(0.25, runner.zoom) : 4.0;
}
function fitPreservingAspect(desiredW, desiredH, boundsW, boundsH) {
    if (desiredW <= 0 || desiredH <= 0 || boundsW <= 0 || boundsH <= 0) {
        return [Math.max(1, desiredW), Math.max(1, desiredH)];
    }
    const scale = Math.min(boundsW / desiredW, boundsH / desiredH, 1.0);
    return [Math.max(1, Math.round(desiredW * scale)), Math.max(1, Math.round(desiredH * scale))];
}
function applyCanvasSize() {
    const w = runner ? runner.width : 128;
    const h = runner ? runner.height : 128;
    const zoom = effectiveZoomFactor();
    const desiredW = w * zoom;
    const desiredH = h * zoom;
    const availW = Math.max(64, renderBody.clientWidth - 24);
    const availH = Math.max(64, renderBody.clientHeight - 24);
    const [displayW, displayH] = fitPreservingAspect(desiredW, desiredH, availW, availH);
    canvas.style.width = `${displayW}px`;
    canvas.style.height = `${displayH}px`;
}
function updateGifToolbarControls() {
    const active = runner;
    const hasRunner = active !== null;
    btnExportGif.hidden = gifExporting;
    btnExportGif.disabled = !hasRunner || gifExporting;
    gifExportStatus.hidden = !gifExporting;
    if (!active || gifExporting) {
        gifFixedInfo.hidden = true;
        gifCustomControls.hidden = true;
    }
    else if (active.gifConfig) {
        const cfg = active.gifConfig;
        const effFrames = active.duration !== undefined && active.duration < cfg.frames
            ? active.duration
            : cfg.frames;
        gifFixedInfo.hidden = false;
        gifFixedInfo.textContent = `${cfg.fps}fps/${effFrames}f`;
        gifCustomControls.hidden = true;
    }
    else {
        gifFixedInfo.hidden = true;
        gifCustomControls.hidden = false;
        inputGifFps.value = String(exportFps);
        inputGifFrames.value = String(exportFrames);
    }
    if (gifPreview) {
        const under = isWithinGifBudget(gifPreview.fileSize);
        btnGifPill.hidden = false;
        btnGifPill.textContent = `[GIF ${fmtKb(gifPreview.fileSize)}/128KB]`;
        btnGifPill.classList.toggle("is-gif-ok", under);
        btnGifPill.classList.toggle("is-gif-over", !under);
    }
    else {
        btnGifPill.hidden = true;
    }
}
function updatePlaybackHud() {
    const hasRunner = runner !== null;
    if (!hasRunner && pendingSharedRun) {
        btnPlay.disabled = false;
        btnPlay.textContent = "[RUN]";
        btnPlay.title = "Compile and run shared sketch (Ctrl/Cmd+P or Ctrl/Cmd+S)";
    }
    else {
        btnPlay.disabled = !hasRunner;
        btnPlay.textContent = playing ? "[PAUSE]" : "[PLAY]";
        btnPlay.title = "Play / Pause (Ctrl/Cmd+P or Alt+P)";
    }
    btnRestart.disabled = !hasRunner;
    btnStep.disabled = !hasRunner || playing;
    btnLoop.textContent = loopPlayback ? "[LOOP:ON]" : "[LOOP:OFF]";
    updateGifToolbarControls();
    updateStatusBar();
}
function presentFrame(frame) {
    lastFrame = frame;
    if (canvas.width !== frame.width || canvas.height !== frame.height) {
        canvas.width = frame.width;
        canvas.height = frame.height;
        ctx2d.imageSmoothingEnabled = false;
        applyCanvasSize();
    }
    ctx2d.imageSmoothingEnabled = false;
    const copy = new Uint8ClampedArray(frame.rgba.length);
    copy.set(frame.rgba);
    ctx2d.putImageData(new ImageData(copy, frame.width, frame.height), 0, 0);
    renderOverlay.hidden = true;
    updatePlaybackHud();
}
function stopLoop() {
    if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
    }
}
async function stepOnce() {
    const active = runner;
    if (!active || stepInFlight)
        return;
    stepInFlight = true;
    try {
        if (active.shouldExit) {
            if (loopPlayback) {
                canvasMouse.applyTo(active, pointerDown);
                await active.restart();
                if (runner !== active)
                    return;
                canvasMouse.applyTo(active, pointerDown);
            }
            else {
                playing = false;
                stopLoop();
                updatePlaybackHud();
                return;
            }
        }
        if (runner !== active)
            return;
        const frame = await active.step();
        if (runner !== active)
            return;
        recordFrameTimestamp(performance.now());
        presentFrame(frame);
        const logs = active.takeLogs();
        if (logs.length > 0) {
            for (const line of logs) {
                sketchLogs.push(line);
                if (sketchLogs.length > MAX_SKETCH_LOGS)
                    sketchLogs.shift();
            }
            renderOutputPane();
        }
        if (active.shouldExit && !loopPlayback) {
            playing = false;
            stopLoop();
            updatePlaybackHud();
        }
    }
    catch (err) {
        playing = false;
        stopLoop();
        runtimeError = String(err);
        setOutputOpen(true);
        setOutputTab("raw");
        renderOutputPane();
        updateTopBarButtons();
        updatePlaybackHud();
    }
    finally {
        stepInFlight = false;
        if (stepDoneWaiters.length > 0) {
            const waiters = stepDoneWaiters.splice(0, stepDoneWaiters.length);
            for (const w of waiters)
                w();
        }
    }
}
function tick(nowMs) {
    if (!playing || !runner || document.hidden || coachPausedSketch) {
        rafId = null;
        return;
    }
    const baseIntervalMs = 1000 / Math.max(1, runner.targetFps);
    const intervalMs = coachPrefilling && runner.backendName === "webgpu"
        ? Math.max(baseIntervalMs, COACH_PREFILL_SKETCH_INTERVAL_MS)
        : baseIntervalMs;
    if (lastTickMs === 0) {
        lastTickMs = nowMs;
    }
    const dt = Math.min(nowMs - lastTickMs, intervalMs * 4);
    lastTickMs = nowMs;
    accumulatorMs += dt;
    if (accumulatorMs >= intervalMs && !stepInFlight) {
        accumulatorMs = accumulatorMs % intervalMs;
        void stepOnce();
    }
    rafId = requestAnimationFrame(tick);
}
function startLoop() {
    stopLoop();
    lastTickMs = 0;
    accumulatorMs = 0;
    if (playing && runner && !document.hidden && !coachPausedSketch) {
        rafId = requestAnimationFrame(tick);
    }
}
async function swapRunningSketch(wasmBytes) {
    const gen = ++swapGeneration;
    const preferWebGpu = selectBackend.value !== "cpu";
    const initialMouse = canvasMouse.lastPosition
        ? { ...canvasMouse.lastPosition, pressed: pointerDown }
        : undefined;
    const candidate = await loadSketch(wasmBytes, {
        preferWebGpu,
        images: preloadedImages,
        initialMouse,
    });
    if (gen !== swapGeneration) {
        candidate.dispose();
        return;
    }
    canvasMouse.applyTo(candidate, pointerDown);
    let firstFrame;
    try {
        firstFrame = await candidate.step();
    }
    catch (err) {
        candidate.dispose();
        throw err;
    }
    if (gen !== swapGeneration) {
        candidate.dispose();
        return;
    }
    stopLoop();
    const prev = runner;
    runner = candidate;
    lastGoodWasmBytes = wasmBytes;
    runtimeError = null;
    frameTimestamps = [performance.now()];
    sketchLogs = [...candidate.takeLogs()];
    if (!candidate.gifConfig) {
        exportFrames = Math.max(1, candidate.duration ?? DEFAULT_EXPORT_FRAMES);
    }
    if (prev) {
        prev.dispose();
    }
    applyCanvasSize();
    presentFrame(firstFrame);
    renderNotice.hidden = true;
    renderNotice.textContent = "";
    if (candidate.shouldExit && !loopPlayback) {
        playing = false;
    }
    else {
        playing = true;
    }
    updatePlaybackHud();
    if (playing) {
        startLoop();
    }
}
function resolveCompileWaiters() {
    if (compiling || pendingCompile)
        return;
    const list = compileWaiters.splice(0, compileWaiters.length);
    for (const fn of list)
        fn();
}
function resetPreviewForLoad() {
    if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
        debounceTimer = null;
    }
    activeJobId = nextJobId++;
    swapGeneration += 1;
    stopLoop();
    if (runner) {
        runner.dispose();
        runner = null;
    }
    lastFrame = null;
    lastSubmittedSource = null;
    lastGoodWasmBytes = null;
    runtimeError = null;
    frameTimestamps = [];
    sketchLogs = [];
    lastRawCompilerOutput = "";
    ctx2d.clearRect(0, 0, canvas.width, canvas.height);
    renderNotice.hidden = true;
    renderNotice.textContent = "";
}
function stopRunningSketchForReview() {
    resetPreviewForLoad();
}
function runSharedSketch() {
    if (!pendingSharedRun)
        return;
    pendingSharedRun = false;
    hideEditorNotice();
    if (toolchainReady) {
        requestCompile();
    }
    else {
        lastCompileStatusText = "LOADING TOOLCHAIN...";
        buildStatusDetail = "Waiting for toolchain to finish loading...";
        renderOverlay.hidden = false;
        renderOverlay.textContent = "LOADING TOOLCHAIN...";
        updatePlaybackHud();
        updateStatusBar();
        renderOutputPane();
    }
}
function scheduleAutoCompile() {
    if (!autoCompile || !toolchainReady || pendingSharedRun)
        return;
    if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
    }
    debounceTimer = window.setTimeout(() => {
        debounceTimer = null;
        if (codeEl.value !== lastSubmittedSource) {
            requestCompile();
        }
    }, AUTO_COMPILE_DEBOUNCE_MS);
}
function requestCompile() {
    if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
        debounceTimer = null;
    }
    if (pendingSharedRun) {
        pendingSharedRun = false;
        if (!btnNoticeRun.hidden) {
            hideEditorNotice();
        }
    }
    if (!toolchainReady || !worker)
        return;
    if (compiling) {
        pendingCompile = true;
        lastCompileStatusText = "BUILDING...";
        buildStatusDetail = "Compiling sketch to wasm32-unknown-unknown...";
        updateStatusBar();
        updateTopBarButtons();
        renderOutputPane();
        return;
    }
    const source = codeEl.value;
    const filename = currentFilename();
    compiling = true;
    pendingCompile = false;
    lastSubmittedSource = source;
    activeJobId = nextJobId++;
    lastCompileStatusText = "BUILDING...";
    buildStatusDetail = "Compiling sketch to wasm32-unknown-unknown...";
    updateStatusBar();
    updateTopBarButtons();
    renderOutputPane();
    worker.postMessage({
        type: "compile",
        id: activeJobId,
        source,
        filename,
    });
}
async function handleCompileResult(msg) {
    compiling = false;
    const isStale = msg.id !== activeJobId;
    const rawDiag = [msg.stderr, msg.stdout].filter(Boolean).join("\n").trim();
    if (!isStale) {
        lastRawCompilerOutput = rawDiag;
        compilerDiagnostics = parseRustcDiagnostics(msg.stderr || "");
        currentDiagnostics = mergeDiagnostics(compilerDiagnostics, wgslDiagnostics);
        selectedDiagIdx = 0;
        jumpHighlightLine = null;
        if (msg.ok && msg.wasmBytes) {
            lastCompileOk = true;
            lastGoodCompileMs = msg.totalMs;
            buildStatusDetail = "No errors or warnings.";
            try {
                await swapRunningSketch(msg.wasmBytes);
                if (msg.id === activeJobId) {
                    lastCompileStatusText = `READY ${fmtSecs(msg.totalMs)}`;
                    renderOutputPane();
                }
            }
            catch (err) {
                if (msg.id === activeJobId) {
                    runtimeError = String(err);
                    lastCompileStatusText = "RUNTIME ERR";
                    if (runner) {
                        renderNotice.hidden = false;
                        renderNotice.textContent = "RUNTIME ERROR -- PREVIOUS SKETCH RUNNING";
                    }
                    setOutputOpen(true);
                    setOutputTab("raw");
                    renderOutputPane();
                }
            }
        }
        else {
            lastCompileOk = false;
            const errCount = currentDiagnostics.filter((d) => d.severity === "error").length;
            const summary = errCount > 0
                ? `${errCount} compile error${errCount === 1 ? "" : "s"}.`
                : "Compilation failed.";
            buildStatusDetail = summary;
            lastCompileStatusText = runner
                ? `ERR ${fmtSecs(msg.totalMs)} (PREV RUNNING)`
                : `ERR ${fmtSecs(msg.totalMs)}`;
            if (runner) {
                renderNotice.hidden = false;
                renderNotice.textContent = "COMPILE ERROR -- PREVIOUS SKETCH RUNNING";
            }
            else {
                renderOverlay.hidden = false;
                renderOverlay.textContent = "COMPILE ERROR\nCHECK [OUTPUT] BELOW";
            }
            setOutputOpen(true);
            setOutputTab(currentDiagnostics.length > 0 ? "problems" : "raw");
            renderOutputPane();
        }
        if (msg.id === activeJobId) {
            updateCodeView();
            updateTopBarButtons();
            updatePlaybackHud();
        }
    }
    if (!pendingSharedRun && (pendingCompile || codeEl.value !== lastSubmittedSource)) {
        pendingCompile = false;
        requestCompile();
    }
    else {
        pendingCompile = false;
        resolveCompileWaiters();
    }
}
function onWorkerMessage(ev) {
    const msg = ev.data;
    if (msg.type === "progress") {
        const pct = msg.total > 0 ? Math.min(100, Math.round((msg.received / msg.total) * 100)) : 0;
        const progressText = msg.total > 0
            ? `LOADING TOOLCHAIN ${pct}% (${fmtBytes(msg.received)} / ${fmtBytes(msg.total)})`
            : msg.phase.toUpperCase();
        lastCompileStatusText = progressText;
        buildStatusDetail = progressText;
        if (!runner) {
            renderOverlay.hidden = false;
            renderOverlay.textContent = `${msg.phase}\n${msg.total > 0 ? `${fmtBytes(msg.received)} / ${fmtBytes(msg.total)} (${pct}%)` : ""}`;
        }
        updateStatusBar();
        renderOutputPane();
        return;
    }
    if (msg.type === "ready") {
        toolchainReady = true;
        rustcVersion = msg.bundleInfo?.rustcVersion ?? "1.96.0-dev";
        lastRawCompilerOutput = `Toolchain rustc ${rustcVersion} initialized in ${fmtSecs(msg.timings.totalInitMs)} (download ${Math.round(msg.timings.downloadMs)}ms, wasm compile ${Math.round(msg.timings.wasmCompileMs)}ms, sysroot ${Math.round(msg.timings.poolInitMs)}ms).`;
        if (pendingSharedRun) {
            lastCompileStatusText = "SHARED (NOT RUN)";
            buildStatusDetail = "Shared sketch loaded. Review the code, then press Run (or Ctrl/Cmd+S).";
            renderOverlay.hidden = false;
            renderOverlay.textContent = "SHARED SKETCH\nREVIEW CODE, THEN PRESS RUN";
            updateStatusBar();
            updateTopBarButtons();
            updatePlaybackHud();
            renderOutputPane();
            return;
        }
        lastCompileStatusText = `READY ${fmtSecs(msg.timings.totalInitMs)}`;
        buildStatusDetail = "Save the sketch (Ctrl/Cmd+S) to compile.";
        updateStatusBar();
        updateTopBarButtons();
        renderOutputPane();
        if (codeEl.value.trim().length > 0) {
            requestCompile();
        }
        return;
    }
    if (msg.type === "result") {
        const verifyCb = coachVerifyJobs.get(msg.id);
        if (verifyCb) {
            coachVerifyJobs.delete(msg.id);
            if (msg.ok) {
                verifyCb({ ok: true });
            }
            else {
                const diags = parseRustcDiagnostics(msg.stderr || "");
                const first = diags[0]
                    ? `line ${diags[0].line}: ${diags[0].code ? `[${diags[0].code}] ` : ""}${diags[0].message}`
                    : (msg.stderr || "Compilation failed.").split("\n")[0];
                verifyCb({ ok: false, error: first });
            }
            return;
        }
        void handleCompileResult(msg);
        return;
    }
    if (msg.type === "error") {
        if (msg.id !== null) {
            const verifyCb = coachVerifyJobs.get(msg.id);
            if (verifyCb) {
                coachVerifyJobs.delete(msg.id);
                verifyCb({ ok: false, error: msg.message });
                return;
            }
        }
        compiling = false;
        lastCompileOk = false;
        lastCompileStatusText = "WORKER ERROR";
        buildStatusDetail = "Compiler worker error.";
        lastRawCompilerOutput = msg.message;
        setOutputOpen(true);
        setOutputTab("raw");
        renderOutputPane();
        updateStatusBar();
        updateTopBarButtons();
        resolveCompileWaiters();
    }
}
// Document management (examples + local user sketches + open/new/save)
function persistActiveDocPointer() {
    if (!activeDoc)
        return;
    if (activeDoc.kind === "example") {
        storageSet("activeDoc", `example:${activeDoc.example.id}`);
        storageSet("activeExample", activeDoc.example.id);
    }
    else if (activeDoc.kind === "user") {
        storageSet("activeDoc", `user:${activeDoc.sketch.id}`);
    }
}
function loadDocumentIntoEditor(doc, source, shouldCompile, syncUrl = true, awaitingManualRun = false) {
    resetPreviewForLoad();
    activeDoc = doc;
    pendingSharedRun = awaitingManualRun;
    if (shareStatusText) {
        setShareStatus(null, 0);
    }
    const nextCoachKey = currentCoachSketchKey();
    if (nextCoachKey !== coachActiveSketchKey) {
        cancelActiveCoachRequest();
        coachActiveSketchKey = nextCoachKey;
        coachGlobalError = null;
        coachAutoScroll = true;
        if (coachOpen) {
            renderCoachPane();
        }
    }
    persistActiveDocPointer();
    if (syncUrl) {
        hideEditorNotice();
        syncBrowserUrl(doc.kind === "example" ? doc.example.id : null);
    }
    codeEl.value = source;
    codeEl.scrollTop = 0;
    codeEl.scrollLeft = 0;
    codeEl.setSelectionRange(0, 0);
    jumpHighlightLine = null;
    closeCompletionPopup();
    closeDocPopup();
    compilerDiagnostics = [];
    wgslDiagnostics = [];
    wgslCacheKey = "";
    currentDiagnostics = [];
    selectedDiagIdx = 0;
    gifExportError = null;
    rebuildQuickSelect();
    runWgslValidationNow();
    updateCodeView();
    updateTopBarButtons();
    updatePlaybackHud();
    updateStatusBar();
    renderOutputPane();
    if (explorerOpen) {
        renderExplorerTree();
    }
    if (shouldCompile && toolchainReady && !pendingSharedRun) {
        renderOverlay.hidden = false;
        renderOverlay.textContent = "COMPILING SKETCH...";
        requestCompile();
    }
}
function selectExampleById(id, shouldCompile = true, syncUrl = true) {
    const ex = examples.find((e) => e.id === id) ?? examples[0];
    if (!ex)
        return;
    const saved = storageGet(`code.${ex.id}`);
    loadDocumentIntoEditor({ kind: "example", example: ex }, saved ?? ex.source, shouldCompile, syncUrl);
}
function selectUserSketchById(id, shouldCompile = true, syncUrl = true) {
    const sk = userSketches.find((s) => s.id === id);
    if (!sk)
        return;
    loadDocumentIntoEditor({ kind: "user", sketch: sk }, sk.source, shouldCompile, syncUrl);
}
function insertPreservedUserSketch(filename, source) {
    const entry = {
        id: `sk_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
        filename,
        source,
    };
    userSketches.push(entry);
    userSketches.sort((a, b) => a.filename.toLowerCase().localeCompare(b.filename.toLowerCase()));
    return entry;
}
function createUserSketch(baseStem, source, exactFilename) {
    const filename = exactFilename
        ? exactFilename.endsWith(".rs")
            ? exactFilename
            : `${exactFilename}.rs`
        : nextAvailableFilename(baseStem);
    const existing = exactFilename
        ? userSketches.find((s) => s.filename.toLowerCase() === filename.toLowerCase())
        : undefined;
    if (existing) {
        existing.source = source;
        saveUserSketches();
        loadDocumentIntoEditor({ kind: "user", sketch: existing }, source, true);
        setFocusedPane("code");
        codeEl.focus();
        return existing;
    }
    const entry = {
        id: `sk_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
        filename,
        source,
    };
    userSketches.push(entry);
    userSketches.sort((a, b) => a.filename.toLowerCase().localeCompare(b.filename.toLowerCase()));
    saveUserSketches();
    loadDocumentIntoEditor({ kind: "user", sketch: entry }, source, true);
    setFocusedPane("code");
    codeEl.focus();
    return entry;
}
function deleteUserSketch(id) {
    const idx = userSketches.findIndex((s) => s.id === id);
    if (idx === -1)
        return;
    const wasActive = activeDoc?.kind === "user" && activeDoc.sketch.id === id;
    userSketches.splice(idx, 1);
    saveUserSketches();
    if (wasActive) {
        if (userSketches.length > 0) {
            selectUserSketchById(userSketches[Math.min(idx, userSketches.length - 1)].id, true);
        }
        else if (examples.length > 0) {
            selectExampleById(examples[0].id, true);
        }
    }
    else {
        rebuildQuickSelect();
        if (explorerOpen)
            renderExplorerTree();
    }
}
function createNewSketch() {
    createUserSketch("untitled", DEFAULT_SKETCH_SOURCE);
}
function createFromTemplate(tpl) {
    createUserSketch(tpl.id, tpl.source);
}
function duplicateExample(ex) {
    const source = activeDoc?.kind === "example" && activeDoc.example.id === ex.id
        ? codeEl.value
        : storageGet(`code.${ex.id}`) ?? ex.source;
    createUserSketch(ex.id, source);
}
function resetCurrentExample() {
    if (!activeDoc || activeDoc.kind !== "example")
        return;
    storageRemove(`code.${activeDoc.example.id}`);
    loadDocumentIntoEditor({ kind: "example", example: activeDoc.example }, activeDoc.example.source, true, false);
}
function persistCurrentCode() {
    if (!activeDoc)
        return;
    if (activeDoc.kind === "example") {
        if (codeEl.value === activeDoc.example.source) {
            storageRemove(`code.${activeDoc.example.id}`);
        }
        else {
            storageSet(`code.${activeDoc.example.id}`, codeEl.value);
        }
    }
    else if (activeDoc.kind === "user") {
        activeDoc.sketch.source = codeEl.value;
        saveUserSketches();
    }
    else if (codeEl.value !== activeDoc.source) {
        // Promote modified shared sketch into MY SKETCHES so edits are never lost.
        const filename = nextAvailableFilename("shared");
        const entry = insertPreservedUserSketch(filename, codeEl.value);
        saveUserSketches();
        activeDoc = { kind: "user", sketch: entry };
        persistActiveDocPointer();
        rebuildQuickSelect();
        if (explorerOpen)
            renderExplorerTree();
    }
}
function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function saveAndDownloadCurrentFile() {
    persistCurrentCode();
    const blob = new Blob([codeEl.value], { type: "text/plain;charset=utf-8" });
    triggerBlobDownload(blob, currentFilename());
    if (toolchainReady && (isSourceDirtySinceCompile() || pendingSharedRun)) {
        requestCompile();
    }
}
function openLocalFileDialog() {
    fileOpenInput.value = "";
    fileOpenInput.click();
}
// GIF export & 128 KB budget preview + Optimize tab (matches crates/hipparchia-editor/src/gif_export.rs)
function syncRangeTrackFill(input) {
    const min = Number(input.min) || 0;
    const max = Number(input.max) || 100;
    const val = Number(input.value);
    const pct = max > min && Number.isFinite(val)
        ? Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100))
        : 0;
    input.style.setProperty("--range-pct", `${pct.toFixed(2)}%`);
}
function renderGifPreviewModal() {
    if (!gifPreview)
        return;
    const p = gifPreview;
    const under = isWithinGifBudget(p.fileSize);
    const ratio = p.fileSize / GIF_BUDGET_BYTES;
    const pct = Math.round(ratio * 100);
    const status = under ? "OK" : "OVER BUDGET";
    const delta = p.originalFileSize > 0 && p.fileSize !== p.originalFileSize
        ? ` (${p.fileSize > p.originalFileSize ? "+" : ""}${Math.round(((p.fileSize - p.originalFileSize) / p.originalFileSize) * 100)}%)`
        : "";
    const isOptimize = p.activeTab === "optimize";
    gifModal.classList.toggle("is-optimize-tab", isOptimize);
    btnGifTabPreview.classList.toggle("is-active", !isOptimize);
    btnGifTabPreview.setAttribute("aria-selected", String(!isOptimize));
    btnGifTabOptimize.classList.toggle("is-active", isOptimize);
    btnGifTabOptimize.setAttribute("aria-selected", String(isOptimize));
    gifOptimizePanel.hidden = !isOptimize;
    gifReencodeStatus.hidden = !p.reencoding;
    btnGifDownload.disabled = p.reencoding;
    gifSizeLabel.textContent = `${fmtKb(p.fileSize)} / 128.0 KB (${pct}%) [${status}]${delta}`;
    gifSizeLabel.className = under ? "is-gif-ok" : "is-gif-over";
    gifBudgetFill.style.width = `${Math.min(100, Math.max(0, ratio * 100))}%`;
    gifBudgetFill.className = `gif-budget-fill ${under ? "bg-gif-ok" : "bg-gif-over"}`;
    const delayMs = p.options.delayCs * 10;
    const effFps = (1000 / Math.max(10, delayMs)).toFixed(1);
    gifMetaLine.textContent = `${p.width}x${p.height} | ${p.frames} frames | ${delayMs} ms (${effFps} fps) | ${p.fileSize} bytes`;
    gifFilenameLine.textContent = p.filename;
    const maxDim = Math.max(p.width, p.height);
    const scale = maxDim > 0 ? Math.min(4, 256 / maxDim) : 2;
    gifPreviewImg.src = p.url;
    gifPreviewImg.style.width = `${Math.max(1, Math.round(p.width * scale))}px`;
    gifPreviewImg.style.height = `${Math.max(1, Math.round(p.height * scale))}px`;
    gifFrameSummary.textContent = `${p.frames} FRAMES @ ${effFps} FPS`;
    // Sync Optimize tab controls
    const currentSpeed = effectiveSpeedMultiplier(p.fps, p.options.delayCs, p.options.frameSkip);
    gifOptimizePanel
        .querySelectorAll("[data-gif-speed]")
        .forEach((btn) => {
        const mult = Number(btn.dataset.gifSpeed);
        btn.classList.toggle("is-active", Math.abs(currentSpeed - mult) < 0.08);
    });
    gifOptDelayInput.value = String(Math.min(1000, Math.max(10, delayMs)));
    syncRangeTrackFill(gifOptDelayInput);
    gifOptDelayVal.textContent = `${delayMs} ms`;
    gifOptimizePanel
        .querySelectorAll("[data-gif-skip]")
        .forEach((btn) => {
        const skip = Number(btn.dataset.gifSkip);
        btn.classList.toggle("is-active", p.options.frameSkip === skip);
        btn.disabled = skip > 1 && p.srcFrames <= 1;
    });
    gifOptSkipVal.textContent = `(${computeOutputFrameCount(p.srcFrames, p.options.frameSkip)}f)`;
    gifOptColorsInput.value = String(p.options.colors);
    syncRangeTrackFill(gifOptColorsInput);
    gifOptColorsVal.textContent = `${p.options.colors} grays`;
    gifOptimizePanel
        .querySelectorAll("[data-gif-dither]")
        .forEach((btn) => {
        const d = Number(btn.dataset.gifDither);
        btn.classList.toggle("is-active", p.options.dither === d);
    });
    gifOptimizePanel
        .querySelectorAll("[data-gif-scale]")
        .forEach((btn) => {
        const s = Number(btn.dataset.gifScale);
        btn.classList.toggle("is-active", p.options.scale === s);
    });
    const scaledDims = computeOutputDimensions(p.srcWidth, p.srcHeight, p.options.scale);
    gifOptScaleVal.textContent = `(${scaledDims.width}x${scaledDims.height})`;
    gifOptLossyInput.value = String(p.options.lossy);
    syncRangeTrackFill(gifOptLossyInput);
    gifOptLossyVal.textContent = p.options.lossy === 0 ? "off" : String(p.options.lossy);
    gifOptLossyVal.classList.toggle("muted", p.options.lossy === 0);
    btnGifOptDiff.classList.toggle("is-active", p.options.frameDiff);
    btnGifOptDiff.setAttribute("aria-pressed", String(p.options.frameDiff));
    btnGifOptDiff.textContent = p.options.frameDiff ? "[ON: transparency diff]" : "[OFF]";
    const isForever = p.options.loopCount === 0;
    btnGifOptLoopForever.classList.toggle("is-active", isForever);
    btnGifOptLoopTimes.classList.toggle("is-active", !isForever);
    gifOptLoopNInput.hidden = isForever;
    gifOptLoopNInput.value = String(p.loopTimesValue);
    const parsedTarget = parseTargetSizeKb(gifOptTargetKbInput.value);
    btnGifOptFit.disabled = p.reencoding || parsedTarget === null;
    btnGifOptReset.disabled = isDefaultGifOptimizeOptions(p.options, p.fps);
    if (p.targetStatus) {
        gifOptTargetStatus.hidden = false;
        gifOptTargetStatus.textContent = p.targetStatus.summary;
        gifOptTargetStatus.className = `gif-opt-status small ${p.targetStatus.fits ? "is-gif-ok" : "is-gif-over"}`;
    }
    else if (parsedTarget !== null) {
        const fitsNow = p.fileSize <= parsedTarget;
        gifOptTargetStatus.hidden = false;
        gifOptTargetStatus.textContent = fitsNow
            ? `Fits target (${fmtKb(p.fileSize)} <= ${fmtKb(parsedTarget)})`
            : `Over target (${fmtKb(p.fileSize)} > ${fmtKb(parsedTarget)}) — click [FIT TO TARGET]`;
        gifOptTargetStatus.className = `gif-opt-status small ${fitsNow ? "is-gif-ok" : "is-gif-over"}`;
    }
    else {
        gifOptTargetStatus.hidden = true;
        gifOptTargetStatus.textContent = "";
    }
}
function applyOptimizedGifOutput(bytes, width, height, frames, options, targetStatus) {
    if (!gifPreview)
        return;
    const blob = new Blob([new Uint8Array(bytes)], { type: "image/gif" });
    const url = URL.createObjectURL(blob);
    URL.revokeObjectURL(gifPreview.url);
    gifPreview.url = url;
    gifPreview.bytes = bytes;
    gifPreview.fileSize = bytes.byteLength;
    gifPreview.width = width;
    gifPreview.height = height;
    gifPreview.frames = frames;
    gifPreview.options = normalizeGifOptimizeOptions(options);
    if (gifPreview.options.loopCount > 0) {
        gifPreview.loopTimesValue = gifPreview.options.loopCount;
    }
    if (targetStatus !== null) {
        gifPreview.targetStatus = targetStatus;
    }
    renderGifPreviewModal();
    updatePlaybackHud();
}
function scheduleGifOptimizeJob(job) {
    if (!gifPreview)
        return;
    gifOptimizeGeneration += 1;
    const generation = gifOptimizeGeneration;
    gifPreview.reencoding = true;
    if (job.kind === "encode") {
        gifPreview.targetStatus = null;
    }
    renderGifPreviewModal();
    const queued = job.kind === "encode"
        ? { kind: "encode", generation, options: normalizeGifOptimizeOptions(job.options) }
        : {
            kind: "fit",
            generation,
            options: normalizeGifOptimizeOptions(job.options),
            targetBytes: job.targetBytes,
        };
    if (gifOptimizeInFlight) {
        gifOptimizePending = queued;
        return;
    }
    void runGifOptimizeJob(queued);
}
async function runGifOptimizeJob(job) {
    gifOptimizeInFlight = true;
    try {
        if (job.kind === "encode") {
            const out = await gifOptimizeClient.encode(job.options);
            if (gifPreview && job.generation === gifOptimizeGeneration) {
                gifPreview.reencoding = false;
                applyOptimizedGifOutput(out.bytes, out.width, out.height, out.frames, out.options, null);
            }
        }
        else {
            const out = await gifOptimizeClient.fitTargetSize(job.options, job.targetBytes);
            if (gifPreview && job.generation === gifOptimizeGeneration) {
                gifPreview.reencoding = false;
                applyOptimizedGifOutput(out.bytes, out.width, out.height, out.frames, out.options, {
                    fits: out.fits,
                    summary: out.summary,
                });
            }
        }
    }
    catch (err) {
        if (gifPreview && job.generation === gifOptimizeGeneration) {
            gifPreview.reencoding = false;
            gifExportError = String(err);
            renderGifPreviewModal();
            setOutputOpen(true);
            renderOutputPane();
        }
    }
    finally {
        gifOptimizeInFlight = false;
        const next = gifOptimizePending;
        gifOptimizePending = null;
        if (next) {
            void runGifOptimizeJob(next);
        }
    }
}
async function exportCurrentGif(download = false) {
    if (gifExporting || !runner)
        return null;
    const active = runner;
    const cfg = active.gifConfig;
    let fps;
    let frames;
    if (cfg) {
        fps = Math.max(1, cfg.fps);
        frames = Math.max(1, active.duration !== undefined && active.duration < cfg.frames
            ? active.duration
            : cfg.frames);
    }
    else {
        fps = Math.max(1, Math.min(60, Number.parseInt(inputGifFps.value, 10) || exportFps));
        frames = Math.max(1, Math.min(1000, Number.parseInt(inputGifFrames.value, 10) || exportFrames));
        exportFps = fps;
        exportFrames = frames;
    }
    gifExporting = true;
    gifExportError = null;
    gifExportStatus.textContent = `EXPORTING 0/${frames}...`;
    updatePlaybackHud();
    let encodedCount = 0;
    try {
        const recorded = await active.recordGifFrames({
            fps,
            frames,
            onProgress: (done, total) => {
                encodedCount = done;
                gifExportStatus.textContent = `EXPORTING ${done}/${total}...`;
            },
        });
        const defaults = defaultGifOptimizeOptions(recorded.fps);
        gifOptimizeGeneration += 1;
        gifOptimizePending = null;
        await gifOptimizeClient.loadSession(recorded);
        const encoded = await gifOptimizeClient.encode(defaults);
        const bytes = encoded.bytes;
        const filename = `${currentSketchStem()}.gif`;
        const blob = new Blob([new Uint8Array(bytes)], { type: "image/gif" });
        const url = URL.createObjectURL(blob);
        if (gifPreview) {
            URL.revokeObjectURL(gifPreview.url);
        }
        gifPreview = {
            url,
            bytes,
            filename,
            fileSize: bytes.byteLength,
            originalFileSize: bytes.byteLength,
            width: recorded.width,
            height: recorded.height,
            srcWidth: recorded.width,
            srcHeight: recorded.height,
            fps: recorded.fps,
            frames: encodedCount || recorded.frames.length,
            srcFrames: recorded.frames.length,
            activeTab: "preview",
            options: defaults,
            loopTimesValue: 1,
            targetStatus: null,
            reencoding: false,
        };
        if (download) {
            triggerBlobDownload(blob, filename);
        }
        renderGifPreviewModal();
        setGifPreviewOpen(true);
        return gifPreview;
    }
    catch (err) {
        gifExportError = String(err);
        setOutputOpen(true);
        renderOutputPane();
        return null;
    }
    finally {
        gifExporting = false;
        updatePlaybackHud();
    }
}
function buildExplorerRows() {
    const query = explorerFilterInput.value.trim().toLowerCase();
    const rows = [];
    const matchingUsers = userSketches.filter((s) => !query || s.filename.toLowerCase().includes(query));
    rows.push({
        kind: "section",
        section: "my",
        label: `MY SKETCHES (${matchingUsers.length})`,
        expanded: explorerMyOpen,
    });
    if (explorerMyOpen) {
        if (matchingUsers.length === 0 && !query) {
            rows.push({ kind: "emptyMyAction" });
        }
        else {
            matchingUsers.forEach((sketch, idx) => {
                rows.push({
                    kind: "user",
                    sketch,
                    isLast: idx + 1 === matchingUsers.length,
                });
            });
        }
    }
    const matchingTpls = BUNDLED_TEMPLATES.filter((t) => !query ||
        t.title.toLowerCase().includes(query) ||
        t.id.includes(query) ||
        t.description.toLowerCase().includes(query));
    rows.push({
        kind: "section",
        section: "templates",
        label: `TEMPLATES (${matchingTpls.length})`,
        expanded: explorerTemplatesOpen,
    });
    if (explorerTemplatesOpen) {
        matchingTpls.forEach((tpl, idx) => {
            rows.push({
                kind: "template",
                tpl,
                isLast: idx + 1 === matchingTpls.length,
            });
        });
    }
    const matchingExamples = examples.filter((ex) => !query || ex.id.toLowerCase().includes(query) || ex.filename.toLowerCase().includes(query));
    rows.push({
        kind: "section",
        section: "examples",
        label: `EXAMPLES (${matchingExamples.length})`,
        expanded: explorerExamplesOpen,
    });
    if (explorerExamplesOpen) {
        matchingExamples.forEach((ex, idx) => {
            rows.push({
                kind: "example",
                ex,
                isLast: idx + 1 === matchingExamples.length,
            });
        });
    }
    return rows;
}
function toggleExplorerSection(section) {
    if (section === "my")
        explorerMyOpen = !explorerMyOpen;
    else if (section === "templates")
        explorerTemplatesOpen = !explorerTemplatesOpen;
    else
        explorerExamplesOpen = !explorerExamplesOpen;
    renderExplorerTree();
}
function activateExplorerRow(row) {
    switch (row.kind) {
        case "section":
            toggleExplorerSection(row.section);
            break;
        case "emptyMyAction":
            openLocalFileDialog();
            break;
        case "user":
            selectUserSketchById(row.sketch.id, true);
            break;
        case "template":
            createFromTemplate(row.tpl);
            break;
        case "example":
            selectExampleById(row.ex.id, true);
            break;
    }
}
function renderExplorerTree() {
    const rows = buildExplorerRows();
    if (rows.length > 0 && explorerCursor >= rows.length) {
        explorerCursor = rows.length - 1;
    }
    const frag = document.createDocumentFragment();
    rows.forEach((row, idx) => {
        const div = document.createElement("div");
        div.className = "tree-row";
        div.setAttribute("role", "treeitem");
        const isCursor = focusedPane === "explorer" && idx === explorerCursor;
        const isActive = (row.kind === "user" &&
            activeDoc?.kind === "user" &&
            activeDoc.sketch.id === row.sketch.id) ||
            (row.kind === "example" &&
                activeDoc?.kind === "example" &&
                activeDoc.example.id === row.ex.id);
        if (isCursor)
            div.classList.add("is-cursor");
        else if (isActive)
            div.classList.add("is-active");
        const label = document.createElement("span");
        label.className = "tree-label";
        const actions = document.createElement("span");
        actions.className = "tree-actions";
        if (row.kind === "section") {
            label.textContent = `${row.expanded ? "[-]" : "[+]"} ${row.label}`;
        }
        else if (row.kind === "emptyMyAction") {
            label.classList.add("tree-muted");
            label.textContent = "└─ [Open .rs file...]";
        }
        else if (row.kind === "user") {
            const branch = row.isLast ? "└─" : "├─";
            const mark = isActive ? "*" : " ";
            label.textContent = `${branch}${mark}${row.sketch.filename}`;
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "tree-action";
            delBtn.textContent = "[del]";
            delBtn.title = `Remove ${row.sketch.filename} from local browser storage`;
            delBtn.addEventListener("click", (ev) => {
                ev.stopPropagation();
                deleteUserSketch(row.sketch.id);
            });
            actions.appendChild(delBtn);
        }
        else if (row.kind === "template") {
            const branch = row.isLast ? "└─" : "├─";
            label.textContent = `${branch} ${row.tpl.title}`;
            div.title = row.tpl.description;
            const newBtn = document.createElement("button");
            newBtn.type = "button";
            newBtn.className = "tree-action";
            newBtn.textContent = "[new]";
            newBtn.addEventListener("click", (ev) => {
                ev.stopPropagation();
                explorerCursor = idx;
                createFromTemplate(row.tpl);
            });
            actions.appendChild(newBtn);
        }
        else if (row.kind === "example") {
            const branch = row.isLast ? "└─" : "├─";
            const mark = isActive ? "*" : " ";
            label.textContent = `${branch}${mark}${row.ex.id}`;
            const dupBtn = document.createElement("button");
            dupBtn.type = "button";
            dupBtn.className = "tree-action";
            dupBtn.textContent = "[dup]";
            dupBtn.title = "Duplicate into My Sketches (d)";
            dupBtn.addEventListener("click", (ev) => {
                ev.stopPropagation();
                explorerCursor = idx;
                duplicateExample(row.ex);
            });
            actions.appendChild(dupBtn);
        }
        div.append(label);
        if (actions.childElementCount > 0) {
            div.append(actions);
        }
        div.addEventListener("click", () => {
            explorerCursor = idx;
            setFocusedPane("explorer");
            activateExplorerRow(row);
        });
        frag.appendChild(div);
    });
    explorerTreeEl.replaceChildren(frag);
}
// Help overlay content (matches crates/hipparchia-editor/src/help.rs + browser-safe alternatives)
function renderHelpOverlayContent() {
    const coreShortcuts = [
        ["Ctrl/Cmd+S", "Save locally & live-reload sketch"],
        ["Ctrl/Cmd+Shift+S", "Save locally & download .rs file"],
        ["Alt+O (Ctrl/Cmd+O)", "Open local sketch file (.rs)"],
        ["Alt+N", "New sketch from starter (Cmd+N reserved)"],
        ["Alt+2 / Alt+3", "Focus Code / Render pane (Cmd+1..4 reserved)"],
        ["Ctrl/Cmd+P / Alt+P", "Play / Pause preview (F5 reloads browser)"],
        ["Alt+R", "Restart preview from frame 1 (Cmd+R reloads)"],
        ["F6", "Step one frame (when paused)"],
        ["Ctrl/Cmd+L / Alt+L", "Toggle Loop playback"],
        ["Ctrl/Cmd+D / Alt+D", "Duplicate active example into My Sketches"],
        ["Ctrl/Cmd+I", "Invert theme (Dark / Light)"],
        ["F1 or Ctrl/Cmd+/", "Toggle this Help overlay"],
        ["Esc", "Close active overlay"],
    ];
    const moduleShortcuts = [
        ["Ctrl+Space", "[Code] Trigger autocomplete (Up/Down, Tab/Enter, Esc)"],
        ["F2", "[Code] Show documentation for symbol at cursor"],
        ["Ctrl/Cmd+Shift+H", "[Global] Toggle 9-color / greyscale syntax"],
        ["Ctrl/Cmd+B", "[Global] Toggle Explorer sidebar"],
        ["Alt+1", "[Global] Focus Explorer pane"],
        ["j/k, Up/Down, Enter", "[Explorer] Navigate tree & open / create"],
        ["d / /", "[Explorer] Duplicate example / Filter tree"],
        ["Ctrl/Cmd+J", "[Global] Toggle Output pane"],
        ["Alt+4", "[Global] Focus Output pane"],
        ["F8 / Shift+F8", "[Global] Jump to next / previous diagnostic"],
        ["j/k, Enter, Tab", "[Output] Select diagnostic, jump, Problems/Raw"],
        ["Ctrl/Cmd+E / Alt+E", "[Global] Export GIF (128 KB preview, Optimize tab & download)"],
    ];
    if (aiPolicy !== "off") {
        moduleShortcuts.push(["Ctrl/Cmd+K", "[Global] Toggle opt-in AI Coach (WebGPU or remote server)"]);
    }
    const modules = [
        ["syntax", "Rust & WGSL Syntax Highlighting (9-color + greyscale)"],
        ["autocomplete", "Static API + WGSL Autocomplete, Docs & Live WGSL Check"],
        ["explorer", "File Explorer (My Sketches, Templates, Examples)"],
        ["output", "Output & Diagnostics (Problems / Raw + log)"],
        ["gif-export", "GIF Export, 128 KB Budget Preview & Optimize Tab"],
        ["compiler", "In-Browser rustc.wasm + WebGPU/CPU Runtime"],
    ];
    if (aiPolicy !== "off") {
        modules.push(["coach", "AI Coach (opt-in WebLLM on WebGPU or remote OpenAI-compatible server)"]);
    }
    const pad = (s, w) => (s.length >= w ? `${s} ` : s.padEnd(w, " "));
    const fmtLines = (items, colW) => items.map(([k, d]) => `  ${pad(k, colW)} ${d}`).join("\n");
    helpBody.replaceChildren();
    const addSection = (title, text, muted = false) => {
        const h = document.createElement("div");
        h.className = "help-section-title";
        h.textContent = title;
        const hr = document.createElement("hr");
        hr.className = "thin-hrule";
        const pre = document.createElement("pre");
        pre.className = muted ? "help-pre is-muted" : "help-pre";
        pre.textContent = text;
        helpBody.append(h, hr, pre);
    };
    addSection("CORE SHORTCUTS", fmtLines(coreShortcuts, 21));
    addSection("MODULE SHORTCUTS", fmtLines(moduleShortcuts, 21));
    addSection(`LOADED BUILT-IN MODULES (${modules.length})`, fmtLines(modules, 14), true);
}
function updateMouseFromEvent(ev, pressed) {
    if (!runner)
        return;
    const rect = canvas.getBoundingClientRect();
    const pos = canvasMouse.recordFromClient(ev.clientX, ev.clientY, rect, runner.width, runner.height);
    if (!pos)
        return;
    runner.setMouse(pos.x, pos.y, pressed);
}
// Resizable splitters
function bindSplitters() {
    splitExplorerCode.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        splitExplorerCode.classList.add("is-dragging");
        const startX = ev.clientX;
        const startW = paneExplorer.getBoundingClientRect().width;
        const onMove = (e) => {
            const next = Math.max(180, Math.min(380, startW + (e.clientX - startX)));
            paneExplorer.style.flexBasis = `${next}px`;
            applyCanvasSize();
        };
        const onUp = () => {
            splitExplorerCode.classList.remove("is-dragging");
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
    });
    splitCodeRender.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        splitCodeRender.classList.add("is-dragging");
        const startX = ev.clientX;
        const startW = paneCode.getBoundingClientRect().width;
        const totalW = mainSplit.getBoundingClientRect().width;
        const explorerW = explorerOpen ? paneExplorer.getBoundingClientRect().width : 0;
        const maxW = Math.max(240, totalW - explorerW - 280);
        const onMove = (e) => {
            const next = Math.max(240, Math.min(maxW, startW + (e.clientX - startX)));
            paneCode.style.flex = `0 0 ${next}px`;
            applyCanvasSize();
        };
        const onUp = () => {
            splitCodeRender.classList.remove("is-dragging");
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
    });
    splitRenderCoach.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        splitRenderCoach.classList.add("is-dragging");
        const startX = ev.clientX;
        const startW = paneCoach.getBoundingClientRect().width;
        const onMove = (e) => {
            const next = Math.max(260, Math.min(560, startW - (e.clientX - startX)));
            paneCoach.style.flex = `0 0 ${next}px`;
            applyCanvasSize();
        };
        const onUp = () => {
            splitRenderCoach.classList.remove("is-dragging");
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
    });
    splitOutput.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        splitOutput.classList.add("is-dragging");
        const startY = ev.clientY;
        const startH = paneOutput.getBoundingClientRect().height;
        const maxH = Math.max(120, window.innerHeight * 0.65);
        const onMove = (e) => {
            const next = Math.max(76, Math.min(maxH, startH - (e.clientY - startY)));
            paneOutput.style.flexBasis = `${next}px`;
            applyCanvasSize();
            updateCodeView();
        };
        const onUp = () => {
            splitOutput.classList.remove("is-dragging");
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
    });
}
async function togglePlayAction() {
    if (!runner) {
        if (pendingSharedRun) {
            runSharedSketch();
        }
        return;
    }
    if (!playing && (runtimeError !== null || runner.shouldExit)) {
        await restartSketchAction();
        if (runtimeError === null && runner && (!runner.shouldExit || loopPlayback)) {
            playing = true;
            startLoop();
        }
    }
    else {
        playing = !playing;
        if (!playing) {
            coachPausedSketch = false;
            stopLoop();
            frameTimestamps = [];
        }
        else if (!coachPausedSketch) {
            startLoop();
        }
    }
    updatePlaybackHud();
}
async function restartSketchAction() {
    const active = runner;
    if (!active)
        return;
    stopLoop();
    runtimeError = null;
    sketchLogs = [];
    frameTimestamps = [];
    canvasMouse.applyTo(active, pointerDown);
    await active.restart();
    if (runner !== active)
        return;
    canvasMouse.applyTo(active, pointerDown);
    await stepOnce();
    if (runner && (!runner.shouldExit || loopPlayback)) {
        playing = true;
        startLoop();
    }
    renderOutputPane();
    updatePlaybackHud();
}
async function stepFrameAction() {
    if (!runner || playing)
        return;
    stopLoop();
    await stepOnce();
    updatePlaybackHud();
}
function toggleLoopAction() {
    loopPlayback = !loopPlayback;
    if (loopPlayback && runner && !playing && runner.shouldExit) {
        playing = true;
        startLoop();
    }
    updatePlaybackHud();
}
function applyTextareaEdit(el, edit) {
    el.focus();
    el.setSelectionRange(edit.replaceStart, edit.replaceEnd);
    const usedExecCommand = typeof document.execCommand === "function" &&
        document.execCommand("insertText", false, edit.insertText);
    if (!usedExecCommand) {
        el.setRangeText(edit.insertText, edit.replaceStart, edit.replaceEnd, "end");
        el.dispatchEvent(new Event("input", { bubbles: true }));
    }
    el.setSelectionRange(edit.cursor, edit.cursor);
    syncCodeScroll();
    updateStatusBar();
}
function bindEvents() {
    bindSplitters();
    paneExplorer.addEventListener("pointerdown", () => setFocusedPane("explorer"));
    paneCode.addEventListener("pointerdown", () => setFocusedPane("code"));
    paneRender.addEventListener("pointerdown", () => setFocusedPane("render"));
    paneOutput.addEventListener("pointerdown", () => setFocusedPane("output"));
    outputToolbar.addEventListener("click", () => setFocusedPane("output"));
    codeEl.addEventListener("focus", () => setFocusedPane("code"));
    codeEl.addEventListener("input", () => {
        persistCurrentCode();
        jumpHighlightLine = null;
        updateCodeView();
        if (hasMissingMainError(currentDiagnostics)) {
            renderDiagnosticsList();
        }
        updateTopBarButtons();
        updateStatusBar();
        updateCompletions(false);
        scheduleWgslValidation();
        scheduleAutoCompile();
    });
    codeEl.addEventListener("scroll", syncCodeScroll);
    codeEl.addEventListener("blur", () => {
        closeCompletionPopup();
        closeDocPopup();
    });
    codeEl.addEventListener("keyup", (ev) => {
        updateStatusBar();
        if (ev.key === "ArrowLeft" ||
            ev.key === "ArrowRight" ||
            ev.key === "Home" ||
            ev.key === "End" ||
            ev.key === "PageUp" ||
            ev.key === "PageDown") {
            closeCompletionPopup();
            if (docPopupPinned)
                closeDocPopup();
        }
    });
    codeEl.addEventListener("click", () => {
        updateStatusBar();
        closeCompletionPopup();
        closeDocPopup();
    });
    // Mouse hover doc lookup over code symbols
    codeEl.addEventListener("mousemove", (ev) => {
        if (completionOpen || docPopupPinned)
            return;
        if (hoverDocTimer !== null) {
            window.clearTimeout(hoverDocTimer);
            hoverDocTimer = null;
        }
        const clientX = ev.clientX;
        const clientY = ev.clientY;
        hoverDocTimer = window.setTimeout(() => {
            hoverDocTimer = null;
            if (completionOpen || docPopupPinned)
                return;
            const offset = offsetFromClientPoint(clientX, clientY);
            if (offset === null) {
                closeDocPopup();
                return;
            }
            const item = lookupDocAtCursor(codeEl.value, offset);
            if (!item) {
                closeDocPopup();
                return;
            }
            showDocPopupForItem(item, clientX, clientY - 4, clientY + 14, false);
        }, HOVER_DOC_DELAY_MS);
    });
    codeEl.addEventListener("mouseleave", () => {
        if (!docPopupPinned)
            closeDocPopup();
    });
    codeEl.addEventListener("keydown", (ev) => {
        const noMods = !ev.ctrlKey && !ev.metaKey && !ev.altKey;
        // Ctrl+Space triggers manual autocomplete (avoid Cmd+Space Spotlight on macOS)
        if (ev.ctrlKey && !ev.metaKey && !ev.altKey && (ev.code === "Space" || ev.key === " ")) {
            ev.preventDefault();
            ev.stopPropagation();
            updateCompletions(true);
            return;
        }
        // F2 toggles documentation lookup for symbol at cursor
        if (noMods && ev.key === "F2") {
            ev.preventDefault();
            ev.stopPropagation();
            toggleDocPopupAtCaret();
            return;
        }
        // Intercept navigation/accept/close ONLY while the completion popup is open
        if (completionOpen) {
            if (noMods && ev.key === "ArrowDown") {
                ev.preventDefault();
                ev.stopPropagation();
                completionSelected = (completionSelected + 1) % completionItems.length;
                renderCompletionPopup();
                return;
            }
            if (noMods && ev.key === "ArrowUp") {
                ev.preventDefault();
                ev.stopPropagation();
                completionSelected =
                    (completionSelected + completionItems.length - 1) % completionItems.length;
                renderCompletionPopup();
                return;
            }
            if (noMods && (ev.key === "Tab" || ev.key === "Enter")) {
                ev.preventDefault();
                ev.stopPropagation();
                acceptCompletion();
                return;
            }
            if (ev.key === "Escape") {
                ev.preventDefault();
                ev.stopPropagation();
                closeCompletionPopup();
                return;
            }
        }
        else if (docPopupOpen && ev.key === "Escape") {
            ev.preventDefault();
            ev.stopPropagation();
            closeDocPopup();
            return;
        }
        // Closed popup: auto-indent on Enter, dedent closing delimiters, Tab retains 4-space indentation
        if (!ev.isComposing && !codeEl.readOnly && !codeEl.disabled) {
            if (noMods && ev.key === "Enter") {
                const edit = computeEnterIndent(codeEl.value, codeEl.selectionStart, codeEl.selectionEnd);
                ev.preventDefault();
                applyTextareaEdit(codeEl, edit);
                return;
            }
            if (!ev.ctrlKey &&
                !ev.metaKey &&
                (ev.key === "}" || ev.key === ")" || ev.key === "]")) {
                const edit = computeClosingCharDedent(codeEl.value, codeEl.selectionStart, codeEl.selectionEnd, ev.key);
                if (edit) {
                    ev.preventDefault();
                    applyTextareaEdit(codeEl, edit);
                    return;
                }
            }
        }
        if (ev.key === "Tab" && noMods) {
            ev.preventDefault();
            const start = codeEl.selectionStart;
            const end = codeEl.selectionEnd;
            codeEl.value = `${codeEl.value.slice(0, start)}    ${codeEl.value.slice(end)}`;
            codeEl.setSelectionRange(start + 4, start + 4);
            codeEl.dispatchEvent(new Event("input"));
        }
    });
    // Explorer filter & header actions
    btnExplorerNew.addEventListener("click", createNewSketch);
    btnExplorerOpen.addEventListener("click", openLocalFileDialog);
    explorerFilterInput.addEventListener("focus", () => setFocusedPane("explorer"));
    explorerFilterInput.addEventListener("input", () => {
        explorerCursor = 0;
        renderExplorerTree();
    });
    explorerFilterInput.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape") {
            ev.preventDefault();
            ev.stopPropagation();
            explorerFilterInput.value = "";
            explorerFilterInput.blur();
            paneExplorer.focus();
            renderExplorerTree();
        }
    });
    // Global keyboard shortcuts
    window.addEventListener("keydown", (ev) => {
        const mod = ev.metaKey || ev.ctrlKey;
        const alt = ev.altKey && !mod;
        const noMods = !mod && !ev.altKey;
        const key = ev.key.toLowerCase();
        // 1. Escape closes active overlay first
        if (ev.key === "Escape") {
            if (coachOptInOpen) {
                ev.preventDefault();
                setCoachOptInOpen(false);
                return;
            }
            if (helpOpen) {
                ev.preventDefault();
                setHelpOpen(false);
                return;
            }
            if (gifPreviewOpen) {
                ev.preventDefault();
                setGifPreviewOpen(false);
                return;
            }
        }
        // 2. Help overlay: F1 or Ctrl/Cmd+/
        if (ev.key === "F1" || (mod && (ev.key === "/" || ev.code === "Slash"))) {
            ev.preventDefault();
            setHelpOpen(!helpOpen);
            return;
        }
        // 3. Syntax color/greyscale switch: Ctrl/Cmd+Shift+H (desktop PR #7)
        if (mod && ev.shiftKey && key === "h") {
            ev.preventDefault();
            toggleSyntaxMode();
            return;
        }
        // 4. Save / compile: Ctrl/Cmd+S, Ctrl/Cmd+Shift+S, Ctrl/Cmd+Enter
        if (mod && ev.shiftKey && key === "s") {
            ev.preventDefault();
            saveAndDownloadCurrentFile();
            return;
        }
        if (mod && (key === "s" || ev.key === "Enter")) {
            ev.preventDefault();
            persistCurrentCode();
            requestCompile();
            return;
        }
        // 5. Open / New (browser-safe Alt+O / Alt+N, plus Ctrl/Cmd+O where allowed)
        if ((mod && !ev.shiftKey && key === "o") || (alt && key === "o")) {
            ev.preventDefault();
            openLocalFileDialog();
            return;
        }
        if (alt && key === "n") {
            ev.preventDefault();
            createNewSketch();
            return;
        }
        // 6. Pane toggles: Ctrl/Cmd+B (Explorer), Ctrl/Cmd+J (Output)
        if (mod && !ev.shiftKey && key === "b") {
            ev.preventDefault();
            setExplorerOpen(!explorerOpen);
            return;
        }
        if (mod && !ev.shiftKey && key === "j") {
            ev.preventDefault();
            setOutputOpen(!outputOpen);
            return;
        }
        if (mod && !ev.shiftKey && key === "k" && isCoachAvailable()) {
            ev.preventDefault();
            toggleCoachButton();
            return;
        }
        // 7. GIF Export: Ctrl/Cmd+E or Alt+E
        if ((mod && !ev.shiftKey && key === "e") || (alt && key === "e")) {
            ev.preventDefault();
            void exportCurrentGif(false);
            return;
        }
        // 8. Playback: Ctrl/Cmd+P or Alt+P (Play/Pause), Alt+R (Restart), F6 (Step), Ctrl/Cmd+L or Alt+L (Loop)
        if ((mod && !ev.shiftKey && key === "p") || (alt && key === "p")) {
            ev.preventDefault();
            void togglePlayAction();
            return;
        }
        if (alt && key === "r") {
            ev.preventDefault();
            void restartSketchAction();
            return;
        }
        if (noMods && ev.key === "F6") {
            ev.preventDefault();
            void stepFrameAction();
            return;
        }
        if ((mod && !ev.shiftKey && key === "l") || (alt && key === "l")) {
            ev.preventDefault();
            toggleLoopAction();
            return;
        }
        // 9. Duplicate example: Ctrl/Cmd+D or Alt+D
        if (((mod && !ev.shiftKey && key === "d") || (alt && key === "d")) && activeDoc?.kind === "example") {
            ev.preventDefault();
            duplicateExample(activeDoc.example);
            return;
        }
        // 10. Invert theme: Ctrl/Cmd+I
        if (mod && !ev.shiftKey && key === "i") {
            ev.preventDefault();
            toggleTheme();
            return;
        }
        // 11. Next/Prev diagnostic: F8 / Shift+F8
        if (!mod && !ev.altKey && ev.key === "F8") {
            ev.preventDefault();
            jumpDiagnostic(!ev.shiftKey);
            return;
        }
        // 12. Focus panes (Alt+1..4 since browsers reserve Cmd/Ctrl+1..4 for tab switching)
        if (alt && ev.key === "1") {
            ev.preventDefault();
            setExplorerOpen(true);
            setFocusedPane("explorer");
            paneExplorer.focus();
            return;
        }
        if (alt && ev.key === "2") {
            ev.preventDefault();
            setFocusedPane("code");
            codeEl.focus();
            return;
        }
        if (alt && ev.key === "3") {
            ev.preventDefault();
            setFocusedPane("render");
            paneRender.focus();
            return;
        }
        if (alt && ev.key === "4") {
            ev.preventDefault();
            setOutputOpen(true);
            setFocusedPane("output");
            paneOutput.focus();
            return;
        }
        // 13. Pane-local navigation (Explorer / Output) when not typing in an input/textarea
        const activeTag = document.activeElement?.tagName;
        if (activeTag === "TEXTAREA" || activeTag === "INPUT" || activeTag === "SELECT") {
            return;
        }
        if (noMods && focusedPane === "output" && outputOpen) {
            if (ev.key === "Tab") {
                ev.preventDefault();
                setOutputTab(outputTab === "problems" ? "raw" : "problems");
                return;
            }
            if (outputTab === "problems" && currentDiagnostics.length > 0) {
                if (key === "j" || ev.key === "ArrowDown") {
                    ev.preventDefault();
                    selectedDiagIdx = Math.min(currentDiagnostics.length - 1, selectedDiagIdx + 1);
                    renderDiagnosticsList();
                    return;
                }
                if (key === "k" || ev.key === "ArrowUp") {
                    ev.preventDefault();
                    selectedDiagIdx = Math.max(0, selectedDiagIdx - 1);
                    renderDiagnosticsList();
                    return;
                }
                if (ev.key === "Enter") {
                    ev.preventDefault();
                    const d = currentDiagnostics[selectedDiagIdx];
                    if (d)
                        jumpToLineCol(d.line, d.col);
                    return;
                }
            }
        }
        if (noMods && focusedPane === "explorer" && explorerOpen) {
            const rows = buildExplorerRows();
            if (rows.length === 0)
                return;
            if (key === "j" || ev.key === "ArrowDown") {
                ev.preventDefault();
                explorerCursor = Math.min(rows.length - 1, explorerCursor + 1);
                renderExplorerTree();
                return;
            }
            if (key === "k" || ev.key === "ArrowUp") {
                ev.preventDefault();
                explorerCursor = Math.max(0, explorerCursor - 1);
                renderExplorerTree();
                return;
            }
            if (ev.key === "Enter") {
                ev.preventDefault();
                const row = rows[explorerCursor];
                if (row)
                    activateExplorerRow(row);
                return;
            }
            if (key === "d") {
                const row = rows[explorerCursor];
                if (row?.kind === "example") {
                    ev.preventDefault();
                    duplicateExample(row.ex);
                }
                return;
            }
            if (ev.key === "/") {
                ev.preventDefault();
                explorerFilterInput.focus();
            }
        }
    });
    // Top bar button handlers
    btnOpen.addEventListener("click", openLocalFileDialog);
    btnNew.addEventListener("click", createNewSketch);
    btnSave.addEventListener("click", saveAndDownloadCurrentFile);
    btnShare.addEventListener("click", () => void shareCurrentSketch());
    btnReset.addEventListener("click", resetCurrentExample);
    btnExplorer.addEventListener("click", () => setExplorerOpen(!explorerOpen));
    btnAuto.addEventListener("click", () => {
        autoCompile = !autoCompile;
        storageSet("autoCompile", autoCompile ? "on" : "off");
        if (!autoCompile && debounceTimer !== null) {
            window.clearTimeout(debounceTimer);
            debounceTimer = null;
        }
        updateTopBarButtons();
    });
    btnAi.addEventListener("click", toggleCoachButton);
    btnOutput.addEventListener("click", () => setOutputOpen(!outputOpen));
    btnTheme.addEventListener("click", toggleTheme);
    btnHelp.addEventListener("click", () => setHelpOpen(!helpOpen));
    btnStatusHelp.addEventListener("click", () => setHelpOpen(!helpOpen));
    btnNoticeRun.addEventListener("click", runSharedSketch);
    btnNoticeDismiss.addEventListener("click", hideEditorNotice);
    btnNoticeOpen.addEventListener("click", () => {
        const id = editorNoticeSketchId;
        hideEditorNotice();
        if (id) {
            selectUserSketchById(id, true, true);
        }
    });
    fileOpenInput.addEventListener("change", async () => {
        const file = fileOpenInput.files?.[0];
        if (!file)
            return;
        try {
            const raw = await file.text();
            const normalized = raw.replace(/\r\n/g, "\n");
            createUserSketch(file.name, normalized, file.name);
        }
        catch (err) {
            runtimeError = `Could not open ${file.name}: ${String(err)}`;
            setOutputOpen(true);
            renderOutputPane();
        }
    });
    exampleSelect.addEventListener("change", () => {
        const val = exampleSelect.value;
        if (val.startsWith("user:")) {
            selectUserSketchById(val.slice(5), true);
        }
        else if (val.startsWith("example:")) {
            selectExampleById(val.slice(8), true);
        }
    });
    // Output pane tabs & clear
    tabProblems.addEventListener("click", () => {
        setFocusedPane("output");
        setOutputTab("problems");
    });
    tabRaw.addEventListener("click", () => {
        setFocusedPane("output");
        setOutputTab("raw");
    });
    btnClearOutput.addEventListener("click", () => {
        sketchLogs = [];
        lastRawCompilerOutput = "";
        renderOutputPane();
    });
    // Render toolbar controls
    btnPlay.addEventListener("click", () => void togglePlayAction());
    btnRestart.addEventListener("click", () => void restartSketchAction());
    btnStep.addEventListener("click", () => void stepFrameAction());
    btnLoop.addEventListener("click", toggleLoopAction);
    btnExportGif.addEventListener("click", () => void exportCurrentGif(false));
    btnGifPill.addEventListener("click", () => {
        if (gifPreview) {
            renderGifPreviewModal();
            setGifPreviewOpen(true);
        }
    });
    inputGifFps.addEventListener("change", () => {
        const v = Math.max(1, Math.min(60, Number.parseInt(inputGifFps.value, 10) || DEFAULT_EXPORT_FPS));
        exportFps = v;
        inputGifFps.value = String(v);
    });
    inputGifFrames.addEventListener("change", () => {
        const v = Math.max(1, Math.min(1000, Number.parseInt(inputGifFrames.value, 10) || DEFAULT_EXPORT_FRAMES));
        exportFrames = v;
        inputGifFrames.value = String(v);
    });
    selectZoom.addEventListener("change", () => {
        applyCanvasSize();
        updateStatusBar();
    });
    selectBackend.addEventListener("change", () => {
        if (lastGoodWasmBytes) {
            void swapRunningSketch(lastGoodWasmBytes).catch((err) => {
                runtimeError = String(err);
                setOutputOpen(true);
                setOutputTab("raw");
                renderOutputPane();
            });
        }
    });
    // Canvas mouse interaction
    canvas.addEventListener("mousedown", (ev) => {
        setFocusedPane("render");
        pointerDown = true;
        updateMouseFromEvent(ev, true);
    });
    window.addEventListener("mouseup", (ev) => {
        if (pointerDown) {
            pointerDown = false;
            updateMouseFromEvent(ev, false);
        }
    });
    canvas.addEventListener("mousemove", (ev) => {
        updateMouseFromEvent(ev, pointerDown);
    });
    // Modals
    btnHelpClose.addEventListener("click", () => setHelpOpen(false));
    helpBackdrop.addEventListener("click", (ev) => {
        if (ev.target === helpBackdrop)
            setHelpOpen(false);
    });
    btnGifClose.addEventListener("click", () => setGifPreviewOpen(false));
    gifBackdrop.addEventListener("click", (ev) => {
        if (ev.target === gifBackdrop)
            setGifPreviewOpen(false);
    });
    btnGifDownload.addEventListener("click", () => {
        if (!gifPreview || gifPreview.reencoding)
            return;
        const blob = new Blob([new Uint8Array(gifPreview.bytes)], { type: "image/gif" });
        triggerBlobDownload(blob, gifPreview.filename);
    });
    btnGifTabPreview.addEventListener("click", () => {
        if (!gifPreview)
            return;
        gifPreview.activeTab = "preview";
        renderGifPreviewModal();
    });
    btnGifTabOptimize.addEventListener("click", () => {
        if (!gifPreview)
            return;
        gifPreview.activeTab = "optimize";
        renderGifPreviewModal();
    });
    gifOptimizePanel
        .querySelectorAll("[data-gif-speed]")
        .forEach((btn) => {
        btn.addEventListener("click", () => {
            if (!gifPreview)
                return;
            const mult = Number(btn.dataset.gifSpeed) || 1;
            gifPreview.options.delayCs = delayCsForSpeed(gifPreview.fps, mult, gifPreview.options.frameSkip);
            scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
        });
    });
    gifOptDelayInput.addEventListener("input", () => {
        syncRangeTrackFill(gifOptDelayInput);
        if (!gifPreview)
            return;
        const ms = Number.parseInt(gifOptDelayInput.value, 10) || 10;
        gifPreview.options.delayCs = Math.max(1, Math.min(100, Math.round(ms / 10)));
        scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
    });
    gifOptimizePanel
        .querySelectorAll("[data-gif-skip]")
        .forEach((btn) => {
        btn.addEventListener("click", () => {
            if (!gifPreview)
                return;
            const nextSkip = Math.max(1, Math.min(4, Number(btn.dataset.gifSkip) || 1));
            if (gifPreview.options.frameSkip === nextSkip)
                return;
            const oldSkip = gifPreview.options.frameSkip;
            gifPreview.options.frameSkip = nextSkip;
            gifPreview.options.delayCs = scaleDelayCsForFrameSkip(gifPreview.options.delayCs, oldSkip, nextSkip);
            scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
        });
    });
    gifOptColorsInput.addEventListener("input", () => {
        syncRangeTrackFill(gifOptColorsInput);
        if (!gifPreview)
            return;
        const colors = Math.max(2, Math.min(128, Number.parseInt(gifOptColorsInput.value, 10) || 128));
        gifPreview.options.colors = colors;
        scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
    });
    gifOptimizePanel
        .querySelectorAll("[data-gif-dither]")
        .forEach((btn) => {
        btn.addEventListener("click", () => {
            if (!gifPreview)
                return;
            const dither = (Number(btn.dataset.gifDither) || 0);
            if (gifPreview.options.dither === dither)
                return;
            gifPreview.options.dither = dither;
            scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
        });
    });
    gifOptimizePanel
        .querySelectorAll("[data-gif-scale]")
        .forEach((btn) => {
        btn.addEventListener("click", () => {
            if (!gifPreview)
                return;
            const scale = Math.max(1, Math.min(4, Number(btn.dataset.gifScale) || 1));
            if (gifPreview.options.scale === scale)
                return;
            gifPreview.options.scale = scale;
            scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
        });
    });
    gifOptLossyInput.addEventListener("input", () => {
        syncRangeTrackFill(gifOptLossyInput);
        if (!gifPreview)
            return;
        gifPreview.options.lossy = Math.max(0, Math.min(200, Number.parseInt(gifOptLossyInput.value, 10) || 0));
        scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
    });
    btnGifOptDiff.addEventListener("click", () => {
        if (!gifPreview)
            return;
        gifPreview.options.frameDiff = !gifPreview.options.frameDiff;
        scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
    });
    btnGifOptLoopForever.addEventListener("click", () => {
        if (!gifPreview || gifPreview.options.loopCount === 0)
            return;
        gifPreview.options.loopCount = 0;
        scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
    });
    btnGifOptLoopTimes.addEventListener("click", () => {
        if (!gifPreview || gifPreview.options.loopCount > 0)
            return;
        gifPreview.options.loopCount = Math.max(1, gifPreview.loopTimesValue);
        scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
    });
    gifOptLoopNInput.addEventListener("input", () => {
        if (!gifPreview)
            return;
        const n = Math.max(1, Math.min(999, Number.parseInt(gifOptLoopNInput.value, 10) || 1));
        gifPreview.loopTimesValue = n;
        if (gifPreview.options.loopCount > 0) {
            gifPreview.options.loopCount = n;
            scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
        }
    });
    const triggerTargetSizeFit = () => {
        if (!gifPreview || gifPreview.reencoding)
            return;
        const targetBytes = parseTargetSizeKb(gifOptTargetKbInput.value);
        if (targetBytes === null)
            return;
        scheduleGifOptimizeJob({
            kind: "fit",
            options: gifPreview.options,
            targetBytes,
        });
    };
    gifOptTargetKbInput.addEventListener("input", () => {
        if (!gifPreview)
            return;
        gifPreview.targetStatus = null;
        renderGifPreviewModal();
    });
    gifOptTargetKbInput.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
            ev.preventDefault();
            triggerTargetSizeFit();
        }
    });
    btnGifOptFit.addEventListener("click", triggerTargetSizeFit);
    btnGifOptReset.addEventListener("click", () => {
        if (!gifPreview)
            return;
        gifPreview.options = defaultGifOptimizeOptions(gifPreview.fps);
        gifPreview.targetStatus = null;
        scheduleGifOptimizeJob({ kind: "encode", options: gifPreview.options });
    });
    // Coach panel & opt-in modal controls
    const currentCoachDiag = () => currentDiagnostics[selectedDiagIdx] ??
        currentDiagnostics.find((d) => d.severity === "error") ??
        currentDiagnostics[0] ??
        null;
    coachModeHintBtn.addEventListener("click", () => {
        coachMode = "hint";
        renderCoachPane();
    });
    coachModeExplainBtn.addEventListener("click", () => {
        coachMode = "explain";
        renderCoachPane();
    });
    coachModeCodeBtn.addEventListener("click", () => {
        coachMode = "code";
        renderCoachPane();
    });
    btnCoachModel.addEventListener("click", () => setCoachOptInOpen(true));
    btnCoachClose.addEventListener("click", () => setCoachOpen(false));
    btnCoachRefresh.addEventListener("click", () => void refreshRemoteCoachModels());
    btnCoachClear.addEventListener("click", () => clearCurrentCoachHistory());
    btnCoachRemove.addEventListener("click", () => void removeCoachModel());
    coachRemoteModelBarSelect.addEventListener("change", () => {
        coachRemoteModel = coachRemoteModelBarSelect.value;
        storageSet("coachRemoteModel", coachRemoteModel);
        renderCoachPane();
    });
    btnCoachBannerConfirm.addEventListener("click", () => {
        if (!coachPendingBannerConfirm)
            return;
        trustRemoteHost(coachPendingBannerConfirm.hostKey);
        coachPendingBannerConfirm = null;
        void refreshRemoteCoachModels();
    });
    btnCoachBannerCancel.addEventListener("click", () => {
        coachPendingBannerConfirm = null;
        setCoachOpen(false);
    });
    btnCoachStop.addEventListener("click", () => {
        cancelActiveCoachRequest();
        renderCoachPane();
    });
    coachBodyEl.addEventListener("scroll", () => {
        const dist = coachBodyEl.scrollHeight - coachBodyEl.scrollTop - coachBodyEl.clientHeight;
        coachAutoScroll = dist <= 24;
    });
    coachForm.addEventListener("submit", (ev) => {
        ev.preventDefault();
        const q = coachInputEl.value;
        coachInputEl.value = "";
        if (q.trim().length > 0) {
            void runCoachRequest("ask", q, null);
        }
        else {
            void runCoachRequest(coachMode, "", currentCoachDiag());
        }
    });
    btnCoachEngineWebLlm.addEventListener("click", () => {
        coachDraftEngine = "webllm";
        coachPendingModalConfirm = null;
        coachModalRemoteError = null;
        renderCoachOptInDialog();
        void updateCoachStorageEstimate();
    });
    btnCoachEngineRemote.addEventListener("click", () => {
        coachDraftEngine = "remote";
        coachPendingModalConfirm = null;
        coachModalRemoteError = null;
        renderCoachOptInDialog();
    });
    coachRemoteUrlInput.addEventListener("input", () => {
        coachPendingModalConfirm = null;
        coachModalRemoteError = null;
        renderCoachOptInDialog();
    });
    coachRemoteModelSelect.addEventListener("change", () => {
        coachRemoteModelInput.value = coachRemoteModelSelect.value;
    });
    btnCoachRemoteLoadModels.addEventListener("click", () => void loadModalRemoteModels());
    btnCoachOptInClose.addEventListener("click", () => setCoachOptInOpen(false));
    btnCoachOptInCancel.addEventListener("click", () => setCoachOptInOpen(false));
    coachOptInBackdrop.addEventListener("click", (ev) => {
        if (ev.target === coachOptInBackdrop)
            setCoachOptInOpen(false);
    });
    btnCoachOptInEnable.addEventListener("click", () => void confirmCoachOptIn());
    btnCoachOptInRemove.addEventListener("click", () => void removeCoachModel());
    // Permacomputing: zero render loop work when tab is backgrounded
    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            stopLoop();
            frameTimestamps = [];
        }
        else if (playing && runner) {
            startLoop();
        }
        updateStatusBar();
    });
    window.addEventListener("resize", () => {
        updateCodeView();
        applyCanvasSize();
    });
    window.addEventListener("hashchange", () => {
        void handleHashChange();
    });
    if (typeof ResizeObserver !== "undefined") {
        const ro = new ResizeObserver(() => applyCanvasSize());
        ro.observe(renderBody);
    }
}
async function preloadDefaultImages() {
    try {
        const resp = await fetch("./examples/img/hipparchia.png");
        if (resp.ok) {
            const bytes = new Uint8Array(await resp.arrayBuffer());
            // Register under both repo path and photo.png so the Image boilerplate works immediately.
            preloadedImages = [
                { path: "examples/img/hipparchia.png", bytes },
                { path: "photo.png", bytes },
            ];
        }
    }
    catch {
        // Optional image asset; ignore if unavailable.
    }
}
async function decodeCurrentHashSafe() {
    try {
        return await decodeSharedSketchFromHash(window.location.hash);
    }
    catch {
        return {
            kind: "error",
            message: "Shared link could not be opened: malformed payload.",
        };
    }
}
function applyInitialDocumentResolution(resolution) {
    // Save preserved edits into MY SKETCHES before clearing any example overrides.
    const newlySavedByFilename = new Map();
    if (resolution.sketchesToSave.length > 0) {
        for (const item of resolution.sketchesToSave) {
            const entry = insertPreservedUserSketch(item.filename, item.source);
            newlySavedByFilename.set(entry.filename, entry);
        }
        saveUserSketches();
    }
    for (const id of resolution.clearExampleCodeIds) {
        storageRemove(`code.${id}`);
    }
    rebuildQuickSelect();
    const awaitingManualRun = !resolution.autoRun;
    if (awaitingManualRun) {
        stopRunningSketchForReview();
    }
    if (resolution.target) {
        const target = resolution.target;
        if (target.kind === "user") {
            const sk = userSketches.find((s) => s.id === target.sketchId);
            if (sk) {
                loadDocumentIntoEditor({ kind: "user", sketch: sk }, target.source, false, false, awaitingManualRun);
            }
        }
        else if (target.kind === "example") {
            const ex = examples.find((e) => e.id === target.exampleId);
            if (ex) {
                loadDocumentIntoEditor({ kind: "example", example: ex }, target.source, false, false, awaitingManualRun);
            }
        }
        else {
            loadDocumentIntoEditor({ kind: "shared", filename: target.filename, source: target.source }, target.source, false, false, awaitingManualRun);
        }
    }
    if (resolution.urlExampleId !== undefined) {
        syncBrowserUrl(resolution.urlExampleId);
    }
    if (resolution.notice) {
        let openSketch = null;
        if (resolution.recoverableSketch) {
            const sketchId = resolution.recoverableSketch.existingUserSketchId ??
                newlySavedByFilename.get(resolution.recoverableSketch.filename)?.id ??
                null;
            if (sketchId) {
                openSketch = { id: sketchId, filename: resolution.recoverableSketch.filename };
            }
        }
        showEditorNotice(resolution.notice, {
            openSketch,
            showRunButton: awaitingManualRun,
        });
    }
    if (awaitingManualRun && toolchainReady) {
        lastCompileStatusText = "SHARED (NOT RUN)";
        buildStatusDetail = "Shared sketch loaded. Review the code, then press Run (or Ctrl/Cmd+S).";
        renderOverlay.hidden = false;
        renderOverlay.textContent = "SHARED SKETCH\nREVIEW CODE, THEN PRESS RUN";
        updateStatusBar();
        updateTopBarButtons();
        updatePlaybackHud();
        renderOutputPane();
    }
}
async function handleHashChange() {
    if (parseSketchFragment(window.location.hash) === null)
        return;
    persistCurrentCode();
    const sharedLink = await decodeCurrentHashSafe();
    if (!sharedLink)
        return;
    if (sharedLink.kind === "error") {
        showEditorNotice(sharedLink.message);
        return;
    }
    const resolution = resolveInitialDocument({
        search: window.location.search,
        isReload: false,
        examples,
        userSketches,
        savedActiveDoc: storageGet("activeDoc"),
        savedActiveExample: storageGet("activeExample"),
        getSavedExampleCode: (id) => storageGet(`code.${id}`),
        allocateFilename: nextAvailableFilenameFromSet,
        sharedLink,
    });
    applyInitialDocumentResolution(resolution);
}
async function loadExamples() {
    const resp = await fetch("./rustc/dist/examples.json");
    if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} loading examples.json`);
    }
    examples = (await resp.json());
    const sharedLink = await decodeCurrentHashSafe();
    const resolution = resolveInitialDocument({
        search: window.location.search,
        isReload: isPageReload(),
        examples,
        userSketches,
        savedActiveDoc: storageGet("activeDoc"),
        savedActiveExample: storageGet("activeExample"),
        getSavedExampleCode: (id) => storageGet(`code.${id}`),
        allocateFilename: nextAvailableFilenameFromSet,
        sharedLink,
    });
    applyInitialDocumentResolution(resolution);
}
function waitForIdleCompile() {
    if (!compiling && !pendingCompile) {
        return Promise.resolve();
    }
    return new Promise((resolve) => {
        compileWaiters.push(resolve);
    });
}
function hashRgba(rgba) {
    let h = 0x811c9dc5;
    for (let i = 0; i < rgba.length; i++) {
        h ^= rgba[i];
        h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h.toString(16).padStart(8, "0");
}
window.__hipparchiaEditor = {
    getState: () => {
        let nonBlackPixels = 0;
        if (lastFrame) {
            const d = lastFrame.rgba;
            for (let i = 0; i < d.length; i += 4) {
                if (d[i] > 20 || d[i + 1] > 20 || d[i + 2] > 20) {
                    nonBlackPixels += 1;
                }
            }
        }
        return {
            toolchainReady,
            compiling,
            lastCompileOk,
            lastGoodCompileMs,
            activeExampleId: activeDoc?.kind === "example" ? activeDoc.example.id : null,
            filename: currentFilename(),
            theme: currentTheme(),
            syntaxMode,
            outputOpen,
            outputTab,
            explorerOpen,
            helpOpen,
            gifPreviewOpen,
            lastGifSize: gifPreview ? gifPreview.fileSize : null,
            backend: runner ? runner.backendName : null,
            width: runner ? runner.width : 0,
            height: runner ? runner.height : 0,
            frameCount: runner ? runner.frameCount : 0,
            playing,
            loopPlayback,
            diagnostics: currentDiagnostics,
            runtimeError,
            sketchLogs: [...sketchLogs],
            frameHash: lastFrame ? hashRgba(lastFrame.rgba) : null,
            nonBlackPixels,
            notice: editorNoticeText,
            pendingSharedRun,
            shareStatus: shareStatusText,
            userSketchFilenames: userSketches.map((s) => s.filename),
            autocompleteOpen: completionOpen,
            autocompleteItems: completionItems.map((i) => i.label),
            docPopupOpen,
            wgslWasmReady,
            aiPolicy,
            webGpuAvailable,
            coachAvailable: isCoachAvailable(),
            coachEngine,
            coachRemoteEndpoint,
            coachRemoteTrustedHosts: Array.from(coachTrustedHosts).sort(),
            coachOpen,
            coachOptInOpen,
            coachMode,
            coachModelId: activeCoachModelId(),
            coachWebLlmLoaded: isWebLlmRuntimeLoaded(),
            coachLoadingModel,
            coachPrefilling,
            coachPausedSketch,
            coachStreaming,
            coachVerifying,
            coachApplyVisible: getCoachTurns(coachActiveSketchKey).some((t) => Boolean(t.codeVerify?.ok)),
        };
    },
    selectExample: (id) => selectExampleById(id, true),
    setCode: (src) => {
        codeEl.value = src;
        codeEl.dispatchEvent(new Event("input"));
    },
    compileNow: async () => {
        requestCompile();
        await waitForIdleCompile();
    },
    waitForIdle: waitForIdleCompile,
    exportGif: async (download = false) => {
        const res = await exportCurrentGif(download);
        if (!res)
            return null;
        return { fileSize: res.fileSize, frames: res.frames, fps: res.fps };
    },
    installFakeCoach: (responder) => {
        coachFakeBackend = new FakeCoachBackend((opts) => responder({
            mode: coachMode,
            prompt: opts.prompt.systemPrompt,
            userPrompt: opts.prompt.userPrompt,
        }));
        updateTopBarButtons();
        renderDiagnosticsList();
    },
};
async function boot() {
    const savedTheme = storageGet("theme");
    if (savedTheme === "light" || savedTheme === "dark") {
        applyTheme(savedTheme);
    }
    const savedSyntax = storageGet("syntaxMode");
    if (savedSyntax === "color" || savedSyntax === "mono") {
        applySyntaxMode(savedSyntax);
    }
    const savedAuto = storageGet("autoCompile");
    if (savedAuto === "off") {
        autoCompile = false;
    }
    aiPolicy = parseAiPolicy(window.location.search, storageGet("ai"));
    coachSelfHostedBaseUrl = resolveSelfHostedWebLlmBaseUrl({
        search: window.location.search,
        savedOverride: storageGet("coachModelsUrl"),
        hostname: window.location.hostname,
    });
    webLlmCoachBackend = new WebLlmCoachBackend({ selfHostedBaseUrl: coachSelfHostedBaseUrl });
    coachOptedIn = storageGet("coachOptedIn") === "true";
    const savedEngine = storageGet("coachEngine");
    if (savedEngine === "remote" || savedEngine === "webllm") {
        coachEngine = savedEngine;
        coachDraftEngine = savedEngine;
    }
    const savedCoachModel = storageGet("coachModel");
    coachSelectedModelId = resolveInitialCoachModel(savedCoachModel, coachOptedIn, coachSelfHostedBaseUrl).id;
    coachDraftModelId = coachSelectedModelId;
    coachRemoteEndpoint = storageGet("coachRemoteEndpoint") ?? "";
    coachRemoteModel = storageGet("coachRemoteModel") ?? "";
    coachTrustedHosts = parseTrustedRemoteHosts(storageGet("coachTrustedHosts"));
    coachCfAccessHost = storageGet("coachCfAccessHost") ?? "";
    coachCfAccessClientId = storageGet("coachCfAccessClientId") ?? "";
    coachCfAccessClientSecret = storageGet("coachCfAccessClientSecret") ?? "";
    syncRemoteBackendConfig();
    loadUserSketches();
    renderHelpOverlayContent();
    bindEvents();
    setOutputTab("problems");
    updateTopBarButtons();
    updatePlaybackHud();
    updateStatusBar();
    renderOutputPane();
    // Feature-detect WebGPU asynchronously without ever loading WebLLM until opt-in.
    if (aiPolicy !== "off") {
        void detectWebGpuSupport().then((supported) => {
            webGpuAvailable = supported;
            updateTopBarButtons();
            renderDiagnosticsList();
        });
    }
    if (document.fonts) {
        void document.fonts.ready.then(() => {
            cachedCharWidth = null;
            if (completionOpen)
                positionCompletionPopup();
        });
    }
    await Promise.all([
        ensureServiceWorkerReady(),
        initHipparchia()
            .then(() => {
            wgslWasmReady = true;
            runWgslValidationNow();
        })
            .catch(() => {
            // Live WGSL checking degrades cleanly if wasm init fails.
        }),
        preloadDefaultImages(),
        loadExamples().catch((err) => {
            buildStatusDetail = "Failed to load examples.";
            lastRawCompilerOutput = String(err);
            renderOutputPane();
        }),
    ]);
    runWgslValidationNow();
    worker = new Worker("./rustc/worker.js", { type: "module" });
    worker.onmessage = onWorkerMessage;
    worker.onerror = (ev) => {
        lastCompileStatusText = "WORKER FAILED";
        buildStatusDetail = "Compiler worker failed.";
        lastRawCompilerOutput = ev.message || String(ev);
        setOutputOpen(true);
        setOutputTab("raw");
        renderOutputPane();
        updateStatusBar();
    };
    worker.postMessage({ type: "init" });
}
void boot();
