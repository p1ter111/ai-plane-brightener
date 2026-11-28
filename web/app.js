"use strict";

const AIRPLANE_CLASS_ID = 4;
const DEFAULT_MODEL_SIZE = 1024;
const IOU_THRESHOLD = 0.45;
const MIN_MASK_DETECTION_AREA_RATIO = 0.0005;
const LOCAL_PROCESS_MAX_SIDE = 1600;
const AI_IMAGE_MAX_SIDE = 900;
const AI_REQUEST_TIMEOUT_MS = 45000;
const BUILTIN_SEG_MODELS = [
  { url: "yolov8s-seg.onnx", name: "yolov8s-seg.onnx" },
  { url: "yolov8n-seg.onnx", name: "yolov8n-seg.onnx" },
];
const BUILTIN_SEG_MODEL_URL = BUILTIN_SEG_MODELS[0].url;
const BUILTIN_SEG_MODEL_NAME = BUILTIN_SEG_MODELS[0].name;

const state = {
  session: null,
  modelSize: DEFAULT_MODEL_SIZE,
  images: [],
  currentIndex: -1,
  busy: false,
  aiBusy: false,
  aiRawResponse: null,
  aiTrace: [],
  aiProcess: { mode: "idle", stage: "idle", errorStage: "", message: "" },
};

const AI_PROCESS_STEPS = [
  {
    id: "prepare",
    title: "准备图像",
    detail: "生成轻量原图和当前蒙版。",
  },
  {
    id: "request",
    title: "提交请求",
    detail: "把图片和提示词发给本地代理，再转给视觉 AI。",
  },
  {
    id: "response",
    title: "读取响应",
    detail: "接收 AI 文本或 JSON 原始响应。",
  },
  {
    id: "parse",
    title: "解析轮廓",
    detail: "提取 PLANE_MASK_JSON、outline、segmentation 或 mask。",
  },
  {
    id: "quality",
    title: "严格检查",
    detail: "拒绝残缺、过大或偏离飞机主体的蒙版。",
  },
  {
    id: "apply",
    title: "应用增亮",
    detail: "只对飞机轮廓内部重新增亮。",
  },
];

const AI_PROCESS_FLOWS = {
  connection: ["request", "response"],
  analysis: ["prepare", "request", "response", "parse"],
  paste: ["parse", "quality", "apply"],
  apply: ["prepare", "request", "response", "parse", "quality", "apply"],
};

const els = {
  homeView: document.getElementById("homeView"),
  workbenchView: document.getElementById("workbenchView"),
  brandHome: document.getElementById("brandHome"),
  navDocs: document.getElementById("navDocs"),
  navApi: document.getElementById("navApi"),
  navSupport: document.getElementById("navSupport"),
  startUsing: document.getElementById("startUsing"),
  homeUpload: document.getElementById("homeUpload"),
  backHome: document.getElementById("backHome"),
  runtimeStatus: document.getElementById("runtimeStatus"),
  imageInput: document.getElementById("imageInput"),
  modelInput: document.getElementById("modelInput"),
  loadBuiltinModel: document.getElementById("loadBuiltinModel"),
  confidence: document.getElementById("confidence"),
  confidenceValue: document.getElementById("confidenceValue"),
  classMode: document.getElementById("classMode"),
  maskThreshold: document.getElementById("maskThreshold"),
  maskThresholdValue: document.getElementById("maskThresholdValue"),
  silhouetteGrow: document.getElementById("silhouetteGrow"),
  silhouetteGrowValue: document.getElementById("silhouetteGrowValue"),
  strength: document.getElementById("strength"),
  strengthValue: document.getElementById("strengthValue"),
  shadowLift: document.getElementById("shadowLift"),
  shadowLiftValue: document.getElementById("shadowLiftValue"),
  maxLuma: document.getElementById("maxLuma"),
  maxLumaValue: document.getElementById("maxLumaValue"),
  contrast: document.getElementById("contrast"),
  contrastValue: document.getElementById("contrastValue"),
  detailBoost: document.getElementById("detailBoost"),
  detailBoostValue: document.getElementById("detailBoostValue"),
  feather: document.getElementById("feather"),
  featherValue: document.getElementById("featherValue"),
  requireSeg: document.getElementById("requireSeg"),
  strictMaskQuality: document.getElementById("strictMaskQuality"),
  mainOnly: document.getElementById("mainOnly"),
  showMask: document.getElementById("showMask"),
  showOutline: document.getElementById("showOutline"),
  showBoxes: document.getElementById("showBoxes"),
  useSilhouetteGrow: document.getElementById("useSilhouetteGrow"),
  processCurrent: document.getElementById("processCurrent"),
  processAll: document.getElementById("processAll"),
  downloadCurrent: document.getElementById("downloadCurrent"),
  downloadMask: document.getElementById("downloadMask"),
  downloadProof: document.getElementById("downloadProof"),
  downloadQualityReport: document.getElementById("downloadQualityReport"),
  aiEndpoint: document.getElementById("aiEndpoint"),
  aiModel: document.getElementById("aiModel"),
  aiApiKey: document.getElementById("aiApiKey"),
  aiAuthMode: document.getElementById("aiAuthMode"),
  aiExtraHeaders: document.getElementById("aiExtraHeaders"),
  aiPrompt: document.getElementById("aiPrompt"),
  aiStructuredOutput: document.getElementById("aiStructuredOutput"),
  saveAiSettings: document.getElementById("saveAiSettings"),
  testAiConnection: document.getElementById("testAiConnection"),
  analyzeCurrent: document.getElementById("analyzeCurrent"),
  applyAiOutline: document.getElementById("applyAiOutline"),
  downloadAiReport: document.getElementById("downloadAiReport"),
  downloadAiRawResponse: document.getElementById("downloadAiRawResponse"),
  downloadAiTrace: document.getElementById("downloadAiTrace"),
  downloadAiRequest: document.getElementById("downloadAiRequest"),
  downloadAiProxyPayload: document.getElementById("downloadAiProxyPayload"),
  downloadAiResponseTemplate: document.getElementById("downloadAiResponseTemplate"),
  downloadAiResponseSchema: document.getElementById("downloadAiResponseSchema"),
  downloadAiIntegrationGuide: document.getElementById("downloadAiIntegrationGuide"),
  aiPasteResult: document.getElementById("aiPasteResult"),
  applyPastedAiResult: document.getElementById("applyPastedAiResult"),
  aiStatus: document.getElementById("aiStatus"),
  aiProcess: document.getElementById("aiProcess"),
  aiOutput: document.getElementById("aiOutput"),
  aiTrace: document.getElementById("aiTrace"),
  previewCanvas: document.getElementById("previewCanvas"),
  emptyState: document.getElementById("emptyState"),
  thumbStrip: document.getElementById("thumbStrip"),
  queueTitle: document.getElementById("queueTitle"),
  processLog: document.getElementById("processLog"),
  qualityModelSize: document.getElementById("qualityModelSize"),
  qualityCoverage: document.getElementById("qualityCoverage"),
  qualityImageCoverage: document.getElementById("qualityImageCoverage"),
  qualityBoxImageCoverage: document.getElementById("qualityBoxImageCoverage"),
  qualityImageBoxRatio: document.getElementById("qualityImageBoxRatio"),
  qualityTarget: document.getElementById("qualityTarget"),
  qualitySpan: document.getElementById("qualitySpan"),
  qualityTips: document.getElementById("qualityTips"),
  qualitySlices: document.getElementById("qualitySlices"),
  qualityConnected: document.getElementById("qualityConnected"),
};

const previewCtx = els.previewCanvas.getContext("2d", { willReadFrequently: true });

window.addEventListener("DOMContentLoaded", () => {
  assertRequiredElements();
  if (window.lucide) {
    window.lucide.createIcons();
  }

  bindRange(els.confidence, els.confidenceValue, 2);
  bindRange(els.maskThreshold, els.maskThresholdValue, 2);
  bindRange(els.silhouetteGrow, els.silhouetteGrowValue, 2);
  bindRange(els.strength, els.strengthValue, 2);
  bindRange(els.shadowLift, els.shadowLiftValue, 2);
  bindRange(els.maxLuma, els.maxLumaValue, 2);
  bindRange(els.contrast, els.contrastValue, 2);
  bindRange(els.detailBoost, els.detailBoostValue, 2);
  bindRange(els.feather, els.featherValue, 0);

  els.brandHome.addEventListener("click", (event) => {
    event.preventDefault();
    showHome();
  });
  els.startUsing.addEventListener("click", () => showWorkbench());
  els.homeUpload.addEventListener("click", () => {
    showWorkbench("upload");
    els.imageInput.click();
  });
  els.backHome.addEventListener("click", showHome);
  els.navDocs.addEventListener("click", () => showWorkbench("quality"));
  els.navApi.addEventListener("click", () => showWorkbench("api"));
  els.navSupport.addEventListener("click", () => showWorkbench("support"));
  document.querySelectorAll("[data-home-action]").forEach((button) => {
    button.addEventListener("click", () => handleHomeAction(button.dataset.homeAction));
  });
  els.imageInput.addEventListener("change", loadImages);
  els.modelInput.addEventListener("change", loadModel);
  els.aiEndpoint.addEventListener("input", updateAiProviderUi);
  els.aiModel.addEventListener("input", updateAiProviderUi);
  els.loadBuiltinModel.addEventListener("click", () => loadBuiltinModel());
  els.processCurrent.addEventListener("click", processCurrent);
  els.processAll.addEventListener("click", processAll);
  els.downloadCurrent.addEventListener("click", downloadCurrent);
  els.downloadMask.addEventListener("click", downloadMask);
  els.downloadProof.addEventListener("click", downloadProof);
  els.downloadQualityReport.addEventListener("click", downloadQualityReport);
  els.saveAiSettings.addEventListener("click", saveAiSettings);
  els.testAiConnection.addEventListener("click", testAiConnection);
  els.analyzeCurrent.addEventListener("click", analyzeCurrentWithAi);
  els.applyAiOutline.addEventListener("click", applyCurrentOutlineWithAi);
  els.downloadAiReport.addEventListener("click", downloadAiReport);
  els.downloadAiRawResponse.addEventListener("click", downloadAiRawResponse);
  els.downloadAiTrace.addEventListener("click", downloadAiTrace);
  els.downloadAiRequest.addEventListener("click", downloadAiRequest);
  els.downloadAiProxyPayload.addEventListener("click", downloadAiProxyPayload);
  els.downloadAiResponseTemplate.addEventListener("click", downloadAiResponseTemplate);
  els.downloadAiResponseSchema.addEventListener("click", downloadAiResponseSchema);
  els.downloadAiIntegrationGuide.addEventListener("click", downloadAiIntegrationGuide);
  els.applyPastedAiResult.addEventListener("click", applyPastedAiResult);
  els.aiPasteResult.addEventListener("input", updateButtons);
  els.classMode.addEventListener("change", reprocessCurrentIfReady);
  els.maskThreshold.addEventListener("change", reprocessCurrentIfReady);
  els.silhouetteGrow.addEventListener("change", reprocessCurrentIfReady);
  [els.strength, els.maxLuma, els.contrast].forEach((input) => {
    input.addEventListener("change", rebrightenCurrentIfReady);
  });
  els.requireSeg.addEventListener("change", reprocessCurrentIfReady);
  els.strictMaskQuality.addEventListener("change", reprocessCurrentIfReady);
  els.mainOnly.addEventListener("change", reprocessCurrentIfReady);
  els.useSilhouetteGrow.addEventListener("change", reprocessCurrentIfReady);
  els.showMask.addEventListener("change", renderCurrent);
  els.showOutline.addEventListener("change", renderCurrent);
  els.showBoxes.addEventListener("change", renderCurrent);

  setStatus("等待加载模型", "idle");
  loadAiSettings();
  renderAiProcess();
  renderAiTrace();
  updateAiProviderUi();
  updateButtons();
  const selftest = new URLSearchParams(window.location.search).get("selftest");
  if (selftest === "mask") {
    runMaskPixelSelfTest();
  } else if (selftest === "ai") {
    void runAiRequestSelfTest();
  }
  loadBuiltinModel({ silent: true });
});

function assertRequiredElements() {
  const missing = Object.entries(els)
    .filter(([, element]) => !element)
    .map(([name]) => name);
  if (missing.length > 0) {
    throw new Error(`页面缺少必要控件：${missing.join(", ")}`);
  }
}

function showHome() {
  document.body.classList.add("home-active");
  document.body.classList.remove("workbench-active");
  window.scrollTo({ top: 0, behavior: "auto" });
  updateButtons();
}

function showWorkbench(target = "") {
  document.body.classList.remove("home-active");
  document.body.classList.add("workbench-active");
  window.scrollTo({ top: 0, behavior: "auto" });
  requestAnimationFrame(() => {
    renderCurrent();
    scrollWorkbenchTarget(target);
  });
  updateButtons();
}

function scrollWorkbenchTarget(target) {
  const targetMap = {
    upload: els.imageInput.closest(".tool-section"),
    recognize: els.processCurrent,
    brighten: els.processCurrent,
    api: els.aiEndpoint.closest(".ai-panel"),
    debug: els.downloadAiRequest.closest(".ai-panel"),
    download: els.downloadCurrent.closest(".actions"),
    quality: document.querySelector(".quality-panel"),
    support: els.aiStatus.closest(".ai-panel"),
  };
  const element = targetMap[target];
  if (element) {
    element.scrollIntoView({ block: "start", behavior: "smooth" });
  }
}

function handleHomeAction(action) {
  if (action === "upload") {
    showWorkbench("upload");
    els.imageInput.click();
    return;
  }
  showWorkbench(action);
}

function bindRange(input, output, digits) {
  const sync = () => {
    output.value = Number(input.value).toFixed(digits);
  };
  input.addEventListener("input", sync);
  sync();
}

async function loadImages(event) {
  const files = Array.from(event.target.files || []).filter((file) =>
    file.type.startsWith("image/"),
  );

  revokeImageUrls();
  state.images = [];
  state.currentIndex = -1;

  for (const file of files) {
    const url = URL.createObjectURL(file);
    const sourceBitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    const workingImage = await createWorkingBitmap(sourceBitmap);
    state.images.push({
      file,
      url,
      bitmap: workingImage.bitmap,
      originalWidth: workingImage.originalWidth,
      originalHeight: workingImage.originalHeight,
      scaledForProcessing: workingImage.scaled,
      detections: [],
      maskDetections: [],
      maskQuality: null,
      resultCanvas: null,
      maskCanvas: null,
      aiAnalysis: null,
      aiRawResponse: null,
      aiOutline: null,
      status: "pending",
      error: "",
    });
  }

  if (state.images.length > 0) {
    state.currentIndex = 0;
  }

  els.queueTitle.textContent =
    state.images.length > 0 ? `${state.images.length} 张照片` : "未选择照片";
  const scaledCount = state.images.filter((item) => item.scaledForProcessing).length;
  setLog(
    state.images.length > 0
      ? scaledCount > 0
        ? `照片已载入。为避免浏览器无响应，${scaledCount} 张大图已压到最长边 ${LOCAL_PROCESS_MAX_SIDE}px 后处理。`
        : "照片已载入，选择模型后即可处理。"
      : "未选择照片。",
  );
  renderThumbs();
  renderCurrent();
  updateButtons();
}

async function createWorkingBitmap(sourceBitmap) {
  const originalWidth = sourceBitmap.width;
  const originalHeight = sourceBitmap.height;
  const maxSide = Math.max(originalWidth, originalHeight);
  if (maxSide <= LOCAL_PROCESS_MAX_SIDE) {
    return {
      bitmap: sourceBitmap,
      originalWidth,
      originalHeight,
      scaled: false,
    };
  }

  const scale = LOCAL_PROCESS_MAX_SIDE / maxSide;
  const width = Math.max(1, Math.round(originalWidth * scale));
  const height = Math.max(1, Math.round(originalHeight * scale));
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(sourceBitmap, 0, 0, width, height);
  if (typeof sourceBitmap.close === "function") {
    sourceBitmap.close();
  }

  let bitmap = null;
  try {
    bitmap = await createImageBitmap(canvas);
  } catch {
    const blob = await canvas.convertToBlob({ type: "image/png" });
    bitmap = await createImageBitmap(blob);
  }

  return {
    bitmap,
    originalWidth,
    originalHeight,
    scaled: true,
  };
}

async function loadModel(event) {
  const file = event.target.files?.[0];
  if (!file) {
    return;
  }

  await loadModelFromBuffer(() => file.arrayBuffer(), file.name);
}

async function loadBuiltinModel(options = {}) {
  const failures = [];
  for (const candidate of BUILTIN_SEG_MODELS) {
    try {
      await loadModelFromBuffer(async () => {
        const response = await fetch(candidate.url, { cache: "no-store" });
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        return response.arrayBuffer();
      }, candidate.name, { ...options, silent: true, throwOnError: true });
      return;
    } catch (error) {
      failures.push(`${candidate.name}: ${error.message || error}`);
    }
  }

  state.session = null;
  state.modelSize = DEFAULT_MODEL_SIZE;
  setStatus("内置分割模型加载失败", "error");
  setLog(
    `内置模型加载失败：${failures.join("；")}。请手动选择 yolov8s-seg.onnx，或使用专门训练的飞机分割模型。`,
  );
  setBusy(false);
  updateButtons();
}

async function loadModelFromBuffer(readBuffer, modelName, options = {}) {
  try {
    setBusy(true);
    setStatus("正在加载模型", "idle");
    ensureOrt();
    ort.env.wasm.wasmPaths =
      "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    const buffer = await readBuffer();
    state.session = await ort.InferenceSession.create(buffer, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    state.modelSize = getModelInputSize(state.session);
    updateQualityPanel(null);
    applyRecommendedClassMode(state.session);
    const modelKind = describeModelKind(state.session);
    setStatus(`${modelKind.label}：${modelName}`, modelKind.ready ? "ready" : "error");
    setLog(modelKind.message);
  } catch (error) {
    state.session = null;
    state.modelSize = DEFAULT_MODEL_SIZE;
    updateQualityPanel(null);
    setStatus("模型加载失败", "error");
    if (options.silent) {
      setLog("内置分割模型自动加载失败，请手动选择 yolov8s-seg.onnx。");
    } else {
      setLog(`模型加载失败：${error.message || error}`);
    }
    if (options.throwOnError) {
      throw error;
    }
  } finally {
    setBusy(false);
    updateButtons();
  }
}

function getModelInputSize(session) {
  const inputName = session.inputNames[0];
  const meta = session.inputMetadata?.[inputName];
  const dims = meta?.dimensions || meta?.dims || [];
  const height = Number(dims[dims.length - 2]);
  const width = Number(dims[dims.length - 1]);
  if (Number.isFinite(height) && Number.isFinite(width) && height === width && height >= 320) {
    return height;
  }
  return DEFAULT_MODEL_SIZE;
}

function applyRecommendedClassMode(session) {
  const classCount = inferClassCount(session);
  if (classCount > 0 && classCount <= 1) {
    els.classMode.value = "auto";
    return;
  }
  els.classMode.value = "coco";
}

function inferClassCount(session) {
  const firstOutput = session.outputMetadata?.[session.outputNames[0]];
  const dims = firstOutput?.dimensions || firstOutput?.dims || [];
  if (dims.length !== 3) {
    return 0;
  }
  const dimA = Number(dims[1]);
  const dimB = Number(dims[2]);
  const channels = inferPredictionChannelCount(dimA, dimB);
  if (!Number.isFinite(channels)) {
    return 0;
  }
  const maskChannels = inferMaskChannelCount(session);
  return channels - 4 - maskChannels;
}

function inferPredictionChannelCount(dimA, dimB) {
  const candidates = [dimA, dimB].filter((value) => Number.isFinite(value) && value > 0);
  const channelLike = candidates.filter((value) => value <= 512);
  if (channelLike.length > 0) {
    return Math.min(...channelLike);
  }
  return 0;
}

function inferMaskChannelCount(session) {
  for (const name of session.outputNames.slice(1)) {
    const meta = session.outputMetadata?.[name];
    const dims = meta?.dimensions || meta?.dims || [];
    if (dims.length !== 4) {
      continue;
    }
    const channelA = Number(dims[1]);
    const channelB = Number(dims[3]);
    if (Number.isFinite(channelA) && channelA > 0 && channelA <= 256) {
      return channelA;
    }
    if (Number.isFinite(channelB) && channelB > 0 && channelB <= 256) {
      return channelB;
    }
  }
  return 0;
}

function ensureOrt() {
  if (!window.ort) {
    throw new Error("ONNX Runtime Web 未加载，请检查网络后刷新页面。");
  }
}

function describeModelKind(session) {
  const outputMetas = session.outputNames.map((name) => session.outputMetadata?.[name]);
  const hasSegProto = outputMetas.some((meta) => {
    const dims = meta?.dimensions || meta?.dims || [];
    if (dims.length !== 4) {
      return false;
    }
    const channelA = Number(dims[1]);
    const channelB = Number(dims[3]);
    return (channelA > 0 && channelA <= 256) || (channelB > 0 && channelB <= 256);
  });

  if (hasSegProto || session.outputNames.length >= 2) {
    return {
      ready: true,
      label: "疑似分割模型已加载",
      message:
        "模型看起来包含分割输出。处理时会优先使用飞机像素级蒙版，再只对飞机形状内部增亮。",
    };
  }

  return {
    ready: false,
    label: "普通检测模型已加载",
    message:
      "这个模型看起来只有检测框输出。若保持“要求分割模型”开启，处理会被拒绝；请换 yolov8n-seg.onnx。",
  };
}

async function processCurrent() {
  if (state.currentIndex < 0) {
    return;
  }
  setBusy(true);
  try {
    await processOne(state.currentIndex);
  } finally {
    setBusy(false);
    renderCurrent();
    renderThumbs();
    updateButtons();
  }
}

async function processAll() {
  if (!state.session || state.images.length === 0) {
    return;
  }

  setBusy(true);
  let failures = 0;
  try {
    for (let index = 0; index < state.images.length; index += 1) {
      state.currentIndex = index;
      renderThumbs();
      renderCurrent();
      try {
        await processOne(index);
      } catch {
        failures += 1;
      }
    }
    setLog(`批量处理完成。成功 ${state.images.length - failures} 张，失败 ${failures} 张。`);
  } finally {
    setBusy(false);
    renderThumbs();
    renderCurrent();
    updateButtons();
  }
}

async function processOne(index) {
  const item = state.images[index];
  if (!item || !state.session) {
    return;
  }

  item.status = "processing";
  item.error = "";
  renderThumbs();
  setLog(`正在处理：${item.file.name}`);

  try {
    const detections = await detectAirplanes(item.bitmap);
    if (detections.length === 0) {
      throw new Error("没有检测到飞机，可以尝试降低检测置信度。");
    }

    const maskDetections = selectMaskDetections(detections, bitmapArea(item.bitmap));
    await refineDetectionsWithCrop(item.bitmap, maskDetections);
    const usedSegmentation = maskDetections.some((detection) => detection.maskCoeffs);
    const usedCropRefine = maskDetections.some((detection) => detection.refined);
    if (!usedSegmentation) {
      throw new Error(
        "当前 ONNX 是普通检测模型，只能输出矩形框，无法严格识别飞机完整形状。请使用 yolov8n-seg.onnx 或其他飞机分割模型。",
      );
    }
    const maskSelection = selectStrictPlaneMask(item.bitmap, maskDetections, {
      feather: Number(els.feather.value),
      threshold: Number(els.maskThreshold.value),
      silhouetteGrow: els.useSilhouetteGrow.checked ? Number(els.silhouetteGrow.value) : 0,
      strict: true,
    });
    const maskCanvas = maskSelection.maskCanvas;
    item.maskQuality = maskSelection.quality;
    const resultCanvas = brightenImage(item.bitmap, maskCanvas, {
      strength: Number(els.strength.value),
      shadowLift: Number(els.shadowLift.value),
      maxLuma: Number(els.maxLuma.value),
      detailBoost: Number(els.detailBoost.value),
      contrast: Number(els.contrast.value),
    });
    const detailScore = measureSubjectDetail(item.bitmap, maskCanvas);

    item.detections = detections;
    item.maskDetections = maskDetections;
    item.maskCanvas = maskCanvas;
    item.resultCanvas = resultCanvas;
    item.status = "done";
    if (detailScore < 0.018) {
      setLog(
        `完成：${item.file.name}。主体接近纯剪影，原图暗部细节很少，建议降低强度并保留剪影感。${usedCropRefine ? "已使用裁剪二次分割。" : ""}${maskSelection.autoAdjusted ? "已自动放宽蒙版以补完整轮廓。" : ""}蒙版覆盖率 ${formatPercent(item.maskQuality.coverage)}，目标 ${formatPercent(item.maskQuality.target)}。`,
      );
    } else {
      setLog(
        `完成：${item.file.name}，检测到 ${detections.length} 个飞机目标，用于增亮 ${maskDetections.length} 个。已使用分割模型蒙版。${usedCropRefine ? "已使用裁剪二次分割。" : ""}${maskSelection.autoAdjusted ? "已自动放宽蒙版以补完整轮廓。" : ""}蒙版覆盖率 ${formatPercent(item.maskQuality.coverage)}，目标 ${formatPercent(item.maskQuality.target)}。`,
      );
    }
  } catch (error) {
    item.status = "error";
    item.error = error.message || String(error);
    item.maskQuality = null;
    setLog(`处理失败：${item.file.name}：${item.error}`);
    throw error;
  }
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatCsvPercent(value) {
  return Number.isFinite(value) ? (value * 100).toFixed(2) : "";
}

function formatCsvRatio(value) {
  return Number.isFinite(value) ? value.toFixed(3) : "";
}

function imageToBoxCoverageRatio(quality) {
  if (!quality || !Number.isFinite(quality.imageCoverage) || !Number.isFinite(quality.boxImageCoverage)) {
    return NaN;
  }
  return quality.imageCoverage / Math.max(0.0001, quality.boxImageCoverage);
}

function setQualityValueState(element, stateName = "") {
  element.classList.remove("warning", "danger");
  if (stateName) {
    element.classList.add(stateName);
  }
}

async function detectAirplanes(bitmap) {
  return runYoloOnBitmap(bitmap, { offsetX: 0, offsetY: 0, sourceScale: 1 });
}

async function runYoloOnBitmap(bitmap, transform) {
  const modelSize = state.modelSize || DEFAULT_MODEL_SIZE;
  const input = letterbox(bitmap, modelSize);
  const inputName = state.session.inputNames[0];
  const tensor = new ort.Tensor("float32", input.data, [1, 3, modelSize, modelSize]);
  const feeds = { [inputName]: tensor };
  const outputs = await state.session.run(feeds);
  const output = outputs[state.session.outputNames[0]];
  const segmentationProto = findSegmentationProto(outputs);
  const predictions = normalizeYoloOutput(output);
  const confidence = Number(els.confidence.value);
  const candidates = [];

  for (const row of predictions) {
    if (row.length <= AIRPLANE_CLASS_ID + 4) {
      continue;
    }

    const classCount = segmentationProto ? row.length - 4 - segmentationProto.channels : row.length - 4;
    if (classCount <= 0) {
      continue;
    }

    const classScores = row.slice(4, 4 + classCount);
    const classChoice = selectClassScore(classScores);
    if (!classChoice) {
      continue;
    }
    const { score } = classChoice;
    if (score < confidence) {
      continue;
    }
    const maskOffset = 4 + classCount;
    const maskCoeffs =
      segmentationProto && row.length >= maskOffset + segmentationProto.channels
        ? Array.from(row.slice(maskOffset, maskOffset + segmentationProto.channels))
        : null;

    const box = xywhToXyxy(row[0], row[1], row[2], row[3]);
    box[0] = clamp((box[0] - input.padX) / input.scale, 0, bitmap.width);
    box[2] = clamp((box[2] - input.padX) / input.scale, 0, bitmap.width);
    box[1] = clamp((box[1] - input.padY) / input.scale, 0, bitmap.height);
    box[3] = clamp((box[3] - input.padY) / input.scale, 0, bitmap.height);

    const localBox = [...box];
    const globalBox = [
      transform.offsetX + localBox[0] / transform.sourceScale,
      transform.offsetY + localBox[1] / transform.sourceScale,
      transform.offsetX + localBox[2] / transform.sourceScale,
      transform.offsetY + localBox[3] / transform.sourceScale,
    ];

    if (globalBox[2] > globalBox[0] && globalBox[3] > globalBox[1]) {
      candidates.push({
        box: globalBox,
        score,
        maskCoeffs,
        maskMeta: maskCoeffs
          ? { input, proto: segmentationProto, modelSize, transform, localBox, bitmapWidth: bitmap.width, bitmapHeight: bitmap.height }
          : null,
      });
    }
  }

  return nonMaxSuppression(candidates, IOU_THRESHOLD);
}

function findSegmentationProto(outputs) {
  for (const name of state.session.outputNames.slice(1)) {
    const output = outputs[name];
    if (!output || output.dims.length !== 4) {
      continue;
    }

    const dims = output.dims;
    if (dims[1] > 0 && dims[1] <= 256) {
      return {
        data: output.data,
        channels: dims[1],
        height: dims[2],
        width: dims[3],
        layout: "nchw",
      };
    }

    if (dims[3] > 0 && dims[3] <= 256) {
      return {
        data: output.data,
        channels: dims[3],
        height: dims[1],
        width: dims[2],
        layout: "nhwc",
      };
    }
  }
  return null;
}

function selectMaskDetections(detections, imageArea) {
  const usable = detections
    .filter((detection) => boxArea(detection.box) / imageArea >= MIN_MASK_DETECTION_AREA_RATIO)
    .sort((a, b) => b.score - a.score);

  if (usable.length === 0) {
    return detections.slice(0, 1);
  }

  if (els.mainOnly.checked) {
    return [usable[0]];
  }

  return suppressNearDuplicates(usable);
}

function suppressNearDuplicates(detections) {
  const selected = [];
  for (const detection of detections) {
    const duplicate = selected.some((existing) => {
      const overlap = boxIou(detection.box, existing.box);
      const containment =
        intersectionArea(detection.box, existing.box) /
        Math.max(1, Math.min(boxArea(detection.box), boxArea(existing.box)));
      return overlap > 0.28 || containment > 0.72;
    });
    if (!duplicate) {
      selected.push(detection);
    }
  }
  return selected;
}

async function refineDetectionsWithCrop(bitmap, detections) {
  if (!detections.some((detection) => detection.maskCoeffs && detection.maskMeta)) {
    return;
  }

  for (const detection of detections) {
    const crop = cropAroundDetection(bitmap, detection.box, 0.28);
    if (!crop || Math.max(crop.canvas.width, crop.canvas.height) < state.modelSize * 0.72) {
      continue;
    }

    const refined = await runYoloOnBitmap(crop.canvas, {
      offsetX: crop.left,
      offsetY: crop.top,
      sourceScale: crop.scale,
    });
    const candidates = refined
      .filter((candidate) => candidate.maskCoeffs && candidate.maskMeta)
      .map((candidate) => ({
        candidate,
        overlap: boxIou(candidate.box, detection.box),
        containment:
          intersectionArea(candidate.box, detection.box) /
          Math.max(1, Math.min(boxArea(candidate.box), boxArea(detection.box))),
      }))
      .filter((entry) => entry.overlap > 0.2 || entry.containment > 0.55)
      .sort((a, b) => b.candidate.score + b.overlap - (a.candidate.score + a.overlap));

    if (candidates.length > 0) {
      const best = candidates[0].candidate;
      detection.refinedMasks = detection.refinedMasks || [];
      detection.refinedMasks.push({ maskCoeffs: best.maskCoeffs, maskMeta: best.maskMeta });
      detection.score = Math.max(detection.score, best.score);
      detection.refined = true;
    }
  }
}

function cropAroundDetection(bitmap, box, padding) {
  const boxWidth = Math.max(1, box[2] - box[0]);
  const boxHeight = Math.max(1, box[3] - box[1]);
  const left = Math.max(0, Math.floor(box[0] - boxWidth * padding));
  const top = Math.max(0, Math.floor(box[1] - boxHeight * padding));
  const right = Math.min(bitmap.width, Math.ceil(box[2] + boxWidth * padding));
  const bottom = Math.min(bitmap.height, Math.ceil(box[3] + boxHeight * padding));
  const width = right - left;
  const height = bottom - top;
  if (width <= 2 || height <= 2) {
    return null;
  }

  const scale = Math.min(2.2, Math.max(1, (state.modelSize || DEFAULT_MODEL_SIZE) / Math.max(width, height)));
  const canvas = new OffscreenCanvas(Math.round(width * scale), Math.round(height * scale));
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, left, top, width, height, 0, 0, canvas.width, canvas.height);
  return { canvas, left, top, width, height, scale };
}

function letterbox(bitmap, size) {
  const scale = Math.min(size / bitmap.width, size / bitmap.height);
  const newWidth = Math.round(bitmap.width * scale);
  const newHeight = Math.round(bitmap.height * scale);
  const padX = (size - newWidth) / 2;
  const padY = (size - newHeight) / 2;

  const canvas = new OffscreenCanvas(size, size);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(bitmap, Math.round(padX), Math.round(padY), newWidth, newHeight);

  const pixels = ctx.getImageData(0, 0, size, size).data;
  const data = new Float32Array(3 * size * size);
  const planeSize = size * size;

  for (let i = 0, p = 0; i < pixels.length; i += 4, p += 1) {
    data[p] = pixels[i] / 255;
    data[planeSize + p] = pixels[i + 1] / 255;
    data[2 * planeSize + p] = pixels[i + 2] / 255;
  }

  return { data, scale, padX, padY };
}

function normalizeYoloOutput(output) {
  const dims = output.dims;
  const data = output.data;

  if (dims.length === 3) {
    const channels = dims[1];
    const rows = dims[2];
    if (channels < rows && channels <= 200) {
      const predictions = [];
      for (let row = 0; row < rows; row += 1) {
        const values = new Float32Array(channels);
        for (let channel = 0; channel < channels; channel += 1) {
          values[channel] = data[channel * rows + row];
        }
        predictions.push(values);
      }
      return predictions;
    }

    const predictions = [];
    for (let row = 0; row < channels; row += 1) {
      predictions.push(data.slice(row * rows, (row + 1) * rows));
    }
    return predictions;
  }

  if (dims.length === 2) {
    const rows = dims[0];
    const cols = dims[1];
    const predictions = [];
    for (let row = 0; row < rows; row += 1) {
      predictions.push(data.slice(row * cols, (row + 1) * cols));
    }
    return predictions;
  }

  throw new Error(`不支持的模型输出形状：${dims.join("x")}`);
}

function selectClassScore(classScores) {
  if (els.classMode.value === "auto") {
    let bestIndex = -1;
    let bestScore = -Infinity;
    for (let index = 0; index < classScores.length; index += 1) {
      if (classScores[index] > bestScore) {
        bestScore = classScores[index];
        bestIndex = index;
      }
    }
    return bestIndex >= 0 ? { classId: bestIndex, score: bestScore } : null;
  }

  if (classScores.length <= AIRPLANE_CLASS_ID) {
    return null;
  }
  return { classId: AIRPLANE_CLASS_ID, score: classScores[AIRPLANE_CLASS_ID] };
}

function xywhToXyxy(x, y, width, height) {
  return [x - width / 2, y - height / 2, x + width / 2, y + height / 2];
}

function nonMaxSuppression(candidates, iouThreshold) {
  const sorted = [...candidates].sort((a, b) => b.score - a.score);
  const keep = [];

  while (sorted.length > 0) {
    const current = sorted.shift();
    keep.push(current);
    for (let index = sorted.length - 1; index >= 0; index -= 1) {
      if (boxIou(current.box, sorted[index].box) > iouThreshold) {
        sorted.splice(index, 1);
      }
    }
  }

  return keep;
}

function boxIou(a, b) {
  const intersection = intersectionArea(a, b);
  const areaA = boxArea(a);
  const areaB = boxArea(b);
  const union = areaA + areaB - intersection;
  return union > 0 ? intersection / union : 0;
}

function intersectionArea(a, b) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  return Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
}

function boxArea(box) {
  return Math.max(0, box[2] - box[0]) * Math.max(0, box[3] - box[1]);
}

function bitmapArea(bitmap) {
  return bitmap.width * bitmap.height;
}

function makePlaneMask(bitmap, detections, settings) {
  if (detections.some((detection) => detection.maskCoeffs && detection.maskMeta)) {
    return makeYoloSegMask(bitmap, detections, settings);
  }
  throw new Error(
    "当前模型没有分割蒙版输出，不能严格描出飞机完整形状。请使用 yolov8s-seg.onnx、yolov8n-seg.onnx，或专门训练的飞机分割 ONNX。",
  );
}

function selectStrictPlaneMask(bitmap, detections, settings) {
  const baseThreshold = Number.isFinite(settings.threshold) ? settings.threshold : 0.32;
  const baseGrow = Number.isFinite(settings.silhouetteGrow) ? settings.silhouetteGrow : 0;
  const candidates = [
    { threshold: baseThreshold, silhouetteGrow: 0 },
    { threshold: Math.min(0.65, Math.max(baseThreshold + 0.06, 0.38)), silhouetteGrow: 0 },
    { threshold: Math.min(0.65, Math.max(baseThreshold + 0.14, 0.46)), silhouetteGrow: 0 },
    { threshold: baseThreshold, silhouetteGrow: baseGrow },
    { threshold: Math.max(0.22, baseThreshold - 0.06), silhouetteGrow: Math.max(baseGrow, 0.35) },
    { threshold: Math.max(0.18, baseThreshold - 0.12), silhouetteGrow: Math.max(baseGrow, 0.48) },
  ];
  let best = null;
  let bestValid = null;
  let lastError = null;

  for (const candidate of candidates) {
    const maskCanvas = makePlaneMask(bitmap, detections, {
      ...settings,
      threshold: candidate.threshold,
      silhouetteGrow: candidate.silhouetteGrow,
    });
    const quality = measureMaskQuality(bitmap, maskCanvas, detections);
    const score = maskCompletenessScore(quality) + connectedSubjectAreaScoreCanvas(maskCanvas, bitmap);
    const selection = {
      maskCanvas,
      quality,
      score,
      autoAdjusted:
        Math.abs(candidate.threshold - baseThreshold) > 0.0001 ||
        Math.abs(candidate.silhouetteGrow - baseGrow) > 0.0001,
    };
    if (!best || score > best.score) {
      best = selection;
    }
    if (!settings.strict) {
      return selection;
    }
    try {
      assertMaskQuality(quality);
      if (!bestValid || score > bestValid.score) {
        bestValid = selection;
      }
    } catch (error) {
      lastError = error;
      if (
        quality.coverage > Math.min(0.42, Math.max(0.16, quality.target * 4)) &&
        candidate.threshold >= Math.min(0.65, Math.max(baseThreshold + 0.14, 0.46))
      ) {
        break;
      }
    }
  }

  if (bestValid) {
    return bestValid;
  }

  if (best) {
    try {
      assertMaskQuality(best.quality);
      return best;
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError || new Error("飞机蒙版质量不足，不能保证完整飞机形状。");
}

function maskCompletenessScore(quality) {
  if (!quality) {
    return 0;
  }
  const horizontalTipTarget = Math.max(0.04, quality.target * 0.45);
  const verticalTipTarget = Math.max(0.03, quality.target * 0.35);
  const maxCoverage = Math.min(0.42, Math.max(0.16, quality.target * 4));
  const maxImageCoverage = Math.min(0.48, Math.max(0.04, quality.boxImageCoverage * 2.4));
  const oversizePenalty = quality.coverage > maxCoverage ? (quality.coverage - maxCoverage) / maxCoverage : 0;
  const imageOversizePenalty = quality.imageCoverage > maxImageCoverage
    ? (quality.imageCoverage - maxImageCoverage) / maxImageCoverage
    : 0;
  const coverageScore = Math.min(1, quality.coverage / Math.max(0.001, quality.target));
  const widthScore = Math.min(1, quality.widthSpan / 0.58);
  const heightScore = Math.min(1, quality.heightSpan / 0.38);
  const leftScore = Math.min(1, quality.leftTipCoverage / horizontalTipTarget);
  const rightScore = Math.min(1, quality.rightTipCoverage / horizontalTipTarget);
  const topScore = Math.min(1, quality.topTipCoverage / verticalTipTarget);
  const bottomScore = Math.min(1, quality.bottomTipCoverage / verticalTipTarget);
  const horizontalSliceScore = Math.min(1, quality.minHorizontalSliceCoverage / Math.max(0.035, quality.target * 0.34));
  const verticalSliceScore = Math.min(1, quality.minVerticalSliceCoverage / Math.max(0.025, quality.target * 0.24));
  const horizontalWeakRunScore = Math.max(0, 1 - quality.horizontalWeakRun / 0.18);
  const verticalWeakRunScore = Math.max(0, 1 - quality.verticalWeakRun / 0.24);
  const connectedScore = Math.min(1, quality.mainComponentRatio / 0.72);
  return (
    coverageScore * 1.3 +
    widthScore +
    heightScore +
    leftScore +
    rightScore +
    topScore +
    bottomScore +
    horizontalSliceScore * 1.4 +
    verticalSliceScore +
    horizontalWeakRunScore * 1.6 +
    verticalWeakRunScore +
    connectedScore
  ) - oversizePenalty * 2.5 - imageOversizePenalty * 3.5;
}

function connectedSubjectAreaScoreCanvas(maskCanvas, bitmap) {
  const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
  const image = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  let selected = 0;
  for (let i = 0; i < image.data.length; i += 4) {
    if (image.data[i] >= 32) {
      selected += 1;
    }
  }
  return Math.min(3, (selected / Math.max(1, bitmap.width * bitmap.height)) * 12);
}

function countSelectedPixels(mask) {
  let selected = 0;
  for (let i = 0; i < mask.length; i += 1) {
    if (mask[i] >= 0.32) {
      selected += 1;
    }
  }
  return selected;
}

function makeYoloSegMask(bitmap, detections, settings) {
  const threshold = clamp(settings.threshold, 0.15, 0.65);
  const finalMask = new OffscreenCanvas(bitmap.width, bitmap.height);
  const finalCtx = finalMask.getContext("2d", { willReadFrequently: true });
  finalCtx.imageSmoothingEnabled = true;
  finalCtx.imageSmoothingQuality = "high";

  for (const detection of detections) {
    if (!detection.maskCoeffs || !detection.maskMeta) {
      continue;
    }
    drawDetectionProbabilityMask(finalCtx, bitmap, {
      maskCoeffs: detection.maskCoeffs,
      maskMeta: detection.maskMeta,
    });
    for (const refinedMask of detection.refinedMasks || []) {
      drawDetectionProbabilityMask(finalCtx, bitmap, refinedMask);
    }
  }

  const finalImage = finalCtx.getImageData(0, 0, bitmap.width, bitmap.height);
  const probabilities = new Float32Array(bitmap.width * bitmap.height);
  for (let i = 0; i < probabilities.length; i += 1) {
    probabilities[i] = finalImage.data[i * 4] / 255;
  }
  const boxes = detections.map((detection) => detection.box);
  const alpha = adaptiveHysteresisMask(
    probabilities,
    bitmap.width,
    bitmap.height,
    threshold,
    Math.max(0.08, threshold - 0.14),
    boxes,
  );
  growDarkSilhouette(bitmap, alpha, bitmap.width, bitmap.height, boxes, settings.silhouetteGrow);
  growConnectedSubject(bitmap, alpha, bitmap.width, bitmap.height, boxes, settings.silhouetteGrow);
  keepAircraftComponents(alpha, bitmap.width, bitmap.height, boxes);
  keepPrimaryAircraftComponent(alpha, bitmap.width, bitmap.height, boxes);
  closeMask(alpha, bitmap.width, bitmap.height, boxes, 1);
  fillMaskHoles(alpha, bitmap.width, bitmap.height, boxes);
  for (let i = 0; i < alpha.length; i += 1) {
    const value = alpha[i] >= 0.32 ? 255 : 0;
    const offset = i * 4;
    finalImage.data[offset] = value;
    finalImage.data[offset + 1] = value;
    finalImage.data[offset + 2] = value;
    finalImage.data[offset + 3] = 255;
  }
  finalCtx.putImageData(finalImage, 0, 0);

  if (settings.feather > 0) {
    return featherInsideMask(finalMask, Math.min(settings.feather, 6));
  }

  return finalMask;
}

function drawDetectionProbabilityMask(finalCtx, bitmap, detection) {
  const { input, proto, modelSize, transform, localBox, bitmapWidth, bitmapHeight } = detection.maskMeta;
  const protoCanvas = new OffscreenCanvas(proto.width, proto.height);
  const protoCtx = protoCanvas.getContext("2d");
  const protoImage = protoCtx.createImageData(proto.width, proto.height);
  const modelBox = [
    localBox[0] * input.scale + input.padX,
    localBox[1] * input.scale + input.padY,
    localBox[2] * input.scale + input.padX,
    localBox[3] * input.scale + input.padY,
  ];

  for (let y = 0; y < proto.height; y += 1) {
    for (let x = 0; x < proto.width; x += 1) {
      const modelX = ((x + 0.5) / proto.width) * modelSize;
      const modelY = ((y + 0.5) / proto.height) * modelSize;
      const inside =
        modelX >= modelBox[0] &&
        modelX <= modelBox[2] &&
        modelY >= modelBox[1] &&
        modelY <= modelBox[3];
      const probability = inside ? sigmoid(dotProto(proto, detection.maskCoeffs, x, y)) : 0;
      const alpha = Math.round(clamp(probability, 0, 1) * 255);
      const offset = (y * proto.width + x) * 4;
      protoImage.data[offset] = alpha;
      protoImage.data[offset + 1] = alpha;
      protoImage.data[offset + 2] = alpha;
      protoImage.data[offset + 3] = 255;
    }
  }

  protoCtx.putImageData(protoImage, 0, 0);

  const modelMask = new OffscreenCanvas(modelSize, modelSize);
  const modelCtx = modelMask.getContext("2d");
  modelCtx.imageSmoothingEnabled = true;
  modelCtx.imageSmoothingQuality = "high";
  modelCtx.drawImage(protoCanvas, 0, 0, modelSize, modelSize);

  const localMask = new OffscreenCanvas(bitmapWidth, bitmapHeight);
  const localCtx = localMask.getContext("2d");
  localCtx.imageSmoothingEnabled = true;
  localCtx.imageSmoothingQuality = "high";
  localCtx.drawImage(
    modelMask,
    input.padX,
    input.padY,
    bitmapWidth * input.scale,
    bitmapHeight * input.scale,
    0,
    0,
    bitmapWidth,
    bitmapHeight,
  );

  finalCtx.globalCompositeOperation = "lighter";
  finalCtx.drawImage(
    localMask,
    0,
    0,
    bitmapWidth,
    bitmapHeight,
    transform.offsetX,
    transform.offsetY,
    bitmapWidth / transform.sourceScale,
    bitmapHeight / transform.sourceScale,
  );
  finalCtx.globalCompositeOperation = "source-over";
}

function dotProto(proto, coeffs, x, y) {
  let sum = 0;
  if (proto.layout === "nchw") {
    const planeSize = proto.width * proto.height;
    const pixel = y * proto.width + x;
    for (let channel = 0; channel < proto.channels; channel += 1) {
      sum += coeffs[channel] * proto.data[channel * planeSize + pixel];
    }
    return sum;
  }

  const base = (y * proto.width + x) * proto.channels;
  for (let channel = 0; channel < proto.channels; channel += 1) {
    sum += coeffs[channel] * proto.data[base + channel];
  }
  return sum;
}

function sigmoid(value) {
  return 1 / (1 + Math.exp(-value));
}

function growDarkSilhouette(bitmap, alpha, width, height, boxes, strength) {
  if (!strength || strength <= 0) {
    return;
  }

  const source = new OffscreenCanvas(width, height);
  const sourceCtx = source.getContext("2d", { willReadFrequently: true });
  sourceCtx.drawImage(bitmap, 0, 0);
  const sourceData = sourceCtx.getImageData(0, 0, width, height).data;
  const maxPasses = Math.max(1, Math.round(2 + strength * 5));

  for (const box of boxes) {
    const boxWidth = Math.max(1, box[2] - box[0]);
    const boxHeight = Math.max(1, box[3] - box[1]);
    const left = Math.max(1, Math.floor(box[0] - boxWidth * 0.04));
    const top = Math.max(1, Math.floor(box[1] - boxHeight * 0.04));
    const right = Math.min(width - 1, Math.ceil(box[2] + boxWidth * 0.04));
    const bottom = Math.min(height - 1, Math.ceil(box[3] + boxHeight * 0.04));
    if (right <= left || bottom <= top) {
      continue;
    }

    const borderStats = sampleBorderStats(sourceData, width, left, top, right, bottom);
    const innerStats = sampleInnerStats(sourceData, width, left, top, right, bottom);
    const darkSubject = innerStats.luma <= borderStats.luma + 0.03;
    if (!darkSubject) {
      continue;
    }

    const threshold = Math.max(0.025, borderStats.deviation * (0.9 + (1 - strength) * 0.9));
    for (let pass = 0; pass < maxPasses; pass += 1) {
      const copy = alpha.slice();
      let changed = 0;

      for (let y = top; y < bottom; y += 1) {
        for (let x = left; x < right; x += 1) {
          const index = y * width + x;
          if (copy[index] >= 0.32) {
            continue;
          }
          const connected =
            copy[index - 1] >= 0.32 ||
            copy[index + 1] >= 0.32 ||
            copy[index - width] >= 0.32 ||
            copy[index + width] >= 0.32 ||
            copy[index - width - 1] >= 0.32 ||
            copy[index - width + 1] >= 0.32 ||
            copy[index + width - 1] >= 0.32 ||
            copy[index + width + 1] >= 0.32;
          if (!connected) {
            continue;
          }

          const luma = pixelLuma(sourceData, width, x, y);
          const darkContrast = (borderStats.luma - luma) / threshold;
          const spatial = aircraftSpatialWeight(x, y, left, top, right, bottom);
          if (darkContrast > 0.45 && spatial > 0.18) {
            alpha[index] = Math.max(alpha[index], Math.min(1, 0.55 + strength * 0.45));
            changed += 1;
          }
        }
      }

      if (changed === 0) {
        break;
      }
    }
  }
}

function growConnectedSubject(bitmap, alpha, width, height, boxes, strength) {
  if (!strength || strength <= 0 || boxes.length === 0) {
    return;
  }

  const source = new OffscreenCanvas(width, height);
  const sourceCtx = source.getContext("2d", { willReadFrequently: true });
  sourceCtx.drawImage(bitmap, 0, 0);
  const data = sourceCtx.getImageData(0, 0, width, height).data;
  const seedBox = selectedMaskBounds(alpha, width, height);
  if (!seedBox) {
    return;
  }
  const box = unionBox(boxes);
  const subjectLeft = Math.min(seedBox[0], box[0]);
  const subjectTop = Math.min(seedBox[1], box[1]);
  const subjectRight = Math.max(seedBox[2], box[2]);
  const subjectBottom = Math.max(seedBox[3], box[3]);
  const subjectWidth = Math.max(1, subjectRight - subjectLeft);
  const subjectHeight = Math.max(1, subjectBottom - subjectTop);
  const left = Math.max(0, Math.floor(subjectLeft - subjectWidth * (1.05 + strength * 0.55)));
  const right = Math.min(width, Math.ceil(subjectRight + subjectWidth * (0.55 + strength * 0.35)));
  const top = Math.max(0, Math.floor(subjectTop - subjectHeight * (0.42 + strength * 0.22)));
  const bottom = Math.min(height, Math.ceil(subjectBottom + subjectHeight * (0.28 + strength * 0.18)));
  if (right <= left || bottom <= top) {
    return;
  }

  const regionWidth = right - left;
  const regionHeight = bottom - top;
  const border = Math.max(3, Math.round(Math.min(regionWidth, regionHeight) * 0.045));
  const seedLumas = [];
  const borderLumas = [];
  const seedRgb = [0, 0, 0];
  const borderRgb = [0, 0, 0];
  let seedCount = 0;
  let borderCount = 0;

  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      const index = y * width + x;
      const offset = index * 4;
      const luma = luminance(data[offset] / 255, data[offset + 1] / 255, data[offset + 2] / 255);
      if (alpha[index] >= 0.32) {
        seedLumas.push(luma);
        seedRgb[0] += data[offset] / 255;
        seedRgb[1] += data[offset + 1] / 255;
        seedRgb[2] += data[offset + 2] / 255;
        seedCount += 1;
      }
      const isBorder = x - left < border || right - x <= border || y - top < border || bottom - y <= border;
      if (isBorder) {
        borderLumas.push(luma);
        borderRgb[0] += data[offset] / 255;
        borderRgb[1] += data[offset + 1] / 255;
        borderRgb[2] += data[offset + 2] / 255;
        borderCount += 1;
      }
    }
  }
  if (seedCount === 0 || borderCount === 0) {
    return;
  }

  const seedLuma = median(seedLumas);
  const borderLuma = median(borderLumas);
  const borderDev = median(borderLumas.map((value) => Math.abs(value - borderLuma))) || 0.025;
  const seedDev = median(seedLumas.map((value) => Math.abs(value - seedLuma))) || 0.025;
  const seedColor = seedRgb.map((value) => value / seedCount);
  const borderColor = borderRgb.map((value) => value / borderCount);
  const contrastFloor = Math.max(0.02, borderDev * 1.15);
  const seedLimit = Math.max(0.14, seedDev * 6 + 0.06);
  const lumaSeedLimit = Math.max(0.12, seedDev * 5 + 0.05);
  const allowed = new Uint8Array(regionWidth * regionHeight);
  const seed = new Uint8Array(regionWidth * regionHeight);

  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      const localIndex = (y - top) * regionWidth + (x - left);
      const index = y * width + x;
      const offset = index * 4;
      const rgb = [data[offset] / 255, data[offset + 1] / 255, data[offset + 2] / 255];
      const luma = luminance(rgb[0], rgb[1], rgb[2]);
      const seedDistance = colorDistance(rgb, seedColor);
      const borderDistance = colorDistance(rgb, borderColor);
      const visuallySubject =
        borderDistance > contrastFloor &&
        seedDistance <= Math.max(seedLimit, borderDistance * 0.92) &&
        Math.abs(luma - seedLuma) <= lumaSeedLimit;
      const lumaSubject =
        Math.abs(luma - borderLuma) > contrastFloor && Math.abs(luma - seedLuma) <= lumaSeedLimit;
      const foregroundSubject =
        Math.abs(luma - borderLuma) > Math.max(0.04, borderDev * 2.2) &&
        borderDistance > Math.max(0.05, contrastFloor * 1.4);
      const isSeed = alpha[index] >= 0.32;
      allowed[localIndex] = visuallySubject || lumaSubject || foregroundSubject || isSeed ? 1 : 0;
      seed[localIndex] = isSeed ? 1 : 0;
    }
  }

  const connected = connectedPixelsFromSeed(allowed, seed, regionWidth, regionHeight);
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      if (connected[(y - top) * regionWidth + (x - left)]) {
        alpha[y * width + x] = Math.max(alpha[y * width + x], 1);
      }
    }
  }
}

function selectedMaskBounds(alpha, width, height) {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      if (alpha[row + x] >= 0.32) {
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x + 1);
        maxY = Math.max(maxY, y + 1);
      }
    }
  }
  return maxX >= minX && maxY >= minY ? [minX, minY, maxX, maxY] : null;
}

function connectedPixelsFromSeed(allowed, seed, width, height) {
  const connected = new Uint8Array(allowed.length);
  const queue = [];
  for (let index = 0; index < seed.length; index += 1) {
    if (seed[index] && allowed[index]) {
      queue.push(index);
    }
  }
  while (queue.length > 0) {
    const index = queue.pop();
    if (connected[index]) {
      continue;
    }
    connected[index] = 1;
    const x = index % width;
    const y = Math.floor(index / width);
    for (let ny = Math.max(0, y - 1); ny <= Math.min(height - 1, y + 1); ny += 1) {
      for (let nx = Math.max(0, x - 1); nx <= Math.min(width - 1, x + 1); nx += 1) {
        const nextIndex = ny * width + nx;
        if (!connected[nextIndex] && allowed[nextIndex]) {
          queue.push(nextIndex);
        }
      }
    }
  }
  return connected;
}

function colorDistance(first, second) {
  return Math.sqrt(
    (first[0] - second[0]) ** 2 +
      (first[1] - second[1]) ** 2 +
      (first[2] - second[2]) ** 2,
  );
}

function median(values) {
  if (!values.length) {
    return 0;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];
}

function aircraftSpatialWeight(x, y, left, top, right, bottom) {
  const cx = (left + right) / 2;
  const cy = (top + bottom) / 2;
  const rx = Math.max(1, (right - left) / 2);
  const ry = Math.max(1, (bottom - top) / 2);
  const normalized = ((x - cx) / rx) ** 4 + ((y - cy) / ry) ** 4;
  return Math.max(0, Math.min(1, 1 - normalized * 0.22));
}

function adaptiveHysteresisMask(probabilities, width, height, highThreshold, lowThreshold, boxes) {
  const attempts = [
    [highThreshold, lowThreshold],
    [Math.max(0.12, highThreshold - 0.05), Math.max(0.07, lowThreshold - 0.04)],
    [Math.max(0.10, highThreshold - 0.1), Math.max(0.06, lowThreshold - 0.08)],
  ];
  let bestMask = null;
  let bestCoverage = -1;

  for (const [high, low] of attempts) {
    const mask = hysteresisMask(probabilities, width, height, high, low);
    const coverage = maskCoverageInBoxes(mask, width, height, boxes);
    if (coverage > bestCoverage) {
      bestMask = mask;
      bestCoverage = coverage;
    }
    if (coverage >= targetCoverageForBoxes(boxes)) {
      return mask;
    }
  }

  return bestMask || new Float32Array(probabilities.length);
}

function targetCoverageForBoxes(boxes) {
  if (!boxes.length) {
    return 0.08;
  }
  let weightedCoverage = 0;
  let totalArea = 0;
  for (const box of boxes) {
    const width = Math.max(1, box[2] - box[0]);
    const height = Math.max(1, box[3] - box[1]);
    const area = width * height;
    const aspect = Math.max(width / height, height / width);
    const target = clamp(0.18 - aspect * 0.018, 0.055, 0.12);
    weightedCoverage += target * area;
    totalArea += area;
  }
  return totalArea > 0 ? weightedCoverage / totalArea : 0.08;
}

function maskCoverageInBoxes(mask, width, height, boxes) {
  let selected = 0;
  let total = 0;
  for (const box of boxes) {
    const left = Math.max(0, Math.floor(box[0]));
    const top = Math.max(0, Math.floor(box[1]));
    const right = Math.min(width, Math.ceil(box[2]));
    const bottom = Math.min(height, Math.ceil(box[3]));
    for (let y = top; y < bottom; y += 1) {
      for (let x = left; x < right; x += 1) {
        total += 1;
        if (mask[y * width + x] >= 0.32) {
          selected += 1;
        }
      }
    }
  }
  return total > 0 ? selected / total : 0;
}

function maskSpanInBoxes(mask, width, height, boxes) {
  if (boxes.length === 0) {
    return [0, 0];
  }
  const unionBox = [
    Math.min(...boxes.map((box) => box[0])),
    Math.min(...boxes.map((box) => box[1])),
    Math.max(...boxes.map((box) => box[2])),
    Math.max(...boxes.map((box) => box[3])),
  ];
  const left = Math.max(0, Math.floor(unionBox[0]));
  const top = Math.max(0, Math.floor(unionBox[1]));
  const right = Math.min(width, Math.ceil(unionBox[2]));
  const bottom = Math.min(height, Math.ceil(unionBox[3]));
  if (right <= left || bottom <= top) {
    return [0, 0];
  }

  let minX = right;
  let minY = bottom;
  let maxX = left - 1;
  let maxY = top - 1;
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      if (mask[y * width + x] < 0.32) {
        continue;
      }
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
  }
  if (maxX < minX || maxY < minY) {
    return [0, 0];
  }
  return [(maxX - minX + 1) / (right - left), (maxY - minY + 1) / (bottom - top)];
}

function tipCoveragesInBoxes(mask, width, height, boxes) {
  if (boxes.length === 0) {
    return [0, 0, 0, 0];
  }
  const unionBox = [
    Math.min(...boxes.map((box) => box[0])),
    Math.min(...boxes.map((box) => box[1])),
    Math.max(...boxes.map((box) => box[2])),
    Math.max(...boxes.map((box) => box[3])),
  ];
  const left = Math.max(0, Math.floor(unionBox[0]));
  const top = Math.max(0, Math.floor(unionBox[1]));
  const right = Math.min(width, Math.ceil(unionBox[2]));
  const bottom = Math.min(height, Math.ceil(unionBox[3]));
  if (right <= left || bottom <= top) {
    return [0, 0, 0, 0];
  }

  let minX = right;
  let minY = bottom;
  let maxX = left - 1;
  let maxY = top - 1;
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      if (mask[y * width + x] < 0.32) {
        continue;
      }
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
  }
  if (maxX < minX || maxY < minY) {
    return [0, 0, 0, 0];
  }

  const spanWidth = Math.max(1, maxX - minX + 1);
  const spanHeight = Math.max(1, maxY - minY + 1);
  const xBand = Math.max(3, Math.ceil(spanWidth * 0.12));
  const yBand = Math.max(3, Math.ceil(spanHeight * 0.12));
  return [
    maskRegionCoverage(mask, width, minX, minY, Math.min(maxX + 1, minX + xBand), maxY + 1),
    maskRegionCoverage(mask, width, Math.max(minX, maxX + 1 - xBand), minY, maxX + 1, maxY + 1),
    maskRegionCoverage(mask, width, minX, minY, maxX + 1, Math.min(maxY + 1, minY + yBand)),
    maskRegionCoverage(mask, width, minX, Math.max(minY, maxY + 1 - yBand), maxX + 1, maxY + 1),
  ];
}

function maskRegionCoverage(mask, width, left, top, right, bottom) {
  let selected = 0;
  let total = 0;
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      total += 1;
      if (mask[y * width + x] >= 0.32) {
        selected += 1;
      }
    }
  }
  return total > 0 ? selected / total : 0;
}

function sliceCoveragesInBoxes(mask, width, height, boxes) {
  if (boxes.length === 0) {
    return [0, 0];
  }
  const unionBox = [
    Math.min(...boxes.map((box) => box[0])),
    Math.min(...boxes.map((box) => box[1])),
    Math.max(...boxes.map((box) => box[2])),
    Math.max(...boxes.map((box) => box[3])),
  ];
  const left = Math.max(0, Math.floor(unionBox[0]));
  const top = Math.max(0, Math.floor(unionBox[1]));
  const right = Math.min(width, Math.ceil(unionBox[2]));
  const bottom = Math.min(height, Math.ceil(unionBox[3]));
  if (right <= left || bottom <= top) {
    return [0, 0];
  }

  let minX = right;
  let minY = bottom;
  let maxX = left - 1;
  let maxY = top - 1;
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      if (mask[y * width + x] < 0.32) {
        continue;
      }
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
  }
  if (maxX < minX || maxY < minY) {
    return [0, 0];
  }

  return [
    minSliceCoverage(mask, width, minX, minY, maxX + 1, maxY + 1, "x", 7, 1),
    minSliceCoverage(mask, width, minX, minY, maxX + 1, maxY + 1, "y", 5, 1),
  ];
}

function minSliceCoverage(mask, width, left, top, right, bottom, axis, slices, trimEnds) {
  const length = axis === "x" ? right - left : bottom - top;
  const coverages = [];
  for (let index = 0; index < slices; index += 1) {
    const start = Math.round((length * index) / slices);
    const end = Math.round((length * (index + 1)) / slices);
    if (end <= start) {
      continue;
    }
    const segment =
      axis === "x"
        ? maskRegionCoverage(mask, width, left + start, top, left + end, bottom)
        : maskRegionCoverage(mask, width, left, top + start, right, top + end);
    coverages.push(segment);
  }
  const trimmed = coverages.length > trimEnds * 2 ? coverages.slice(trimEnds, -trimEnds) : coverages;
  return trimmed.length > 0 ? Math.min(...trimmed) : 0;
}

function weakRunRatiosInBoxes(mask, width, height, boxes) {
  if (boxes.length === 0) {
    return [1, 1];
  }
  const unionBox = [
    Math.min(...boxes.map((box) => box[0])),
    Math.min(...boxes.map((box) => box[1])),
    Math.max(...boxes.map((box) => box[2])),
    Math.max(...boxes.map((box) => box[3])),
  ];
  const left = Math.max(0, Math.floor(unionBox[0]));
  const top = Math.max(0, Math.floor(unionBox[1]));
  const right = Math.min(width, Math.ceil(unionBox[2]));
  const bottom = Math.min(height, Math.ceil(unionBox[3]));
  if (right <= left || bottom <= top) {
    return [1, 1];
  }

  let minX = right;
  let minY = bottom;
  let maxX = left - 1;
  let maxY = top - 1;
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      if (mask[y * width + x] < 0.32) {
        continue;
      }
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
  }
  if (maxX < minX || maxY < minY) {
    return [1, 1];
  }

  const colCoverages = [];
  for (let x = minX; x <= maxX; x += 1) {
    colCoverages.push(maskRegionCoverage(mask, width, x, minY, x + 1, maxY + 1));
  }
  const rowCoverages = [];
  for (let y = minY; y <= maxY; y += 1) {
    rowCoverages.push(maskRegionCoverage(mask, width, minX, y, maxX + 1, y + 1));
  }
  return [maxWeakRunRatio(colCoverages, 0.03), maxWeakRunRatio(rowCoverages, 0.025)];
}

function maxWeakRunRatio(values, threshold) {
  if (values.length === 0) {
    return 1;
  }
  let maxRun = 0;
  let current = 0;
  for (const value of values) {
    if (value < threshold) {
      current += 1;
      maxRun = Math.max(maxRun, current);
    } else {
      current = 0;
    }
  }
  return maxRun / values.length;
}

function mainComponentRatioInBoxes(mask, width, height, boxes) {
  if (boxes.length === 0) {
    return 0;
  }
  const unionBox = [
    Math.min(...boxes.map((box) => box[0])),
    Math.min(...boxes.map((box) => box[1])),
    Math.max(...boxes.map((box) => box[2])),
    Math.max(...boxes.map((box) => box[3])),
  ];
  const left = Math.max(0, Math.floor(unionBox[0]));
  const top = Math.max(0, Math.floor(unionBox[1]));
  const right = Math.min(width, Math.ceil(unionBox[2]));
  const bottom = Math.min(height, Math.ceil(unionBox[3]));
  if (right <= left || bottom <= top) {
    return 0;
  }

  const regionWidth = right - left;
  const regionHeight = bottom - top;
  const visited = new Uint8Array(regionWidth * regionHeight);
  let total = 0;
  let largest = 0;
  const stack = [];

  for (let y = 0; y < regionHeight; y += 1) {
    for (let x = 0; x < regionWidth; x += 1) {
      if (mask[(top + y) * width + left + x] >= 0.32) {
        total += 1;
      }
    }
  }
  if (total === 0) {
    return 0;
  }

  for (let startY = 0; startY < regionHeight; startY += 1) {
    for (let startX = 0; startX < regionWidth; startX += 1) {
      const startIndex = startY * regionWidth + startX;
      if (visited[startIndex] || mask[(top + startY) * width + left + startX] < 0.32) {
        continue;
      }
      let count = 0;
      visited[startIndex] = 1;
      stack.push(startIndex);
      while (stack.length > 0) {
        const index = stack.pop();
        const x = index % regionWidth;
        const y = Math.floor(index / regionWidth);
        count += 1;
        for (let nextY = Math.max(0, y - 1); nextY <= Math.min(regionHeight - 1, y + 1); nextY += 1) {
          for (let nextX = Math.max(0, x - 1); nextX <= Math.min(regionWidth - 1, x + 1); nextX += 1) {
            const nextIndex = nextY * regionWidth + nextX;
            if (visited[nextIndex] || mask[(top + nextY) * width + left + nextX] < 0.32) {
              continue;
            }
            visited[nextIndex] = 1;
            stack.push(nextIndex);
          }
        }
      }
      largest = Math.max(largest, count);
    }
  }

  return largest / total;
}

function measureMaskQuality(bitmap, maskCanvas, detections) {
  const boxes = detections.map((detection) => detection.box);
  const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
  const image = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  const hardMask = new Float32Array(bitmap.width * bitmap.height);
  for (let i = 0; i < hardMask.length; i += 1) {
    hardMask[i] = image.data[i * 4] >= 32 ? 1 : 0;
  }
  const imageCoverage = countSelectedPixels(hardMask) / Math.max(1, hardMask.length);
  const boxImageCoverage = boxCoverageInImage(boxes, bitmap.width, bitmap.height);
  const referenceBoxes = qualityReferenceBoxes(hardMask, bitmap.width, bitmap.height, boxes);

  const coverage = maskCoverageInBoxes(hardMask, bitmap.width, bitmap.height, referenceBoxes);
  const [widthSpan, heightSpan] = maskSpanInBoxes(hardMask, bitmap.width, bitmap.height, referenceBoxes);
  const [leftTipCoverage, rightTipCoverage, topTipCoverage, bottomTipCoverage] = tipCoveragesInBoxes(
    hardMask,
    bitmap.width,
    bitmap.height,
    referenceBoxes,
  );
  const [minHorizontalSliceCoverage, minVerticalSliceCoverage] = sliceCoveragesInBoxes(
    hardMask,
    bitmap.width,
    bitmap.height,
    referenceBoxes,
  );
  const [horizontalWeakRun, verticalWeakRun] = weakRunRatiosInBoxes(
    hardMask,
    bitmap.width,
    bitmap.height,
    referenceBoxes,
  );
  const mainComponentRatio = mainComponentRatioInBoxes(hardMask, bitmap.width, bitmap.height, referenceBoxes);
  const target = targetCoverageForBoxes(boxes);
  return {
    imageCoverage,
    boxImageCoverage,
    coverage,
    target,
    widthSpan,
    heightSpan,
    leftTipCoverage,
    rightTipCoverage,
    topTipCoverage,
    bottomTipCoverage,
    minHorizontalSliceCoverage,
    minVerticalSliceCoverage,
    horizontalWeakRun,
    verticalWeakRun,
    mainComponentRatio,
    modelSize: state.modelSize || DEFAULT_MODEL_SIZE,
  };
}

function qualityReferenceBoxes(mask, width, height, boxes) {
  if (boxes.length === 0) {
    return boxes;
  }
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      if (mask[row + x] >= 0.32) {
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x + 1);
        maxY = Math.max(maxY, y + 1);
      }
    }
  }
  if (maxX < minX || maxY < minY) {
    return boxes;
  }
  const union = unionBox(boxes);
  return [[
    Math.max(0, Math.min(union[0], minX)),
    Math.max(0, Math.min(union[1], minY)),
    Math.min(width, Math.max(union[2], maxX)),
    Math.min(height, Math.max(union[3], maxY)),
  ]];
}

function unionBox(boxes) {
  return [
    Math.min(...boxes.map((box) => box[0])),
    Math.min(...boxes.map((box) => box[1])),
    Math.max(...boxes.map((box) => box[2])),
    Math.max(...boxes.map((box) => box[3])),
  ];
}

function boxCoverageInImage(boxes, width, height) {
  if (width <= 0 || height <= 0) {
    return 0;
  }
  let area = 0;
  for (const box of boxes) {
    const left = clamp(box[0], 0, width);
    const top = clamp(box[1], 0, height);
    const right = clamp(box[2], 0, width);
    const bottom = clamp(box[3], 0, height);
    if (right > left && bottom > top) {
      area += (right - left) * (bottom - top);
    }
  }
  return Math.min(1, area / (width * height));
}

function assertMaskQuality(quality) {
  if (quality.coverage <= 0.002) {
    throw new Error("飞机蒙版几乎为空，不能保证只增亮飞机完整形状。请降低分割阈值或更换更强的飞机分割模型。");
  }
  if (quality.coverage < quality.target * 0.42) {
    throw new Error(
      `飞机蒙版覆盖过小（${(quality.coverage * 100).toFixed(1)}%），可能漏掉机翼或尾翼。请降低分割阈值、提高暗部轮廓补全，或更换更强的分割模型。`,
    );
  }
  const maxCoverage = Math.min(0.42, Math.max(0.16, quality.target * 4));
  if (quality.coverage > maxCoverage) {
    throw new Error(
      `飞机蒙版覆盖过大（${(quality.coverage * 100).toFixed(1)}%，上限 ${(maxCoverage * 100).toFixed(1)}%），可能把夜空、云层或背景也选进了飞机形状。请提高分割阈值、降低暗部轮廓补全，或更换更精确的飞机分割模型。`,
    );
  }
  const maxImageCoverage = Math.min(0.48, Math.max(0.04, quality.boxImageCoverage * 2.4));
  if (quality.imageCoverage > maxImageCoverage) {
    throw new Error(
      `飞机蒙版整图选区过大（${(quality.imageCoverage * 100).toFixed(1)}%，上限 ${(maxImageCoverage * 100).toFixed(1)}%），可能把夜空、云层、地面或其他背景连进了飞机选区。请提高分割阈值、降低暗部轮廓补全，或更换更精确的飞机分割模型。`,
    );
  }
  if (quality.widthSpan < 0.58) {
    throw new Error(
      `飞机蒙版横向跨度过小（${(quality.widthSpan * 100).toFixed(1)}%），可能只选中机身而漏掉机翼。请降低分割阈值、提高暗部轮廓补全，或更换更强的分割模型。`,
    );
  }
  if (quality.heightSpan < 0.38) {
    throw new Error(
      `飞机蒙版纵向跨度过小（${(quality.heightSpan * 100).toFixed(1)}%），可能漏掉尾翼、起落架或机身上下轮廓。请降低分割阈值或更换更强的分割模型。`,
    );
  }
  const horizontalTipTarget = Math.max(0.04, quality.target * 0.45);
  const verticalTipTarget = Math.max(0.03, quality.target * 0.35);
  if (Math.min(quality.leftTipCoverage, quality.rightTipCoverage) < horizontalTipTarget) {
    throw new Error(
      `飞机蒙版左右端部支撑不足（${(quality.leftTipCoverage * 100).toFixed(1)}% / ${(quality.rightTipCoverage * 100).toFixed(1)}%，要求至少 ${(horizontalTipTarget * 100).toFixed(1)}%），可能机翼尖端没有完整选中，或只是被零散噪点撑大了跨度。请降低分割阈值、提高暗部轮廓补全，或更换更强的飞机分割模型。`,
    );
  }
  if (Math.min(quality.topTipCoverage, quality.bottomTipCoverage) < verticalTipTarget) {
    throw new Error(
      `飞机蒙版上下端部支撑不足（${(quality.topTipCoverage * 100).toFixed(1)}% / ${(quality.bottomTipCoverage * 100).toFixed(1)}%，要求至少 ${(verticalTipTarget * 100).toFixed(1)}%），可能尾翼、起落架或机身上下轮廓漏选。请降低分割阈值、提高暗部轮廓补全，或更换更强的飞机分割模型。`,
    );
  }
  const horizontalSliceTarget = Math.max(0.035, quality.target * 0.34);
  const verticalSliceTarget = Math.max(0.025, quality.target * 0.24);
  if (quality.minHorizontalSliceCoverage < horizontalSliceTarget) {
    throw new Error(
      `飞机蒙版横向分段覆盖不足（最低 ${(quality.minHorizontalSliceCoverage * 100).toFixed(1)}%，要求至少 ${(horizontalSliceTarget * 100).toFixed(1)}%），可能只选中前半段或后半段，漏掉机身/尾翼。`,
    );
  }
  if (quality.minVerticalSliceCoverage < verticalSliceTarget) {
    throw new Error(
      `飞机蒙版纵向分段覆盖不足（最低 ${(quality.minVerticalSliceCoverage * 100).toFixed(1)}%，要求至少 ${(verticalSliceTarget * 100).toFixed(1)}%），可能只靠细桥线撑开上下跨度，漏掉机翼或上下轮廓。`,
    );
  }
  if (quality.horizontalWeakRun > 0.18) {
    throw new Error(
      `飞机蒙版横向存在过长空白段（${(quality.horizontalWeakRun * 100).toFixed(1)}%），可能只靠细线桥接跨度，漏掉机身、尾翼或机翼根部。`,
    );
  }
  if (quality.verticalWeakRun > 0.24) {
    throw new Error(
      `飞机蒙版纵向存在过长空白段（${(quality.verticalWeakRun * 100).toFixed(1)}%），可能只靠细线桥接上下跨度，漏掉机翼或上下轮廓。`,
    );
  }
  if (quality.mainComponentRatio < 0.72) {
    throw new Error(
      `飞机蒙版主体连通率过低（${(quality.mainComponentRatio * 100).toFixed(1)}%），可能混入背景碎片或飞机轮廓被切断。请提高分割阈值、降低暗部轮廓补全，或更换更强的分割模型。`,
    );
  }
}

function hysteresisMask(probabilities, width, height, highThreshold, lowThreshold) {
  const selected = new Float32Array(probabilities.length);
  const visited = new Uint8Array(probabilities.length);
  const stack = [];

  for (let index = 0; index < probabilities.length; index += 1) {
    if (probabilities[index] >= highThreshold) {
      selected[index] = 1;
      visited[index] = 1;
      stack.push(index);
    }
  }

  while (stack.length > 0) {
    const index = stack.pop();
    const x = index % width;
    const y = Math.floor(index / width);
    const neighbors = [
      index - 1,
      index + 1,
      index - width,
      index + width,
      index - width - 1,
      index - width + 1,
      index + width - 1,
      index + width + 1,
    ];

    for (const next of neighbors) {
      if (next < 0 || next >= probabilities.length || visited[next]) {
        continue;
      }
      const nx = next % width;
      const ny = Math.floor(next / width);
      if (Math.abs(nx - x) > 1 || Math.abs(ny - y) > 1) {
        continue;
      }
      if (probabilities[next] < lowThreshold) {
        continue;
      }
      visited[next] = 1;
      selected[next] = 1;
      stack.push(next);
    }
  }

  return selected;
}

function featherInsideMask(maskCanvas, radius) {
  const width = maskCanvas.width;
  const height = maskCanvas.height;
  const hardCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
  const hardImage = hardCtx.getImageData(0, 0, width, height);

  const blurred = new OffscreenCanvas(width, height);
  const blurCtx = blurred.getContext("2d", { willReadFrequently: true });
  blurCtx.filter = `blur(${radius}px)`;
  blurCtx.drawImage(maskCanvas, 0, 0);
  const blurredImage = blurCtx.getImageData(0, 0, width, height);

  for (let i = 0; i < hardImage.data.length; i += 4) {
    if (hardImage.data[i] < 128) {
      blurredImage.data[i] = 0;
      blurredImage.data[i + 1] = 0;
      blurredImage.data[i + 2] = 0;
      continue;
    }
    const value = Math.min(hardImage.data[i], blurredImage.data[i]);
    blurredImage.data[i] = value;
    blurredImage.data[i + 1] = value;
    blurredImage.data[i + 2] = value;
  }

  blurCtx.filter = "none";
  blurCtx.putImageData(blurredImage, 0, 0);
  return blurred;
}

function sampleBorderStats(data, width, left, top, right, bottom) {
  const border = Math.max(3, Math.round(Math.min(right - left, bottom - top) * 0.08));
  const values = [];
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      if (x - left > border && right - x > border && y - top > border && bottom - y > border) {
        continue;
      }
      values.push(pixelLuma(data, width, x, y));
    }
  }
  return stats(values);
}

function sampleInnerStats(data, width, left, top, right, bottom) {
  const x1 = Math.round(left + (right - left) * 0.25);
  const x2 = Math.round(left + (right - left) * 0.75);
  const y1 = Math.round(top + (bottom - top) * 0.25);
  const y2 = Math.round(top + (bottom - top) * 0.75);
  const values = [];
  for (let y = y1; y < y2; y += 1) {
    for (let x = x1; x < x2; x += 1) {
      values.push(pixelLuma(data, width, x, y));
    }
  }
  return stats(values);
}

function stats(values) {
  if (values.length === 0) {
    return { luma: 0.5, deviation: 0.08 };
  }
  values.sort((a, b) => a - b);
  const median = values[Math.floor(values.length / 2)];
  const deviations = values.map((value) => Math.abs(value - median)).sort((a, b) => a - b);
  return {
    luma: median,
    deviation: deviations[Math.floor(deviations.length / 2)] || 0.08,
  };
}

function pixelLuma(data, width, x, y) {
  const offset = (y * width + x) * 4;
  return luminance(data[offset] / 255, data[offset + 1] / 255, data[offset + 2] / 255);
}

function keepAircraftComponents(alpha, width, height, boxes) {
  for (const box of boxes) {
    const left = Math.max(0, Math.floor(box[0]));
    const top = Math.max(0, Math.floor(box[1]));
    const right = Math.min(width, Math.ceil(box[2]));
    const bottom = Math.min(height, Math.ceil(box[3]));
    const visited = new Uint8Array(width * height);
    const components = [];

    for (let y = top; y < bottom; y += 1) {
      for (let x = left; x < right; x += 1) {
        const index = y * width + x;
        if (visited[index] || alpha[index] < 0.22) {
          continue;
        }
        const pixels = floodComponent(alpha, visited, width, height, x, y, left, top, right, bottom);
        components.push(componentStats(pixels, width));
      }
    }

    if (components.length === 0) {
      continue;
    }

    components.sort((a, b) => b.area - a.area);
    const main = components[0];
    const boxAreaValue = Math.max(1, (right - left) * (bottom - top));
    const keepComponents = components.filter((component, index) => {
      if (index === 0) {
        return true;
      }
      const areaRatio = component.area / boxAreaValue;
      const nearMain =
        rangesOverlap(component.minX, component.maxX, main.minX, main.maxX, 0.12 * (right - left)) ||
        rangesOverlap(component.minY, component.maxY, main.minY, main.maxY, 0.12 * (bottom - top));
      const plausiblePart = areaRatio >= 0.00035 && component.area >= 12;
      return plausiblePart && nearMain;
    });
    const keep = new Set(keepComponents.flatMap((component) => component.pixels));
    for (let y = top; y < bottom; y += 1) {
      for (let x = left; x < right; x += 1) {
        const index = y * width + x;
        if (alpha[index] >= 0.22 && !keep.has(index)) {
          alpha[index] = 0;
        }
      }
    }
    bridgeNearbyAircraftComponents(alpha, width, height, keepComponents, right - left, bottom - top);
  }
}

function bridgeNearbyAircraftComponents(alpha, width, height, components, boxWidth, boxHeight) {
  if (components.length < 2) {
    return;
  }
  const sorted = [...components].sort((a, b) => b.area - a.area);
  const main = sorted[0];
  const minArea = Math.max(24, Math.round(boxWidth * boxHeight * 0.0025));
  const maxGap = Math.max(4, Math.round(Math.max(boxWidth, boxHeight) * 0.075));

  for (const component of sorted.slice(1)) {
    if (component.area < minArea) {
      continue;
    }
    const horizontalOverlap = rangesOverlap(component.minY, component.maxY, main.minY, main.maxY, 0.08 * boxHeight);
    const verticalOverlap = rangesOverlap(component.minX, component.maxX, main.minX, main.maxX, 0.08 * boxWidth);
    const horizontalGap = rangeGap(component.minX, component.maxX, main.minX, main.maxX);
    const verticalGap = rangeGap(component.minY, component.maxY, main.minY, main.maxY);

    if (horizontalOverlap && horizontalGap <= maxGap) {
      drawBridge(alpha, width, height, Math.round(main.centerX), Math.round(main.centerY), Math.round(component.centerX), Math.round(component.centerY), 3);
    } else if (verticalOverlap && verticalGap <= maxGap) {
      drawBridge(alpha, width, height, Math.round(main.centerX), Math.round(main.centerY), Math.round(component.centerX), Math.round(component.centerY), 3);
    }
  }
}

function keepPrimaryAircraftComponent(alpha, width, height, boxes) {
  if (boxes.length === 0) {
    return;
  }
  const visited = new Uint8Array(width * height);
  const components = [];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const index = y * width + x;
      if (visited[index] || alpha[index] < 0.32) {
        continue;
      }
      const pixels = floodComponent(alpha, visited, width, height, x, y, 0, 0, width, height);
      components.push(componentStats(pixels, width));
    }
  }
  if (components.length <= 1) {
    return;
  }

  const box = unionBox(boxes);
  const boxWidth = Math.max(1, box[2] - box[0]);
  const boxHeight = Math.max(1, box[3] - box[1]);
  const scored = components
    .map((component) => ({
      component,
      score: componentBoxOverlap(component, box) * 4 + component.area / Math.max(1, boxWidth * boxHeight),
    }))
    .sort((a, b) => b.score - a.score);
  const main = scored[0].component;
  const keep = new Set(main.pixels);
  for (const { component } of scored.slice(1)) {
    const nearMain = componentDistance(component, main) <= Math.max(6, Math.min(boxWidth, boxHeight) * 0.08);
    const substantial = component.area >= Math.max(24, Math.round(main.area * 0.015));
    if (nearMain && substantial) {
      for (const pixel of component.pixels) {
        keep.add(pixel);
      }
    }
  }
  for (const component of components) {
    for (const pixel of component.pixels) {
      if (!keep.has(pixel)) {
        alpha[pixel] = 0;
      }
    }
  }
}

function componentBoxOverlap(component, box) {
  const left = Math.max(component.minX, box[0]);
  const top = Math.max(component.minY, box[1]);
  const right = Math.min(component.maxX + 1, box[2]);
  const bottom = Math.min(component.maxY + 1, box[3]);
  if (right <= left || bottom <= top) {
    return 0;
  }
  return ((right - left) * (bottom - top)) / Math.max(1, component.area);
}

function componentDistance(first, second) {
  const dx = Math.max(0, first.minX - second.maxX - 1, second.minX - first.maxX - 1);
  const dy = Math.max(0, first.minY - second.maxY - 1, second.minY - first.maxY - 1);
  return Math.hypot(dx, dy);
}

function drawBridge(alpha, width, height, x1, y1, x2, y2, radius = 2) {
  const steps = Math.max(Math.abs(x2 - x1), Math.abs(y2 - y1), 1);
  for (let step = 0; step <= steps; step += 1) {
    const x = Math.round(x1 + ((x2 - x1) * step) / steps);
    const y = Math.round(y1 + ((y2 - y1) * step) / steps);
    for (let yy = Math.max(0, y - radius); yy < Math.min(height, y + radius + 1); yy += 1) {
      for (let xx = Math.max(0, x - radius); xx < Math.min(width, x + radius + 1); xx += 1) {
        alpha[yy * width + xx] = Math.max(alpha[yy * width + xx], 1);
      }
    }
  }
}

function componentStats(pixels, width) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let sumX = 0;
  let sumY = 0;
  for (const pixel of pixels) {
    const x = pixel % width;
    const y = Math.floor(pixel / width);
    sumX += x;
    sumY += y;
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  }
  return {
    pixels,
    area: pixels.length,
    minX,
    minY,
    maxX,
    maxY,
    centerX: sumX / Math.max(1, pixels.length),
    centerY: sumY / Math.max(1, pixels.length),
  };
}

function rangesOverlap(aMin, aMax, bMin, bMax, tolerance) {
  return aMax + tolerance >= bMin && bMax + tolerance >= aMin;
}

function rangeGap(aMin, aMax, bMin, bMax) {
  if (aMax < bMin) {
    return bMin - aMax - 1;
  }
  if (bMax < aMin) {
    return aMin - bMax - 1;
  }
  return 0;
}

function closeMask(alpha, width, height, boxes, passes = 2) {
  for (let pass = 0; pass < passes; pass += 1) {
    dilateMask(alpha, width, height, boxes);
  }
  for (let pass = 0; pass < passes; pass += 1) {
    erodeMask(alpha, width, height, boxes);
  }
}

function dilateMask(alpha, width, height, boxes) {
  const copy = alpha.slice();
  for (const box of boxes) {
    const left = Math.max(1, Math.floor(box[0]));
    const top = Math.max(1, Math.floor(box[1]));
    const right = Math.min(width - 1, Math.ceil(box[2]));
    const bottom = Math.min(height - 1, Math.ceil(box[3]));
    for (let y = top; y < bottom; y += 1) {
      for (let x = left; x < right; x += 1) {
        const index = y * width + x;
        if (copy[index] >= 0.32) {
          continue;
        }
        const selected =
          copy[index - 1] >= 0.32 ||
          copy[index + 1] >= 0.32 ||
          copy[index - width] >= 0.32 ||
          copy[index + width] >= 0.32;
        if (selected) {
          alpha[index] = 1;
        }
      }
    }
  }
}

function erodeMask(alpha, width, height, boxes) {
  const copy = alpha.slice();
  for (const box of boxes) {
    const left = Math.max(1, Math.floor(box[0]));
    const top = Math.max(1, Math.floor(box[1]));
    const right = Math.min(width - 1, Math.ceil(box[2]));
    const bottom = Math.min(height - 1, Math.ceil(box[3]));
    for (let y = top; y < bottom; y += 1) {
      for (let x = left; x < right; x += 1) {
        const index = y * width + x;
        if (copy[index] < 0.32) {
          continue;
        }
        const selected =
          copy[index - 1] >= 0.32 &&
          copy[index + 1] >= 0.32 &&
          copy[index - width] >= 0.32 &&
          copy[index + width] >= 0.32;
        if (!selected) {
          alpha[index] = 0;
        }
      }
    }
  }
}

function fillMaskHoles(alpha, width, height, boxes) {
  for (const box of boxes) {
    const left = Math.max(0, Math.floor(box[0]));
    const top = Math.max(0, Math.floor(box[1]));
    const right = Math.min(width, Math.ceil(box[2]));
    const bottom = Math.min(height, Math.ceil(box[3]));
    const visited = new Uint8Array(width * height);
    const stack = [];

    for (let x = left; x < right; x += 1) {
      stack.push([x, top], [x, bottom - 1]);
    }
    for (let y = top; y < bottom; y += 1) {
      stack.push([left, y], [right - 1, y]);
    }

    while (stack.length > 0) {
      const [x, y] = stack.pop();
      if (x < left || x >= right || y < top || y >= bottom) {
        continue;
      }
      const index = y * width + x;
      if (visited[index] || alpha[index] >= 0.32) {
        continue;
      }
      visited[index] = 1;
      stack.push([x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]);
    }

    for (let y = top; y < bottom; y += 1) {
      for (let x = left; x < right; x += 1) {
        const index = y * width + x;
        if (!visited[index] && alpha[index] < 0.32) {
          alpha[index] = 1;
        }
      }
    }
  }
}

function floodComponent(alpha, visited, width, height, startX, startY, left, top, right, bottom) {
  const stack = [[startX, startY]];
  const pixels = [];
  visited[startY * width + startX] = 1;

  while (stack.length > 0) {
    const [x, y] = stack.pop();
    const index = y * width + x;
    pixels.push(index);
    const neighbors = [
      [x + 1, y],
      [x - 1, y],
      [x, y + 1],
      [x, y - 1],
    ];

    for (const [nx, ny] of neighbors) {
      if (nx < left || nx >= right || ny < top || ny >= bottom) {
        continue;
      }
      const next = ny * width + nx;
      if (!visited[next] && alpha[next] >= 0.22) {
        visited[next] = 1;
        stack.push([nx, ny]);
      }
    }
  }

  return pixels;
}

function brightenImage(bitmap, maskCanvas, settings) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const imageData = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  const blurCanvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const blurCtx = blurCanvas.getContext("2d", { willReadFrequently: true });
  blurCtx.filter = "blur(7px)";
  blurCtx.drawImage(bitmap, 0, 0);
  const blurData = blurCtx.getImageData(0, 0, bitmap.width, bitmap.height).data;

  const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
  const maskData = maskCtx.getImageData(0, 0, bitmap.width, bitmap.height).data;

  for (let i = 0; i < imageData.data.length; i += 4) {
    const alpha = maskData[i] / 255;
    if (alpha <= 0) {
      continue;
    }

    const r = imageData.data[i] / 255;
    const g = imageData.data[i + 1] / 255;
    const b = imageData.data[i + 2] / 255;
    const luminanceValue = luminance(r, g, b);
    const blurLuma = luminance(
      blurData[i] / 255,
      blurData[i + 1] / 255,
      blurData[i + 2] / 255,
    );
    const localDetail = clamp(luminanceValue - blurLuma, -0.18, 0.18);
    const shadowWeight = Math.max(0, Math.min(1, 1 - luminanceValue)) ** 1.15;
    const desiredLift = settings.shadowLift * (0.35 + settings.strength * 0.45) * shadowWeight;
    const headroom = Math.max(0, settings.maxLuma - luminanceValue);
    const lift = Math.min(desiredLift, headroom);
    const gain = 1 + 0.18 * settings.strength;

    let nr = r * gain + lift * (1 - r);
    let ng = g * gain + lift * (1 - g);
    let nb = b * gain + lift * (1 - b);
    const mean = (nr + ng + nb) / 3;
    const colorProtect = luminanceValue < 0.18 ? 0.55 : 1;
    nr = mean + (nr - mean) * (1 + settings.contrast * colorProtect);
    ng = mean + (ng - mean) * (1 + settings.contrast * colorProtect);
    nb = mean + (nb - mean) * (1 + settings.contrast * colorProtect);
    nr += localDetail * settings.detailBoost * 1.6;
    ng += localDetail * settings.detailBoost * 1.6;
    nb += localDetail * settings.detailBoost * 1.6;

    const adjustedLuma = luminance(nr, ng, nb);
    if (adjustedLuma > settings.maxLuma) {
      const scale = settings.maxLuma / adjustedLuma;
      nr *= scale;
      ng *= scale;
      nb *= scale;
    }

    imageData.data[i] = Math.round(255 * blend(r, clamp(nr, 0, 1), alpha));
    imageData.data[i + 1] = Math.round(255 * blend(g, clamp(ng, 0, 1), alpha));
    imageData.data[i + 2] = Math.round(255 * blend(b, clamp(nb, 0, 1), alpha));
  }

  ctx.putImageData(imageData, 0, 0);
  return canvas;
}

function measureSubjectDetail(bitmap, maskCanvas) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const data = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
  const maskData = maskCtx.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const values = [];

  for (let i = 0; i < data.length; i += 16) {
    if (maskData[i] < 128) {
      continue;
    }
    values.push(luminance(data[i] / 255, data[i + 1] / 255, data[i + 2] / 255));
  }

  if (values.length < 8) {
    return 0;
  }

  const average = values.reduce((sum, value) => sum + value, 0) / values.length;
  const variance =
    values.reduce((sum, value) => sum + (value - average) ** 2, 0) / values.length;
  return Math.sqrt(variance);
}

function renderCurrent() {
  const item = state.images[state.currentIndex];
  previewCtx.clearRect(0, 0, els.previewCanvas.width, els.previewCanvas.height);

  if (!item) {
    els.emptyState.classList.remove("hidden");
    updateQualityPanel(null);
    return;
  }

  els.emptyState.classList.add("hidden");
  updateQualityPanel(item.maskQuality);
  const source = item.resultCanvas || item.bitmap;
  const target = fitInside(source.width, source.height, els.previewCanvas.width, els.previewCanvas.height);

  previewCtx.fillStyle = "#050607";
  previewCtx.fillRect(0, 0, els.previewCanvas.width, els.previewCanvas.height);
  previewCtx.drawImage(source, target.x, target.y, target.width, target.height);

  if (els.showMask.checked && item.maskCanvas) {
    drawMaskOverlay(item.maskCanvas, target);
  }

  if (els.showOutline.checked && item.maskCanvas) {
    drawMaskOutline(item.maskCanvas, target);
  }

  if (els.showBoxes.checked && item.detections?.length) {
    drawBoxes(item.detections, item.maskDetections || [], target, item.bitmap.width, item.bitmap.height);
  }
}

function updateQualityPanel(quality) {
  if (!quality) {
    els.qualityModelSize.textContent = state.session ? `${state.modelSize || DEFAULT_MODEL_SIZE}` : "-";
    els.qualityCoverage.textContent = "-";
    els.qualityImageCoverage.textContent = "-";
    els.qualityBoxImageCoverage.textContent = "-";
    els.qualityImageBoxRatio.textContent = "-";
    setQualityValueState(els.qualityImageBoxRatio);
    els.qualityTarget.textContent = "-";
    els.qualitySpan.textContent = "-";
    els.qualityTips.textContent = "-";
    els.qualitySlices.textContent = "-";
    els.qualityConnected.textContent = "-";
    return;
  }
  els.qualityModelSize.textContent = `${quality.modelSize}`;
  els.qualityCoverage.textContent = `${(quality.coverage * 100).toFixed(1)}%`;
  els.qualityImageCoverage.textContent = `${(quality.imageCoverage * 100).toFixed(2)}%`;
  els.qualityBoxImageCoverage.textContent = `${(quality.boxImageCoverage * 100).toFixed(2)}%`;
  const imageBoxRatio = imageToBoxCoverageRatio(quality);
  els.qualityImageBoxRatio.textContent = Number.isFinite(imageBoxRatio) ? `${imageBoxRatio.toFixed(2)}x` : "-";
  setQualityValueState(
    els.qualityImageBoxRatio,
    Number.isFinite(imageBoxRatio) && imageBoxRatio > 3
      ? "danger"
      : Number.isFinite(imageBoxRatio) && imageBoxRatio > 2
        ? "warning"
        : "",
  );
  els.qualityTarget.textContent = `${(quality.target * 100).toFixed(1)}%`;
  els.qualitySpan.textContent = `${(quality.widthSpan * 100).toFixed(1)}% / ${(quality.heightSpan * 100).toFixed(1)}%`;
  els.qualityTips.textContent = [
    `L${(quality.leftTipCoverage * 100).toFixed(1)}%`,
    `R${(quality.rightTipCoverage * 100).toFixed(1)}%`,
    `T${(quality.topTipCoverage * 100).toFixed(1)}%`,
    `B${(quality.bottomTipCoverage * 100).toFixed(1)}%`,
  ].join(" / ");
  els.qualitySlices.textContent = `H${(quality.minHorizontalSliceCoverage * 100).toFixed(1)}% / V${(quality.minVerticalSliceCoverage * 100).toFixed(1)}% / 空段H${(quality.horizontalWeakRun * 100).toFixed(1)}%`;
  els.qualityConnected.textContent = `${(quality.mainComponentRatio * 100).toFixed(1)}%`;
}

function drawMaskOverlay(maskCanvas, target) {
  const overlay = document.createElement("canvas");
  overlay.width = els.previewCanvas.width;
  overlay.height = els.previewCanvas.height;
  const overlayCtx = overlay.getContext("2d");
  overlayCtx.drawImage(maskCanvas, target.x, target.y, target.width, target.height);
  overlayCtx.globalCompositeOperation = "source-in";
  overlayCtx.fillStyle = "#28c7b7";
  overlayCtx.fillRect(target.x, target.y, target.width, target.height);

  previewCtx.save();
  previewCtx.globalAlpha = 0.42;
  previewCtx.drawImage(overlay, 0, 0);
  previewCtx.restore();
}

function drawMaskOutline(maskCanvas, target) {
  const scaled = document.createElement("canvas");
  scaled.width = els.previewCanvas.width;
  scaled.height = els.previewCanvas.height;
  const scaledCtx = scaled.getContext("2d", { willReadFrequently: true });
  scaledCtx.drawImage(maskCanvas, target.x, target.y, target.width, target.height);
  const mask = scaledCtx.getImageData(0, 0, scaled.width, scaled.height);
  const outline = scaledCtx.createImageData(scaled.width, scaled.height);
  const width = scaled.width;
  const height = scaled.height;

  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const index = y * width + x;
      const offset = index * 4;
      if (mask.data[offset] < 128) {
        continue;
      }
      const edge =
        mask.data[offset - 4] < 128 ||
        mask.data[offset + 4] < 128 ||
        mask.data[offset - width * 4] < 128 ||
        mask.data[offset + width * 4] < 128;
      if (!edge) {
        continue;
      }

      paintOutlinePixel(outline.data, width, height, x, y, 0, 0, 0, 190);
      paintOutlinePixel(outline.data, width, height, x + 1, y, 0, 0, 0, 150);
      paintOutlinePixel(outline.data, width, height, x, y + 1, 0, 0, 0, 150);
      paintOutlinePixel(outline.data, width, height, x, y, 116, 240, 216, 255);
    }
  }

  scaledCtx.putImageData(outline, 0, 0);
  previewCtx.drawImage(scaled, 0, 0);
}

function paintOutlinePixel(data, width, height, x, y, r, g, b, a) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return;
  }
  const offset = (y * width + x) * 4;
  data[offset] = r;
  data[offset + 1] = g;
  data[offset + 2] = b;
  data[offset + 3] = Math.max(data[offset + 3], a);
}

function drawBoxes(detections, maskDetections, target, sourceWidth, sourceHeight) {
  previewCtx.save();
  previewCtx.lineWidth = 2;
  previewCtx.fillStyle = "rgba(16, 18, 20, 0.72)";
  previewCtx.font = "13px Segoe UI, sans-serif";
  const activeBoxes = new Set(maskDetections.map((detection) => detection.box.join(",")));

  for (const detection of detections) {
    const [x1, y1, x2, y2] = detection.box;
    const active = activeBoxes.has(detection.box.join(","));
    const x = target.x + (x1 / sourceWidth) * target.width;
    const y = target.y + (y1 / sourceHeight) * target.height;
    const w = ((x2 - x1) / sourceWidth) * target.width;
    const h = ((y2 - y1) / sourceHeight) * target.height;
    previewCtx.strokeStyle = active ? "#74f0d8" : "rgba(241, 184, 75, 0.72)";
    previewCtx.setLineDash(active ? [] : [7, 5]);
    previewCtx.strokeRect(x, y, w, h);

    const label = `${active ? "brighten" : "detect"} ${(detection.score * 100).toFixed(0)}%`;
    const textWidth = previewCtx.measureText(label).width + 12;
    previewCtx.fillRect(x, Math.max(target.y, y - 24), textWidth, 22);
    previewCtx.fillStyle = "#f2f4f3";
    previewCtx.fillText(label, x + 6, Math.max(target.y + 16, y - 8));
    previewCtx.fillStyle = "rgba(16, 18, 20, 0.72)";
  }

  previewCtx.restore();
}

async function reprocessCurrentIfReady() {
  const item = state.images[state.currentIndex];
  if (!item?.resultCanvas || state.busy) {
    renderCurrent();
    return;
  }
  await processCurrent();
}

function rebrightenCurrentIfReady() {
  const item = state.images[state.currentIndex];
  if (!item?.bitmap || !item?.maskCanvas || state.busy) {
    renderCurrent();
    return;
  }
  item.resultCanvas = brightenImage(item.bitmap, item.maskCanvas, {
    strength: Number(els.strength.value),
    shadowLift: Number(els.shadowLift.value),
    maxLuma: Number(els.maxLuma.value),
    detailBoost: Number(els.detailBoost.value),
    contrast: Number(els.contrast.value),
  });
  renderCurrent();
  updateButtons();
}

function renderThumbs() {
  els.thumbStrip.innerHTML = "";
  for (const [index, item] of state.images.entries()) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `thumb ${index === state.currentIndex ? "active" : ""} ${item.status}`;
    button.addEventListener("click", () => {
      state.currentIndex = index;
      renderThumbs();
      renderCurrent();
      updateButtons();
    });

    const image = document.createElement("img");
    image.src = item.url;
    image.alt = item.file.name;

    const label = document.createElement("span");
    label.textContent = thumbLabel(item);

    button.append(image, label);
    els.thumbStrip.append(button);
  }
}

function thumbLabel(item) {
  if (item.status === "done") {
    return `${item.file.name} · 完成`;
  }
  if (item.status === "error") {
    return `${item.file.name} · 失败`;
  }
  if (item.status === "processing") {
    return `${item.file.name} · 处理中`;
  }
  return item.file.name;
}

function fitInside(sourceWidth, sourceHeight, maxWidth, maxHeight) {
  const scale = Math.min(maxWidth / sourceWidth, maxHeight / sourceHeight);
  const width = Math.round(sourceWidth * scale);
  const height = Math.round(sourceHeight * scale);
  return {
    x: Math.round((maxWidth - width) / 2),
    y: Math.round((maxHeight - height) / 2),
    width,
    height,
  };
}

function downloadCurrent() {
  const item = state.images[state.currentIndex];
  if (!item?.resultCanvas) {
    return;
  }

  item.resultCanvas.convertToBlob({ type: "image/png" }).then((blob) => {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stem = item.file.name.replace(/\.[^.]+$/, "");
    link.href = url;
    link.download = `${stem}_bright.png`;
    link.click();
    URL.revokeObjectURL(url);
  });
}

function downloadMask() {
  const item = state.images[state.currentIndex];
  if (!item?.maskCanvas) {
    return;
  }

  item.maskCanvas.convertToBlob({ type: "image/png" }).then((blob) => {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stem = item.file.name.replace(/\.[^.]+$/, "");
    link.href = url;
    link.download = `${stem}_plane_mask.png`;
    link.click();
    URL.revokeObjectURL(url);
  });
}

function downloadProof() {
  const item = state.images[state.currentIndex];
  if (!item?.maskCanvas) {
    return;
  }

  const proof = makeProofCanvas(item);
  proof.convertToBlob({ type: "image/png" }).then((blob) => {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stem = item.file.name.replace(/\.[^.]+$/, "");
    link.href = url;
    link.download = `${stem}_plane_proof.png`;
    link.click();
    URL.revokeObjectURL(url);
  });
}

function downloadQualityReport() {
  if (state.images.length === 0) {
    return;
  }

  const rows = [
    [
      "file",
      "status",
      "result",
      "image_coverage_percent",
      "box_image_coverage_percent",
      "image_to_box_coverage_ratio",
      "coverage_percent",
      "target_percent",
      "width_span_percent",
      "height_span_percent",
      "left_tip_percent",
      "right_tip_percent",
      "top_tip_percent",
      "bottom_tip_percent",
      "horizontal_slice_percent",
      "vertical_slice_percent",
      "horizontal_weak_run_percent",
      "vertical_weak_run_percent",
      "main_component_percent",
      "model_size",
      "error",
    ],
  ];
  for (const item of state.images) {
    const quality = item.maskQuality;
    const stem = item.file.name.replace(/\.[^.]+$/, "");
    rows.push([
      item.file.name,
      item.status || "",
      item.resultCanvas ? `${stem}_bright.png` : "",
      formatCsvPercent(quality?.imageCoverage),
      formatCsvPercent(quality?.boxImageCoverage),
      formatCsvRatio(imageToBoxCoverageRatio(quality)),
      formatCsvPercent(quality?.coverage),
      formatCsvPercent(quality?.target),
      formatCsvPercent(quality?.widthSpan),
      formatCsvPercent(quality?.heightSpan),
      formatCsvPercent(quality?.leftTipCoverage),
      formatCsvPercent(quality?.rightTipCoverage),
      formatCsvPercent(quality?.topTipCoverage),
      formatCsvPercent(quality?.bottomTipCoverage),
      formatCsvPercent(quality?.minHorizontalSliceCoverage),
      formatCsvPercent(quality?.minVerticalSliceCoverage),
      formatCsvPercent(quality?.horizontalWeakRun),
      formatCsvPercent(quality?.verticalWeakRun),
      formatCsvPercent(quality?.mainComponentRatio),
      quality?.modelSize || state.modelSize || "",
      item.error || "",
    ]);
  }

  const csv = rows.map((row) => row.map(escapeCsvCell).join(",")).join("\r\n");
  const blob = new Blob([`\uFEFF${csv}\r\n`], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "plane_quality_report.csv";
  link.click();
  URL.revokeObjectURL(url);
}

function escapeCsvCell(value) {
  const text = String(value ?? "");
  if (!/[",\r\n]/.test(text)) {
    return text;
  }
  return `"${text.replace(/"/g, '""')}"`;
}

function makeProofCanvas(item) {
  const canvas = new OffscreenCanvas(item.bitmap.width, item.bitmap.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(item.bitmap, 0, 0);

  const overlay = new OffscreenCanvas(item.bitmap.width, item.bitmap.height);
  const overlayCtx = overlay.getContext("2d");
  overlayCtx.drawImage(item.maskCanvas, 0, 0);
  overlayCtx.globalCompositeOperation = "source-in";
  overlayCtx.fillStyle = "#28c7b7";
  overlayCtx.fillRect(0, 0, overlay.width, overlay.height);

  ctx.save();
  ctx.globalAlpha = 0.38;
  ctx.drawImage(overlay, 0, 0);
  ctx.restore();

  const outline = makeOutlineCanvas(item.maskCanvas);
  ctx.drawImage(outline, 0, 0);
  return canvas;
}

function makeOutlineCanvas(maskCanvas) {
  const width = maskCanvas.width;
  const height = maskCanvas.height;
  const source = new OffscreenCanvas(width, height);
  const sourceCtx = source.getContext("2d", { willReadFrequently: true });
  sourceCtx.drawImage(maskCanvas, 0, 0);
  const mask = sourceCtx.getImageData(0, 0, width, height);
  const outline = sourceCtx.createImageData(width, height);

  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const offset = (y * width + x) * 4;
      if (mask.data[offset] < 128) {
        continue;
      }
      const edge =
        mask.data[offset - 4] < 128 ||
        mask.data[offset + 4] < 128 ||
        mask.data[offset - width * 4] < 128 ||
        mask.data[offset + width * 4] < 128;
      if (!edge) {
        continue;
      }
      paintOutlinePixel(outline.data, width, height, x - 1, y, 0, 0, 0, 190);
      paintOutlinePixel(outline.data, width, height, x + 1, y, 0, 0, 0, 190);
      paintOutlinePixel(outline.data, width, height, x, y - 1, 0, 0, 0, 190);
      paintOutlinePixel(outline.data, width, height, x, y + 1, 0, 0, 0, 190);
      paintOutlinePixel(outline.data, width, height, x, y, 116, 240, 216, 255);
    }
  }

  sourceCtx.putImageData(outline, 0, 0);
  return source;
}

function loadAiSettings() {
  const saved = safeJsonParse(localStorage.getItem("planeBrightenerAiSettings"));
  const sessionKey = sessionStorage.getItem("planeBrightenerAiKey") || "";
  const sessionHeaders = sessionStorage.getItem("planeBrightenerAiHeaders") || "";
  if (saved?.endpoint) {
    els.aiEndpoint.value = saved.endpoint;
  }
  if (saved?.model) {
    els.aiModel.value = saved.model;
  }
  if (saved?.prompt) {
    els.aiPrompt.value = saved.prompt;
  }
  if (typeof saved?.structuredOutput === "boolean") {
    els.aiStructuredOutput.checked = saved.structuredOutput;
  }
  if (saved?.authMode === "custom" || saved?.authMode === "bearer") {
    els.aiAuthMode.value = saved.authMode;
  }
  els.aiApiKey.value = sessionKey;
  els.aiExtraHeaders.value = sessionHeaders;
}

function saveAiSettings() {
  localStorage.setItem(
    "planeBrightenerAiSettings",
    JSON.stringify({
      endpoint: els.aiEndpoint.value.trim(),
      model: els.aiModel.value.trim(),
      prompt: els.aiPrompt.value,
      structuredOutput: els.aiStructuredOutput.checked,
      authMode: els.aiAuthMode.value,
    }),
  );
  sessionStorage.setItem("planeBrightenerAiKey", els.aiApiKey.value.trim());
  sessionStorage.setItem("planeBrightenerAiHeaders", els.aiExtraHeaders.value);
  setAiStatus("AI 设置已保存。API Key 只保存在当前浏览器会话。", "ready");
}

function readAiAuthConfig() {
  const apiKey = els.aiApiKey.value.trim();
  const authMode = "bearer";
  if (els.aiAuthMode) {
    els.aiAuthMode.value = "bearer";
  }
  const extraHeaders = parseAiExtraHeaders(els.aiExtraHeaders.value, apiKey);
  return { apiKey, authMode, extraHeaders };
}

function persistAiSessionAuth(authConfig) {
  sessionStorage.setItem("planeBrightenerAiKey", authConfig.apiKey);
  sessionStorage.setItem("planeBrightenerAiHeaders", els.aiExtraHeaders.value);
}

function summarizeAiAuthForExport() {
  const authMode = els.aiAuthMode.value === "custom" ? "custom" : "bearer";
  const parsed = safeJsonParse(els.aiExtraHeaders.value.trim());
  const extraHeaderNames =
    parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? Object.keys(parsed)
          .map((name) => String(name).trim())
          .filter(Boolean)
      : [];
  return {
    authMode,
    extraHeaderNames,
  };
}

function parseAiExtraHeaders(value, apiKey) {
  const text = value.trim();
  if (!text) {
    return {};
  }
  const parsed = safeJsonParse(text);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("额外请求头必须是 JSON 对象，例如 {\"x-api-key\":\"${API_KEY}\"}。");
  }
  const blocked = new Set(["host", "content-length", "connection", "transfer-encoding"]);
  const headers = {};
  for (const [name, rawValue] of Object.entries(parsed)) {
    const headerName = String(name).trim();
    if (!headerName || blocked.has(headerName.toLowerCase())) {
      throw new Error(`不允许设置请求头：${headerName || "(空)"}`);
    }
    if (rawValue === null || rawValue === undefined || rawValue === "") {
      continue;
    }
    headers[headerName] = String(rawValue).replaceAll("${API_KEY}", apiKey);
  }
  return headers;
}

async function testAiConnection() {
  const endpoint = normalizeAiEndpoint(els.aiEndpoint.value.trim());
  els.aiEndpoint.value = endpoint;
  const model = els.aiModel.value.trim();
  let authConfig = null;
  try {
    authConfig = readAiAuthConfig();
  } catch (error) {
    setAiStatus(error.message || String(error), "error");
    return;
  }
  if (!endpoint || !model || (authConfig.authMode === "bearer" && !authConfig.apiKey)) {
    setAiStatus("请先填写 API 地址、模型和 API Key。", "error");
    return;
  }

  state.aiBusy = true;
  updateButtons();
  persistAiSessionAuth(authConfig);
  setAiStatus("正在测试 AI 连接...", "");
  els.aiOutput.textContent = "连接测试中...";
  startAiProcess("connection", "正在测试 API 连通性。");
  appendAiTrace(
    "connection",
    "开始测试 AI 连接",
    `endpoint=${endpoint}\nmodel=${model}\nauthMode=${authConfig.authMode}`,
  );

  try {
    const requestBody = buildTextAiRequest(
      endpoint,
      model,
      "请只回复：AI 连接正常。不要输出其它内容。",
    );
    setAiProcessStage("request", "正在把测试请求发给本地代理。");
    const response = await postAiAnalyze({ endpoint, ...authConfig, requestBody });
    setAiProcessStage("response", "本地代理已转发，请求正在等待 AI 返回。");
    const payload = await response.json();
    appendAiTrace(
      "connection",
      "本地代理已返回连接测试响应",
      `http=${response.status}\nproxyOk=${Boolean(payload.ok)}`,
    );
    state.aiRawResponse = buildAiRawResponseSnapshot({
      endpoint,
      model,
      responseStatus: response.status,
      proxyPayload: payload,
      extractedText: extractAiText(payload.data),
      requestKind: "connection-test",
    });
    if (!response.ok || !payload.ok) {
      throw new Error(payload.error || `AI 请求失败：HTTP ${response.status}`);
    }
    const text = extractAiText(payload.data);
    els.aiOutput.textContent = text || "AI 已响应，但没有返回文本。";
    appendAiTrace("connection", "AI 连接测试通过", `textLength=${text.length}`);
    finishAiProcess("连接测试完成。");
    const kind = getAiEndpointKind(endpoint);
    setAiStatus(
      !supportsAiImageInput(endpoint)
        ? "DeepSeek 文本连接已通过。但它不能接收图片，不能用于飞机轮廓识别。"
        : kind === "anthropic"
          ? "AI 文本连接已通过。注意：这个接口还需要模型支持图片，才能识别飞机轮廓。"
        : "AI 连接测试通过。现在可以处理照片后分析轮廓。",
      "ready",
    );
  } catch (error) {
    els.aiOutput.textContent = error.message || String(error);
    appendAiTrace("connection", "AI 连接测试失败", error.message || String(error));
    failAiProcess(error.message || String(error));
    setAiStatus(`${buildAiFailureMessage(endpoint, "连接测试失败")} ${shortErrorMessage(error)}`, "error");
  } finally {
    state.aiBusy = false;
    updateButtons();
  }
}

async function analyzeCurrentWithAi() {
  const item = state.images[state.currentIndex];
  if (!item?.maskCanvas) {
    setAiStatus("请先处理当前照片，生成检查图后再分析。", "error");
    return;
  }
  const endpoint = normalizeAiEndpoint(els.aiEndpoint.value.trim());
  els.aiEndpoint.value = endpoint;
  const model = els.aiModel.value.trim();
  let authConfig = null;
  try {
    authConfig = readAiAuthConfig();
  } catch (error) {
    setAiStatus(error.message || String(error), "error");
    return;
  }
  if (!endpoint || !model || (authConfig.authMode === "bearer" && !authConfig.apiKey)) {
    setAiStatus("请填写 API 地址、模型和 API Key。", "error");
    return;
  }
  if (!supportsAiImageInput(endpoint)) {
    setAiStatus(buildImageUnsupportedMessage(endpoint), "error");
    return;
  }

  state.aiBusy = true;
  updateButtons();
  setAiStatus("正在生成检查图并提交给视觉 AI...", "");
  els.aiOutput.textContent = "分析中...";
  startAiProcess("analysis", `准备分析：${item.file.name}`);
  persistAiSessionAuth(authConfig);
  appendAiTrace(
    "analysis",
    "开始 AI 分析当前轮廓",
    `file=${item.file.name}\nendpoint=${endpoint}\nmodel=${model}`,
  );

  try {
    setAiProcessStage("prepare", "正在生成轻量原图和当前蒙版。");
    const images = await buildAiAnalysisImages(item);
    appendAiTrace("analysis", "已生成 AI 分析图片", `imageCount=${images.length}`);
    const prompt = buildAiAnalysisPrompt(item, images);
    const requestBody = buildVisionAiRequest(endpoint, model, prompt, images, { structuredOutput: els.aiStructuredOutput.checked });
    setAiStatus("正在等待 AI 分析飞机轮廓...", "");
    setAiProcessStage("request", `已准备 ${images.length} 张图，正在提交视觉 AI。`);
    const response = await postAiAnalyze({ endpoint, ...authConfig, requestBody });
    setAiProcessStage("response", "已收到 HTTP 响应，正在读取 AI 返回内容。");
    const payload = await response.json();
    appendAiTrace(
      "analysis",
      "本地代理已返回轮廓分析响应",
      `http=${response.status}\nproxyOk=${Boolean(payload.ok)}`,
    );
    item.aiRawResponse = buildAiRawResponseSnapshot({
      endpoint,
      model,
      responseStatus: response.status,
      proxyPayload: payload,
      extractedText: extractAiText(payload.data),
      requestKind: "outline-analysis",
    });
    if (!response.ok || !payload.ok) {
      throw new Error(payload.error || `AI 请求失败：HTTP ${response.status}`);
    }
    const text = extractAiText(payload.data);
    appendAiTrace("analysis", "已提取 AI 分析文本", `textLength=${text.length}`);
    setAiProcessStage("parse", "正在从 AI 响应里解析飞机轮廓或黑白 mask。");
    const analysisText = text || "AI 没有返回可读文本，请检查模型或接口格式。";
    let parsed = { aiOutline: null, maskCanvas: null, source: "unparsed" };
    try {
      parsed = await parseAiMaskFromResponsePayload(payload.data, analysisText, item.bitmap);
    } catch (parseError) {
      parsed = {
        aiOutline: null,
        maskCanvas: null,
        source: `parse-error: ${parseError.message || parseError}`,
      };
    }
    const aiOutline = parsed.aiOutline;
    appendAiTrace(
      "analysis",
      "AI 分析解析完成",
      `source=${parsed.source}\nhasOutline=${Boolean(aiOutline)}\nhasMaskCanvas=${Boolean(parsed.maskCanvas)}`,
    );
    item.aiAnalysis = {
      createdAt: new Date().toISOString(),
      endpoint,
      model,
      prompt,
      text: analysisText,
      outline: aiOutline ? outlineSnapshot(aiOutline) : null,
      parsedSource: parsed.source,
      hasMaskCanvas: Boolean(parsed.maskCanvas),
      quality: item.maskQuality ? qualitySnapshot(item.maskQuality) : null,
    };
    els.aiOutput.textContent = analysisText;
    if (aiOutline || parsed.maskCanvas) {
      finishAiProcess("分析完成，已解析到可应用轮廓/mask，等待你确认应用。");
      setAiStatus("AI 分析完成，并检测到可应用的飞机轮廓/mask。需要直接应用时点“AI 识别并应用轮廓”。", "ready");
    } else {
      finishAiProcess("分析完成，但没有解析到可应用的轮廓/mask。");
      setAiStatus("AI 分析完成，但没有解析到可应用的 PLANE_MASK_JSON、segmentation 或 mask。", "ready");
    }
  } catch (error) {
    els.aiOutput.textContent = error.message || String(error);
    appendAiTrace("analysis", "AI 分析失败", error.message || String(error));
    failAiProcess(error.message || String(error));
    setAiStatus(`${buildAiFailureMessage(endpoint, "AI 分析失败")} ${shortErrorMessage(error)}`, "error");
  } finally {
    state.aiBusy = false;
    updateButtons();
  }
}

async function applyCurrentOutlineWithAi() {
  const item = state.images[state.currentIndex];
  if (!item?.bitmap) {
    setAiStatus("请先选择一张照片。", "error");
    return;
  }
  if (!item.maskCanvas || !item.resultCanvas) {
    setAiStatus("请先点击“处理当前照片”，生成飞机蒙版后再使用 AI 识别。", "error");
    return;
  }
  const endpoint = normalizeAiEndpoint(els.aiEndpoint.value.trim());
  els.aiEndpoint.value = endpoint;
  const model = els.aiModel.value.trim();
  let authConfig = null;
  try {
    authConfig = readAiAuthConfig();
  } catch (error) {
    setAiStatus(error.message || String(error), "error");
    return;
  }
  if (!endpoint || !model || (authConfig.authMode === "bearer" && !authConfig.apiKey)) {
    setAiStatus("请填写 API 地址、模型和 API Key。", "error");
    return;
  }
  if (!supportsAiImageInput(endpoint)) {
    setAiStatus(buildImageUnsupportedMessage(endpoint), "error");
    return;
  }

  state.aiBusy = true;
  updateButtons();
  setAiStatus("正在让视觉 AI 直接识别飞机完整轮廓...", "");
  els.aiOutput.textContent = "AI 正在生成可执行轮廓 JSON...";
  startAiProcess("apply", `准备直接应用：${item.file.name}`);
  persistAiSessionAuth(authConfig);
  appendAiTrace(
    "apply",
    "开始 AI 识别并应用完整轮廓",
    `file=${item.file.name}\nendpoint=${endpoint}\nmodel=${model}`,
  );

  try {
    setAiProcessStage("prepare", "正在生成用于直接识别的检查图。");
    const images = await buildAiAnalysisImages(item);
    appendAiTrace("apply", "已生成 AI 识别输入图片", `imageCount=${images.length}`);
    const prompt = buildAiMaskPrompt(item, images);
    const requestBody = buildVisionAiRequest(endpoint, model, prompt, images, { structuredOutput: els.aiStructuredOutput.checked });
    setAiProcessStage("request", "已提交直接识别请求。");
    const response = await postAiAnalyze({ endpoint, ...authConfig, requestBody });
    setAiProcessStage("response", "正在读取 AI 的轮廓响应。");
    const payload = await response.json();
    appendAiTrace(
      "apply",
      "本地代理已返回可应用轮廓响应",
      `http=${response.status}\nproxyOk=${Boolean(payload.ok)}`,
    );
    item.aiRawResponse = buildAiRawResponseSnapshot({
      endpoint,
      model,
      responseStatus: response.status,
      proxyPayload: payload,
      extractedText: extractAiText(payload.data),
      requestKind: "mask-application",
    });
    if (!response.ok || !payload.ok) {
      throw new Error(payload.error || `AI 请求失败：HTTP ${response.status}`);
    }

    const text = extractAiText(payload.data);
    setAiProcessStage("parse", "正在解析 AI 返回的飞机轮廓或 mask。");
    const parsed = await parseAiMaskFromResponsePayload(payload.data, text, item.bitmap);
    appendAiTrace(
      "apply",
      "AI 返回结果已解析",
      `source=${parsed.source}\nhasOutline=${Boolean(parsed.aiOutline)}\nhasMaskCanvas=${Boolean(parsed.maskCanvas)}`,
    );
    if (!parsed.aiOutline && !parsed.maskCanvas) {
      throw new Error("AI 没有返回可应用的 PLANE_MASK_JSON、segmentation 或 mask_data_url。请换更强的视觉模型，或要求它输出飞机轮廓/黑白 mask。");
    }

    setAiProcessStage("quality", "正在执行严格蒙版质量检查。");
    applyParsedAiMaskToItem(item, parsed);
    setAiProcessStage("apply", "轮廓已通过质量检查，正在应用到当前照片。");
    appendAiTrace(
      "apply",
      "AI 轮廓通过严格质量检查并已应用",
      `imageCoverage=${formatPercent(item.maskQuality.imageCoverage)}\nsource=${parsed.source}`,
    );
    item.aiAnalysis = {
      createdAt: new Date().toISOString(),
      endpoint,
      model,
      prompt,
      text: parsed.text || text,
      outline: parsed.aiOutline ? outlineSnapshot(parsed.aiOutline) : null,
      quality: item.maskQuality ? qualitySnapshot(item.maskQuality) : null,
    };
    els.aiOutput.textContent = [
      parsed.text || text || "AI 已返回可应用的飞机 mask。",
      "",
      formatAppliedAiMaskSummary(item, parsed),
    ].join("\n");
    finishAiProcess("直接应用完成，只亮飞机轮廓内部。");
    setAiStatus("已用 AI 返回结果重建飞机蒙版，并只对轮廓内部重新增亮。请检查青色描边。", "ready");
    renderCurrent();
    renderThumbs();
  } catch (error) {
    els.aiOutput.textContent = error.message || String(error);
    appendAiTrace("apply", "AI 轮廓应用失败", error.message || String(error));
    failAiProcess(error.message || String(error));
    setAiStatus(`${buildAiFailureMessage(endpoint, "AI 轮廓应用失败")} ${shortErrorMessage(error)}`, "error");
  } finally {
    state.aiBusy = false;
    updateButtons();
  }
}

async function applyPastedAiResult() {
  const item = state.images[state.currentIndex];
  if (!item?.bitmap) {
    setAiStatus("请先选择一张照片，再应用粘贴的 AI 结果。", "error");
    return;
  }
  const pasted = els.aiPasteResult.value.trim();
  if (!pasted) {
    setAiStatus("请先粘贴 AI 返回的 PLANE_MASK_JSON、segmentation 或完整响应 JSON。", "error");
    return;
  }

  try {
    state.aiBusy = true;
    updateButtons();
    setAiStatus("正在解析粘贴的 AI 返回结果...", "");
    startAiProcess("paste", "正在处理粘贴的 AI 结果。");
    appendAiTrace("paste", "开始解析粘贴的 AI 返回结果", `textLength=${pasted.length}`);
    setAiProcessStage("parse", "正在提取飞机轮廓或黑白 mask。");
    const parsed = await parseAiMaskFromPastedResult(pasted, item.bitmap);
    appendAiTrace(
      "paste",
      "粘贴结果已解析",
      `source=${parsed.source}\nhasOutline=${Boolean(parsed.aiOutline)}\nhasMaskCanvas=${Boolean(parsed.maskCanvas)}`,
    );
    if (!parsed.aiOutline && !parsed.maskCanvas) {
      throw new Error(
        "没有从粘贴内容中解析到可应用的飞机轮廓或黑白 mask。支持 PLANE_MASK_JSON、outline/polygon/contours、COCO segmentation、mask_data_url，或包含这些内容的完整 AI 响应 JSON。",
      );
    }

    setAiProcessStage("quality", "正在执行严格蒙版质量检查。");
    applyParsedAiMaskToItem(item, parsed);
    appendAiTrace(
      "paste",
      "粘贴结果通过严格质量检查并已应用",
      `imageCoverage=${formatPercent(item.maskQuality.imageCoverage)}\nsource=${parsed.source}`,
    );
    item.aiAnalysis = {
      createdAt: new Date().toISOString(),
      endpoint: "manual-paste",
      model: "external-ai",
      prompt: "manual pasted AI result",
      text: parsed.text,
      outline: parsed.aiOutline ? outlineSnapshot(parsed.aiOutline) : null,
      quality: item.maskQuality ? qualitySnapshot(item.maskQuality) : null,
    };
    els.aiOutput.textContent = [
      "已应用粘贴的 AI 结果。",
      `解析来源：${parsed.source}`,
      formatAppliedAiMaskSummary(item, parsed),
    ].join("\n");
    finishAiProcess("粘贴结果已应用，只增亮飞机轮廓内部。");
    setAiStatus("已把粘贴的 AI 结果转成飞机蒙版，并只增亮轮廓内部。", "ready");
    renderCurrent();
    renderThumbs();
  } catch (error) {
    els.aiOutput.textContent = error.message || String(error);
    appendAiTrace("paste", "粘贴结果应用失败", error.message || String(error));
    failAiProcess(error.message || String(error));
    setAiStatus("粘贴结果无法应用。请检查 AI 是否返回了飞机轮廓坐标、segmentation 或黑白 mask。", "error");
  } finally {
    state.aiBusy = false;
    updateButtons();
  }
}

function buildTextAiRequest(endpoint, model, prompt) {
  const kind = getAiEndpointKind(endpoint);
  if (kind === "anthropic") {
    return {
      model,
      max_tokens: 128,
      messages: [{ role: "user", content: prompt }],
      temperature: 0,
    };
  }
  if (kind === "chat") {
    return {
      model,
      messages: [{ role: "user", content: prompt }],
      temperature: 0,
    };
  }
  return {
    model,
    input: [{ role: "user", content: [{ type: "input_text", text: prompt }] }],
    temperature: 0,
  };
}

async function postAiAnalyze(payload) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), AI_REQUEST_TIMEOUT_MS);
  try {
    return await fetch("/api/ai-analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") {
      throw new Error("AI 请求超时。请稍后重试，或换更快的视觉模型。");
    }
    throw error;
  } finally {
    window.clearTimeout(timeout);
  }
}

function getAiEndpointKind(endpoint) {
  const value = String(endpoint || "").toLowerCase();
  if (value.includes("/anthropic") || value.includes("/v1/messages")) {
    return "anthropic";
  }
  if (value.includes("/chat/completions")) {
    return "chat";
  }
  return "responses";
}

function normalizeAiEndpoint(endpoint) {
  const value = String(endpoint || "").trim().replace(/\/+$/, "");
  const lower = value.toLowerCase();
  if (lower === "https://api.deepseek.com" || lower === "https://api.deepseek.com/v1") {
    return `${value}/chat/completions`;
  }
  if (lower === "https://api.openai.com/v1") {
    return `${value}/responses`;
  }
  return value;
}

function supportsAiImageInput(endpoint) {
  const value = String(endpoint || "").toLowerCase();
  return !value.includes("api.deepseek.com");
}

function buildImageUnsupportedMessage(endpoint) {
  if (String(endpoint || "").toLowerCase().includes("api.deepseek.com")) {
    return "DeepSeek 官方 API 可以测试文本连接，但不能接收图片，所以不能识别飞机轮廓。请换成支持视觉输入的 API 和模型。";
  }
  return "当前 API 地址不支持图片输入，请换用视觉模型接口。";
}

function updateAiProviderUi() {
  const endpoint = normalizeAiEndpoint(els.aiEndpoint.value.trim());
  const imageSupported = supportsAiImageInput(endpoint);
  if (!imageSupported) {
    setAiStatus(buildImageUnsupportedMessage(endpoint), "error");
  } else if (!state.aiBusy && !els.aiStatus.classList.contains("ready")) {
    setAiStatus("填写 API Key 后，可让 AI 重新识别飞机轮廓。", "");
  }
}

function buildAiFailureMessage(endpoint, prefix) {
  const kind = getAiEndpointKind(endpoint);
  if (kind === "anthropic") {
    return `${prefix}。这个地址按 Anthropic 兼容格式发送；如果是 DeepSeek，请确认模型名有效，并注意文本连接通过不代表支持图片识别。`;
  }
  if (kind === "chat") {
    return `${prefix}。请检查 API Key、模型名、/chat/completions 地址或额度。`;
  }
  return `${prefix}。请检查 API Key、模型名、Responses API 地址或额度。`;
}

function shortErrorMessage(error) {
  const text = String(error?.message || error || "").replace(/\s+/g, " ").trim();
  if (!text) {
    return "";
  }
  return `错误：${text.slice(0, 180)}${text.length > 180 ? "..." : ""}`;
}

async function buildAiAnalysisImages(item) {
  const images = [
    await makeAiImage("1. 原图", item.bitmap),
  ];
  await waitForUiFrame();
  if (item.maskCanvas) {
    images.push(await makeAiImage("2. 当前黑白飞机蒙版：白色区域会被增亮", item.maskCanvas));
  }
  return images;
}

async function makeAiImage(label, source) {
  const scaled = scaledCanvasWithMeta(source);
  return {
    label,
    image_url: await canvasToDataUrl(scaled.canvas),
    sentWidth: scaled.width,
    sentHeight: scaled.height,
    sourceWidth: scaled.sourceWidth,
    sourceHeight: scaled.sourceHeight,
    scaleX: scaled.scaleX,
    scaleY: scaled.scaleY,
  };
}

function bitmapToCanvas(bitmap) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  return canvas;
}

function scaledBitmapCanvas(bitmap) {
  return scaledCanvas(bitmapToCanvas(bitmap));
}

function scaledCanvas(source) {
  return scaledCanvasWithMeta(source).canvas;
}

function scaledCanvasWithMeta(source) {
  const scale = Math.min(1, AI_IMAGE_MAX_SIDE / Math.max(source.width, source.height));
  if (scale >= 1 && typeof source.convertToBlob === "function") {
    return {
      canvas: source,
      width: source.width,
      height: source.height,
      sourceWidth: source.width,
      sourceHeight: source.height,
      scaleX: 1,
      scaleY: 1,
    };
  }
  const canvas = new OffscreenCanvas(Math.round(source.width * scale), Math.round(source.height * scale));
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  return {
    canvas,
    width: canvas.width,
    height: canvas.height,
    sourceWidth: source.width,
    sourceHeight: source.height,
    scaleX: canvas.width / source.width,
    scaleY: canvas.height / source.height,
  };
}

async function canvasToDataUrl(canvas) {
  const blob = await canvas.convertToBlob({ type: "image/png" });
  return await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error || new Error("无法读取检查图"));
    reader.readAsDataURL(blob);
  });
}

function waitForUiFrame() {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

function buildAiAnalysisPrompt(item, images = []) {
  const quality = item.maskQuality;
  const structuredHint = els.aiStructuredOutput.checked
    ? [
        "如果支持 JSON Schema 输出，请只返回一个 JSON 对象，不要返回额外正文。",
        "JSON 必须包含 analysis_summary 和 kind。",
      ].join("\n")
    : "";
  const metrics = quality
    ? [
        `蒙版覆盖率: ${formatPercent(quality.coverage)}`,
        `整图选区: ${formatPercent(quality.imageCoverage)}`,
        `检测框占图: ${formatPercent(quality.boxImageCoverage)}`,
        `选区/框比: ${formatRatio(imageToBoxCoverageRatio(quality))}`,
        `轮廓跨度: 横向 ${formatPercent(quality.widthSpan)} / 纵向 ${formatPercent(quality.heightSpan)}`,
        `端部支撑: L${formatPercent(quality.leftTipCoverage)} R${formatPercent(quality.rightTipCoverage)} T${formatPercent(quality.topTipCoverage)} B${formatPercent(quality.bottomTipCoverage)}`,
        `分段覆盖: H${formatPercent(quality.minHorizontalSliceCoverage)} / V${formatPercent(quality.minVerticalSliceCoverage)}`,
        `主体连通: ${formatPercent(quality.mainComponentRatio)}`,
      ].join("\n")
    : "暂无蒙版质量指标。";
  return [
    els.aiPrompt.value.trim(),
    "",
    structuredHint,
    structuredHint ? "" : null,
    `照片文件: ${item.file.name}`,
    "随请求发送了轻量图像：",
    "1. 原图；2. 当前黑白飞机蒙版，白色区域会被增亮。",
    formatAiImageManifest(images),
    "判断轮廓是否合格时，以原图和当前黑白蒙版为准。",
    metrics,
    "",
    "输出格式：",
    "结论：合格 / 不合格 / 不确定",
    "漏选：列出漏掉的飞机部位",
    "误选：列出被错误选入的背景",
    "调参建议：按优先级给出具体方向",
  ]
    .filter((line) => line !== null)
    .join("\n");
}

function buildAiMaskPrompt(item, images = []) {
  const hasLocalMask = Boolean(item.maskCanvas && item.resultCanvas);
  const structuredHint = els.aiStructuredOutput.checked
    ? [
        "如果支持 JSON Schema 输出，请只返回一个 JSON 对象，不要返回额外正文。",
        "JSON 必须包含 analysis_summary、kind、coordinate_space、image_width、image_height、confidence。",
        "未使用的数组字段留空数组，未使用的字符串字段留空字符串。",
      ].join("\n")
    : "";
  const primaryImage = images[0] || {
    sentWidth: item.bitmap.width,
    sentHeight: item.bitmap.height,
    sourceWidth: item.bitmap.width,
    sourceHeight: item.bitmap.height,
    scaleX: 1,
    scaleY: 1,
  };
  const example = {
    image_width: item.bitmap.width,
    image_height: item.bitmap.height,
    coordinate_space: "original_pixels",
    confidence: 0.82,
    outline: [
      [120, 430],
      [260, 390],
      [760, 405],
      [930, 455],
      [760, 500],
      [260, 488],
    ],
    holes: [],
    included_parts: ["fuselage", "left_wing", "right_wing", "tail", "engines", "landing_gear_if_visible"],
    warnings: [],
  };
  return [
    els.aiPrompt.value.trim(),
    "",
    structuredHint,
    structuredHint ? "" : null,
    `照片文件: ${item.file.name}`,
    `原图尺寸: ${item.bitmap.width} x ${item.bitmap.height}`,
    formatAiImageManifest(images),
    hasLocalMask
      ? "随请求发送了 2 张图：1 原图；2 当前黑白蒙版。你可以参考当前蒙版，但必须输出你自己判断的完整飞机外轮廓。"
      : "随请求只发送了原图。请直接从原图识别飞机完整外轮廓。",
    "",
    "硬性要求：",
    "1. 返回的是飞机真实形状外轮廓，不是矩形检测框。",
    "2. 轮廓必须尽量包住完整飞机：机身、机翼、尾翼、发动机、可见起落架。",
    "3. 不要包含天空、云、灯光、地面、跑道、建筑。",
    "4. 坐标优先使用原图像素坐标，并设置 coordinate_space=\"original_pixels\"。",
    `5. 如果你只能按第 1 张发送图输出坐标，请设置 image_width=${primaryImage.sentWidth}, image_height=${primaryImage.sentHeight}, coordinate_space=\"sent_image_pixels\"；网页会自动换算回原图。`,
    "6. 如果只能输出归一化坐标，设置 coordinate_space=\"normalized\"，并保证 x/y 在 0-1。",
    "7. 最后一段必须单独输出 PLANE_MASK_JSON，且 JSON 可以被 JSON.parse 直接解析。",
    "",
    "PLANE_MASK_JSON 格式示例：",
    JSON.stringify(example, null, 2),
    "",
    "也可以用 COCO 风格 segmentation，例如：{\"coordinate_space\":\"original_pixels\",\"segmentation\":[120,430,260,390,760,405,930,455,760,500,260,488]}。",
    "如果你的模型能输出黑白 PNG mask，也可以返回 {\"mask_data_url\":\"data:image/png;base64,...\"} 或 {\"mask_base64\":\"...\",\"mask_mime_type\":\"image/png\"}；白色区域必须只代表飞机。",
    "",
    "在 JSON 前可以写极短判断；JSON 后不要再写其它内容。",
  ]
    .filter((line) => line !== null)
    .join("\n");
}

function formatAiImageManifest(images) {
  if (!images.length) {
    return "图像尺寸: 当前没有附加图像尺寸元数据。";
  }
  return [
    "图像尺寸/坐标换算信息：",
    ...images.map((image) => {
      const scaled =
        image.sentWidth !== image.sourceWidth || image.sentHeight !== image.sourceHeight
          ? `，发送图相对原图 scale=${image.scaleX.toFixed(6)} x ${image.scaleY.toFixed(6)}`
          : "，未缩放";
      return `${image.label}: 原始 ${image.sourceWidth} x ${image.sourceHeight}，实际发送 ${image.sentWidth} x ${image.sentHeight}${scaled}`;
    }),
  ].join("\n");
}

function parseAiPlaneMask(text, bitmap) {
  const candidates = extractJsonCandidates(text);
  for (const candidate of candidates) {
    const parsed = safeJsonParse(candidate);
    if (!parsed || typeof parsed !== "object") {
      continue;
    }
    const normalized = findAiMaskData(parsed, bitmap);
    if (normalized) {
      return normalized;
    }
  }
  return null;
}

function parseAiPlaneMaskFromPastedResult(text, bitmap) {
  const direct = parseAiPlaneMask(text, bitmap);
  if (direct) {
    return { aiOutline: direct, source: "pasted-text", text };
  }

  const parsed = safeJsonParse(text);
  if (parsed && typeof parsed === "object") {
    const nested = findAiMaskData(parsed, bitmap);
    if (nested) {
      return { aiOutline: nested, source: "pasted-json", text: JSON.stringify(parsed, null, 2) };
    }
    const extractedText = extractAiText(parsed);
    if (extractedText && extractedText !== text) {
      const extracted = parseAiPlaneMask(extractedText, bitmap);
      if (extracted) {
        return { aiOutline: extracted, source: "pasted-ai-response-text", text: extractedText };
      }
    }
  }

  return { aiOutline: null, source: "unparsed", text };
}

async function parseAiMaskFromPastedResult(text, bitmap) {
  const outlineResult = parseAiPlaneMaskFromPastedResult(text, bitmap);
  if (outlineResult.aiOutline) {
    return outlineResult;
  }

  const imageResult = findAiMaskImageDataFromPastedResult(text);
  if (imageResult?.dataUrl) {
    const maskCanvas = await maskDataUrlToHardMaskCanvas(imageResult.dataUrl, bitmap);
    return {
      aiOutline: null,
      maskCanvas,
      source: imageResult.source,
      text: imageResult.text || text,
    };
  }

  return { aiOutline: null, maskCanvas: null, source: "unparsed", text };
}

async function parseAiMaskFromResponsePayload(data, fallbackText, bitmap) {
  if (data && typeof data === "object") {
    const parsed = await parseAiMaskFromPastedResult(JSON.stringify(data), bitmap);
    if (parsed.aiOutline || parsed.maskCanvas) {
      return {
        ...parsed,
        source: parsed.source.replace(/^pasted/, "api-response"),
      };
    }
  }
  if (fallbackText) {
    const parsed = await parseAiMaskFromPastedResult(fallbackText, bitmap);
    if (parsed.aiOutline || parsed.maskCanvas) {
      return {
        ...parsed,
        source: parsed.source.replace(/^pasted/, "api-response-text"),
      };
    }
  }
  return { aiOutline: null, maskCanvas: null, source: "unparsed", text: fallbackText || "" };
}

function applyParsedAiMaskToItem(item, parsed) {
  if (parsed.aiOutline) {
    applyAiOutlineToItem(item, parsed.aiOutline);
    return;
  }
  applyAiMaskCanvasToItem(item, parsed.maskCanvas, "ai-mask-image");
}

function formatAppliedAiMaskSummary(item, parsed) {
  return [
    `解析来源：${parsed.source}`,
    parsed.aiOutline ? `轮廓数量：${parsed.aiOutline.polygons.length}` : "轮廓数量：使用黑白 mask 图片",
    parsed.aiOutline ? `主轮廓点数：${parsed.aiOutline.polygons[0].length}` : `mask 尺寸：${item.maskCanvas.width} x ${item.maskCanvas.height}`,
    `整图增亮区域：${formatPercent(item.maskQuality.imageCoverage)}`,
  ].join("\n");
}

function findAiMaskImageDataFromPastedResult(text) {
  const parsed = safeJsonParse(text);
  if (parsed && typeof parsed === "object") {
    const direct = findAiMaskImageData(parsed);
    if (direct) {
      return { dataUrl: direct, source: "pasted-mask-data-url", text: JSON.stringify(parsed, null, 2) };
    }
    const extractedText = extractAiText(parsed);
    if (extractedText && extractedText !== text) {
      const fromExtractedJson = safeJsonParse(extractedText);
      if (fromExtractedJson && typeof fromExtractedJson === "object") {
        const nested = findAiMaskImageData(fromExtractedJson);
        if (nested) {
          return { dataUrl: nested, source: "pasted-ai-response-mask-data-url", text: extractedText };
        }
      }
      const extractedDataUrl = extractMaskDataUrlFromText(extractedText);
      if (extractedDataUrl) {
        return { dataUrl: extractedDataUrl, source: "pasted-ai-response-mask-data-url", text: extractedText };
      }
    }
  }

  const textDataUrl = extractMaskDataUrlFromText(text);
  if (textDataUrl) {
    return { dataUrl: textDataUrl, source: "pasted-mask-data-url", text };
  }
  return null;
}

function findAiMaskImageData(value, key = "", depth = 0) {
  if (!value || depth > 6) {
    return "";
  }
  if (typeof value === "string") {
    const lowerKey = key.toLowerCase();
    if (lowerKey.includes("mask") && value.startsWith("data:image/")) {
      return value;
    }
    return "";
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      const found = findAiMaskImageData(item, key, depth + 1);
      if (found) {
        return found;
      }
    }
    return "";
  }
  if (typeof value === "object") {
    const direct = buildMaskDataUrlFromObject(value);
    if (direct) {
      return direct;
    }
    for (const [entryKey, entryValue] of Object.entries(value)) {
      const found = findAiMaskImageData(entryValue, entryKey, depth + 1);
      if (found) {
        return found;
      }
    }
  }
  return "";
}

function buildMaskDataUrlFromObject(value) {
  const dataUrl = value.mask_data_url || value.maskDataUrl || value.mask_image_data_url || value.maskImageDataUrl;
  if (typeof dataUrl === "string" && dataUrl.startsWith("data:image/")) {
    return dataUrl;
  }

  const base64 =
    value.mask_base64 ||
    value.maskBase64 ||
    value.mask_png_base64 ||
    value.maskPngBase64 ||
    value.mask_image_base64 ||
    value.maskImageBase64;
  if (typeof base64 !== "string" || !looksLikeBase64Image(base64)) {
    return "";
  }
  const mime = String(value.mask_mime_type || value.maskMimeType || value.mime_type || value.mimeType || "image/png");
  const safeMime = /^image\/(?:png|webp|jpeg|jpg)$/i.test(mime) ? mime.toLowerCase() : "image/png";
  return `data:${safeMime};base64,${base64.trim()}`;
}

function looksLikeBase64Image(value) {
  const compact = value.trim();
  return compact.length >= 24 && /^[A-Za-z0-9+/]+={0,2}$/.test(compact);
}

function extractMaskDataUrlFromText(text) {
  const match = String(text || "").match(/data:image\/(?:png|webp|jpeg|jpg);base64,[A-Za-z0-9+/=]+/);
  return match ? match[0] : "";
}

async function maskDataUrlToHardMaskCanvas(dataUrl, bitmap) {
  const response = await fetch(dataUrl);
  const blob = await response.blob();
  const maskBitmap = await createImageBitmap(blob);
  const scaled = new OffscreenCanvas(bitmap.width, bitmap.height);
  const scaledCtx = scaled.getContext("2d", { willReadFrequently: true });
  scaledCtx.drawImage(maskBitmap, 0, 0, bitmap.width, bitmap.height);
  if (typeof maskBitmap.close === "function") {
    maskBitmap.close();
  }

  const image = scaledCtx.getImageData(0, 0, bitmap.width, bitmap.height);
  const data = image.data;
  for (let i = 0; i < data.length; i += 4) {
    const alpha = data[i + 3] / 255;
    const luma = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
    const selected = alpha >= 0.5 && luma >= 96;
    const value = selected ? 255 : 0;
    data[i] = value;
    data[i + 1] = value;
    data[i + 2] = value;
    data[i + 3] = 255;
  }
  scaledCtx.putImageData(image, 0, 0);
  assertAiMaskCanvasUsable(scaled, bitmap);
  return scaled;
}

function assertAiMaskCanvasUsable(maskCanvas, bitmap) {
  const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
  const data = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
  let selected = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i] >= 128) {
      selected += 1;
    }
  }
  const coverage = selected / Math.max(1, bitmap.width * bitmap.height);
  if (coverage < 0.00005 || coverage > 0.82) {
    throw new Error(`AI mask 图片覆盖率异常：${formatPercent(coverage)}。请确认白色区域只代表飞机。`);
  }
}

function extractJsonCandidates(text) {
  if (!text) {
    return [];
  }
  const candidates = [];
  const markerIndex = text.lastIndexOf("PLANE_MASK_JSON");
  if (markerIndex >= 0) {
    const marked = text.slice(markerIndex);
    const object = extractFirstBalancedJsonObject(marked);
    if (object) {
      candidates.push(object);
    }
  }

  const fencePattern = /```(?:json)?\s*([\s\S]*?)```/gi;
  let match = fencePattern.exec(text);
  while (match) {
    const body = match[1].trim();
    if (body.startsWith("{")) {
      candidates.push(body);
    }
    match = fencePattern.exec(text);
  }

  const firstObject = extractFirstBalancedJsonObject(text);
  if (firstObject) {
    candidates.push(firstObject);
  }
  return [...new Set(candidates)];
}

function extractFirstBalancedJsonObject(text) {
  const start = text.indexOf("{");
  if (start < 0) {
    return "";
  }
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < text.length; i += 1) {
    const char = text[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (char === "\\") {
      escaped = inString;
      continue;
    }
    if (char === "\"") {
      inString = !inString;
      continue;
    }
    if (inString) {
      continue;
    }
    if (char === "{") {
      depth += 1;
    } else if (char === "}") {
      depth -= 1;
      if (depth === 0) {
        return text.slice(start, i + 1);
      }
    }
  }
  return "";
}

function findAiMaskData(data, bitmap, depth = 0) {
  if (!data || typeof data !== "object" || depth > 5) {
    return null;
  }
  const direct = normalizeAiMaskData(data, bitmap);
  if (direct) {
    return direct;
  }
  const values = Array.isArray(data) ? data : Object.values(data);
  for (const value of values) {
    if (!value || typeof value !== "object") {
      continue;
    }
    const nested = findAiMaskData(value, bitmap, depth + 1);
    if (nested) {
      return nested;
    }
  }
  return null;
}

function normalizeAiMaskData(data, bitmap) {
  const root = data.plane_mask || data.aircraft_mask || data.aircraft || data.mask || data;
  const rawPolygons = pickAiPolygons(root);
  if (!rawPolygons.length) {
    return null;
  }

  const polygons = rawPolygons
    .map((polygon) => normalizeAiPolygon(polygon, root, bitmap))
    .filter((polygon) => polygon.length >= 3);
  const holes = normalizeAiHoles(root, bitmap);
  if (!polygons.length) {
    return null;
  }

  const totalArea = polygons.reduce((sum, polygon) => sum + Math.abs(polygonArea(polygon)), 0);
  const imageArea = bitmap.width * bitmap.height;
  const coverage = totalArea / Math.max(1, imageArea);
  if (coverage < 0.00005 || coverage > 0.82) {
    return null;
  }

  return {
    polygons,
    holes,
    confidence: Number(root.confidence) || Number(data.confidence) || null,
    coverage,
    source: "ai",
  };
}

function pickAiPolygons(root) {
  const raw =
    root.outline ||
    root.polygon ||
    root.polygons ||
    root.contour ||
    root.contours ||
    root.segmentation ||
    root.segments ||
    root.mask_polygon ||
    root.mask_polygons ||
    [];
  if (!Array.isArray(raw)) {
    return [];
  }
  if (isFlatNumberList(raw)) {
    return [raw];
  }
  if (raw.length > 0 && isPointLike(raw[0])) {
    return [raw];
  }
  return raw
    .filter((polygon) => Array.isArray(polygon))
    .flatMap((polygon) => (isFlatNumberList(polygon) ? [polygon] : [polygon]));
}

function normalizeAiHoles(root, bitmap) {
  const rawHoles = Array.isArray(root.holes) ? root.holes : [];
  return rawHoles
    .filter((hole) => Array.isArray(hole))
    .map((hole) => normalizeAiPolygon(hole, root, bitmap))
    .filter((hole) => hole.length >= 3);
}

function normalizeAiPolygon(rawPolygon, root, bitmap) {
  const expandedPolygon = isFlatNumberList(rawPolygon) ? expandFlatPolygon(rawPolygon) : rawPolygon;
  const points = expandedPolygon
    .map((point) => normalizeAiPoint(point))
    .filter(Boolean);
  if (points.length < 3) {
    return [];
  }

  const unit = String(root.coordinate_space || root.coordinate_unit || root.coordinates || root.unit || "").toLowerCase();
  const maxX = Math.max(...points.map((point) => point[0]));
  const maxY = Math.max(...points.map((point) => point[1]));
  const percent = unit.includes("percent") || unit.includes("%");
  const normalized = unit.includes("normalized") || unit.includes("relative") || (maxX <= 1.5 && maxY <= 1.5);
  const coordinateSize = getAiCoordinateSize(root);
  const scaleX = percent
    ? bitmap.width / 100
    : normalized
      ? bitmap.width
      : coordinateSize.width
        ? bitmap.width / coordinateSize.width
        : 1;
  const scaleY = percent
    ? bitmap.height / 100
    : normalized
      ? bitmap.height
      : coordinateSize.height
        ? bitmap.height / coordinateSize.height
        : 1;

  return points.map(([x, y]) => [
    clamp(Math.round(x * scaleX), 0, bitmap.width - 1),
    clamp(Math.round(y * scaleY), 0, bitmap.height - 1),
  ]);
}

function expandFlatPolygon(values) {
  const points = [];
  for (let i = 0; i < values.length - 1; i += 2) {
    points.push([values[i], values[i + 1]]);
  }
  return points;
}

function getAiCoordinateSize(root) {
  const sourceImage = root.source_image && typeof root.source_image === "object" ? root.source_image : {};
  const coordinateImage =
    root.coordinate_image && typeof root.coordinate_image === "object" ? root.coordinate_image : {};
  const width = Number(
    root.coordinate_width ??
      root.coordinate_image_width ??
      root.image_width ??
      root.original_width ??
      root.natural_width ??
      root.width ??
      coordinateImage.width ??
      sourceImage.width,
  );
  const height = Number(
    root.coordinate_height ??
      root.coordinate_image_height ??
      root.image_height ??
      root.original_height ??
      root.natural_height ??
      root.height ??
      coordinateImage.height ??
      sourceImage.height,
  );
  return {
    width: Number.isFinite(width) && width > 0 ? width : 0,
    height: Number.isFinite(height) && height > 0 ? height : 0,
  };
}

function normalizeAiPoint(point) {
  if (Array.isArray(point) && point.length >= 2) {
    const x = Number(point[0]);
    const y = Number(point[1]);
    return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
  }
  if (point && typeof point === "object") {
    const x = Number(point.x ?? point.X);
    const y = Number(point.y ?? point.Y);
    return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
  }
  return null;
}

function isPointLike(value) {
  return (
    (Array.isArray(value) && value.length >= 2 && Number.isFinite(Number(value[0])) && Number.isFinite(Number(value[1]))) ||
    Boolean(value && typeof value === "object" && Number.isFinite(Number(value.x ?? value.X)) && Number.isFinite(Number(value.y ?? value.Y)))
  );
}

function isFlatNumberList(value) {
  return (
    Array.isArray(value) &&
    value.length >= 6 &&
    value.length % 2 === 0 &&
    value.every((entry) => Number.isFinite(Number(entry)))
  );
}

function applyAiOutlineToItem(item, aiOutline) {
  const hardMask = makeAiOutlineMaskCanvas(item.bitmap, aiOutline);
  applyAiMaskCanvasToItem(item, hardMask, "ai-outline", aiOutline.confidence || 1);
  item.aiOutline = outlineSnapshot(aiOutline);
}

function applyAiMaskCanvasToItem(item, hardMask, source, score = 1) {
  const maskCanvas = featherInsideMask(hardMask, Number(els.feather.value));
  const box = maskCanvasBounds(hardMask, item.bitmap);
  const aiDetection = {
    box,
    score,
    classId: AIRPLANE_CLASS_ID,
    source,
  };
  const quality = measureMaskQuality(item.bitmap, maskCanvas, [aiDetection]);
  assertAiAppliedMaskQuality(quality, source);

  item.detections = [aiDetection];
  item.maskDetections = [aiDetection];
  item.maskCanvas = maskCanvas;
  item.maskQuality = quality;
  item.resultCanvas = brightenImage(item.bitmap, maskCanvas, {
    strength: Number(els.strength.value),
    shadowLift: Number(els.shadowLift.value),
    maxLuma: Number(els.maxLuma.value),
    detailBoost: Number(els.detailBoost.value),
    contrast: Number(els.contrast.value),
  });
  item.aiOutline = source === "ai-outline" ? item.aiOutline : null;
  item.status = "done";
  item.error = "";
}

function assertAiAppliedMaskQuality(quality, source) {
  try {
    assertMaskQuality(quality);
  } catch (error) {
    throw new Error(
      `AI 返回的飞机轮廓/mask 未通过严格质量检查（来源：${source}）：${error.message || error} 请让 AI 重新输出只包含完整飞机形状的 PLANE_MASK_JSON 或黑白 mask。`,
    );
  }
}

function maskCanvasBounds(maskCanvas, bitmap) {
  const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
  const data = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
  let minX = bitmap.width;
  let minY = bitmap.height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < bitmap.height; y += 1) {
    for (let x = 0; x < bitmap.width; x += 1) {
      const offset = (y * bitmap.width + x) * 4;
      if (data[offset] < 128) {
        continue;
      }
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x + 1);
      maxY = Math.max(maxY, y + 1);
    }
  }
  if (maxX < minX || maxY < minY) {
    return [0, 0, bitmap.width, bitmap.height];
  }
  return [minX, minY, maxX, maxY];
}

function makeAiOutlineMaskCanvas(bitmap, aiOutline) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(0, 0, 0)";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "rgb(255, 255, 255)";
  for (const polygon of aiOutline.polygons) {
    drawPolygonPath(ctx, polygon);
    ctx.fill();
  }
  ctx.globalCompositeOperation = "destination-out";
  ctx.fillStyle = "rgb(0, 0, 0)";
  for (const hole of aiOutline.holes || []) {
    drawPolygonPath(ctx, hole);
    ctx.fill();
  }
  ctx.globalCompositeOperation = "source-over";
  return canvas;
}

function drawPolygonPath(ctx, polygon) {
  ctx.beginPath();
  ctx.moveTo(polygon[0][0], polygon[0][1]);
  for (const [x, y] of polygon.slice(1)) {
    ctx.lineTo(x, y);
  }
  ctx.closePath();
}

function polygonArea(polygon) {
  let area = 0;
  for (let i = 0; i < polygon.length; i += 1) {
    const [x1, y1] = polygon[i];
    const [x2, y2] = polygon[(i + 1) % polygon.length];
    area += x1 * y2 - x2 * y1;
  }
  return area / 2;
}

function polygonBounds(points, bitmap) {
  const xs = points.map((point) => point[0]);
  const ys = points.map((point) => point[1]);
  return [
    clamp(Math.min(...xs), 0, bitmap.width - 1),
    clamp(Math.min(...ys), 0, bitmap.height - 1),
    clamp(Math.max(...xs), 1, bitmap.width),
    clamp(Math.max(...ys), 1, bitmap.height),
  ];
}

function outlineSnapshot(aiOutline) {
  return {
    polygons: aiOutline.polygons,
    holes: aiOutline.holes || [],
    confidence: aiOutline.confidence,
    coverage: aiOutline.coverage,
    source: aiOutline.source,
  };
}

function qualitySnapshot(quality) {
  return {
    coverage: quality.coverage,
    imageCoverage: quality.imageCoverage,
    boxImageCoverage: quality.boxImageCoverage,
    imageToBoxRatio: imageToBoxCoverageRatio(quality),
    widthSpan: quality.widthSpan,
    heightSpan: quality.heightSpan,
    leftTipCoverage: quality.leftTipCoverage,
    rightTipCoverage: quality.rightTipCoverage,
    topTipCoverage: quality.topTipCoverage,
    bottomTipCoverage: quality.bottomTipCoverage,
    minHorizontalSliceCoverage: quality.minHorizontalSliceCoverage,
    minVerticalSliceCoverage: quality.minVerticalSliceCoverage,
    horizontalWeakRun: quality.horizontalWeakRun,
    verticalWeakRun: quality.verticalWeakRun,
    mainComponentRatio: quality.mainComponentRatio,
    modelSize: quality.modelSize,
  };
}

function downloadAiReport() {
  const item = state.images[state.currentIndex];
  if (!item?.aiAnalysis) {
    return;
  }
  const report = buildAiReportText(item);
  const blob = new Blob([report], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const stem = item.file.name.replace(/\.[^.]+$/, "");
  link.href = url;
  link.download = `${stem}_ai_analysis.txt`;
  link.click();
  URL.revokeObjectURL(url);
}

function downloadAiRawResponse() {
  const item = state.images[state.currentIndex];
  const snapshot = item?.aiRawResponse || state.aiRawResponse;
  if (!snapshot) {
    setAiStatus("还没有可下载的 AI 原始响应。请先测试连接、分析或识别应用。", "error");
    return;
  }
  const blob = new Blob([JSON.stringify(snapshot, null, 2)], {
    type: "application/json;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const stem = item?.file?.name ? item.file.name.replace(/\.[^.]+$/, "") : "ai_connection";
  link.href = url;
  link.download = `${stem}_ai_raw_response.json`;
  link.click();
  URL.revokeObjectURL(url);
  setAiStatus("AI 原始响应 JSON 已下载，不包含 API Key。", "ready");
}

function downloadAiTrace() {
  if (!state.aiTrace.length) {
    setAiStatus("还没有 AI 流程日志。请先测试连接、分析或识别应用。", "error");
    return;
  }
  const body = [
    "AI Plane Brightener - AI Trace Log",
    `created: ${new Date().toISOString()}`,
    "",
    ...state.aiTrace.map((entry) =>
      [`[${entry.createdAt}] ${entry.kind.toUpperCase()} - ${entry.message}`, entry.detail || ""]
        .filter(Boolean)
        .join("\n"),
    ),
    "",
  ].join("\n");
  const blob = new Blob([body], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "ai_trace_log.txt";
  link.click();
  URL.revokeObjectURL(url);
  setAiStatus("AI 流程日志已下载。", "ready");
}

function buildAiRawResponseSnapshot({ endpoint, model, responseStatus, proxyPayload, extractedText, requestKind }) {
  const dataText = JSON.stringify(proxyPayload?.data ?? null);
  return {
    createdAt: new Date().toISOString(),
    requestKind,
    endpoint,
    model,
    responseStatus,
    proxyOk: Boolean(proxyPayload?.ok),
    proxyError: proxyPayload?.error || "",
    extractedText: extractedText || "",
    sourceCount: proxyPayload?.data?.output?.length || proxyPayload?.data?.choices?.length || 0,
    parsed: {
      hasPlaneMaskJson: String(extractedText || "").includes("PLANE_MASK_JSON"),
      hasMaskDataUrl: dataText.includes("mask_data_url") || dataText.includes("data:image/"),
      hasMaskBase64: dataText.includes("mask_base64") || dataText.includes("mask_png_base64"),
      hasSegmentation: dataText.includes("segmentation"),
    },
    note: "API Key is intentionally not included. Use this file to inspect provider response fields when parsing fails.",
    data: proxyPayload?.data ?? null,
  };
}

function buildAiRequestExportPayload(item, endpoint, model, images) {
  const outlinePrompt = buildAiAnalysisPrompt(item, images);
  const maskPrompt = buildAiMaskPrompt(item, images);
  const outlineAnalysis = buildVisionAiRequest(endpoint, model, outlinePrompt, images, { structuredOutput: false });
  const maskApplication = buildVisionAiRequest(endpoint, model, maskPrompt, images, { structuredOutput: true });
  const authExport = summarizeAiAuthForExport();
  return {
    endpoint,
    model,
    file: item.file.name,
    createdAt: new Date().toISOString(),
    note:
      "API Key is intentionally not included. requestBody is the legacy outline-analysis request; requestBodies also includes a mask-application request that asks the AI to return PLANE_MASK_JSON or a mask image.",
    auth: authExport,
    prompts: {
      outlineAnalysis: outlinePrompt,
      maskApplication: maskPrompt,
    },
    images: images.map((image) => ({
      label: image.label,
      sentWidth: image.sentWidth,
      sentHeight: image.sentHeight,
      sourceWidth: image.sourceWidth,
      sourceHeight: image.sourceHeight,
      scaleX: image.scaleX,
      scaleY: image.scaleY,
      bytesApprox: Math.round((image.image_url.length * 3) / 4),
    })),
    responseSchema: buildAiResponseSchema(),
    requestBody: outlineAnalysis,
    requestBodies: {
      outlineAnalysis,
      maskApplication,
    },
  };
}

function buildAiProxyTestPayload(requestExport, requestKind = "maskApplication") {
  const requestBody =
    requestExport.requestBodies?.[requestKind] ||
    requestExport.requestBodies?.maskApplication ||
    requestExport.requestBody;
  const extraHeaders = {};
  for (const name of requestExport.auth?.extraHeaderNames || []) {
    extraHeaders[name] = name.toLowerCase() === "authorization" ? "Bearer <PASTE_API_KEY_HERE>" : "<HEADER_VALUE>";
  }
  return {
    proxyUrl: "/api/ai-analyze",
    method: "POST",
    purpose:
      "Send this JSON to the local proxy to test the external vision AI. Replace placeholders before sending. The requestBody asks the AI to return a strict aircraft outline or black/white mask.",
    endpoint: requestExport.endpoint,
    authMode: requestExport.auth?.authMode || "bearer",
    apiKey: "<PASTE_API_KEY_HERE>",
    extraHeaders,
    requestKind,
    requestBody,
  };
}

function buildAiStructuredOutputSchema() {
  return buildAiResponseSchema();
}

async function downloadAiRequest() {
  const item = state.images[state.currentIndex];
  if (!item?.maskCanvas || !item?.resultCanvas) {
    setAiStatus("请先处理当前照片，生成蒙版和增亮结果后再下载请求 JSON。", "error");
    return;
  }
  const endpoint = els.aiEndpoint.value.trim();
  const model = els.aiModel.value.trim();
  if (!endpoint || !model) {
    setAiStatus("请先填写 API 地址和模型。", "error");
    return;
  }

  state.aiBusy = true;
  updateButtons();
  setAiStatus("正在生成 AI 请求 JSON...", "");
  try {
    const images = await buildAiAnalysisImages(item);
    const payload = buildAiRequestExportPayload(item, endpoint, model, images);
    appendAiTrace(
      "export",
      "已生成 AI 请求 JSON",
      `file=${item.file.name}\nimageCount=${images.length}\nrequestBodies=${Object.keys(payload.requestBodies || {}).join(", ")}`,
    );
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stem = item.file.name.replace(/\.[^.]+$/, "");
    link.href = url;
    link.download = `${stem}_ai_request.json`;
    link.click();
    URL.revokeObjectURL(url);
    setAiStatus("AI 请求 JSON 已生成，里面不包含 API Key。", "ready");
  } catch (error) {
    setAiStatus(error.message || String(error), "error");
  } finally {
    state.aiBusy = false;
    updateButtons();
  }
}

async function downloadAiProxyPayload() {
  const item = state.images[state.currentIndex];
  if (!item?.maskCanvas || !item?.resultCanvas) {
    setAiStatus("请先处理当前照片，生成蒙版和增亮结果后再下载代理测试 JSON。", "error");
    return;
  }
  const endpoint = els.aiEndpoint.value.trim();
  const model = els.aiModel.value.trim();
  if (!endpoint || !model) {
    setAiStatus("请先填写 API 地址和模型。", "error");
    return;
  }

  state.aiBusy = true;
  updateButtons();
  setAiStatus("正在生成本地代理测试 JSON...", "");
  try {
    const images = await buildAiAnalysisImages(item);
    const requestExport = buildAiRequestExportPayload(item, endpoint, model, images);
    const payload = buildAiProxyTestPayload(requestExport, "maskApplication");
    appendAiTrace(
      "export",
      "已生成本地代理测试 JSON",
      `file=${item.file.name}\nrequestKind=${payload.requestKind}\nproxyUrl=${payload.proxyUrl}`,
    );
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stem = item.file.name.replace(/\.[^.]+$/, "");
    link.href = url;
    link.download = `${stem}_ai_proxy_test.json`;
    link.click();
    URL.revokeObjectURL(url);
    setAiStatus("代理测试 JSON 已生成，里面使用占位 API Key，不包含真实密钥。", "ready");
  } catch (error) {
    setAiStatus(error.message || String(error), "error");
  } finally {
    state.aiBusy = false;
    updateButtons();
  }
}

function downloadAiResponseTemplate() {
  const item = state.images[state.currentIndex];
  const width = item?.bitmap?.width || 6000;
  const height = item?.bitmap?.height || 4000;
  const payload = buildAiResponseTemplate(width, height);
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const stem = item?.file?.name ? item.file.name.replace(/\.[^.]+$/, "") : "plane";
  link.href = url;
  link.download = `${stem}_ai_response_template.json`;
  link.click();
  URL.revokeObjectURL(url);
  setAiStatus("AI 返回模板已生成。外部 AI 按其中任一 supported_response_examples 返回即可应用。", "ready");
}

function downloadAiResponseSchema() {
  const payload = buildAiResponseSchema();
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/schema+json;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "ai_plane_mask_response_schema.json";
  link.click();
  URL.revokeObjectURL(url);
  setAiStatus("AI 返回 JSON Schema 已生成。可以交给支持结构化输出的视觉模型。", "ready");
}

function buildAiResponseTemplate(width, height) {
  return {
    purpose: "Return one of these formats so AI Plane Brightener can strictly mask the complete aircraft shape and brighten only inside it.",
    image_width: width,
    image_height: height,
    coordinate_rules: [
      "Prefer original image pixel coordinates with coordinate_space=original_pixels.",
      "If using sent/scaled image pixels, include image_width/image_height for that coordinate space.",
      "If using normalized coordinates, set coordinate_space=normalized and keep x/y in 0..1.",
      "For mask images, white/bright pixels must mean aircraft; black/transparent pixels must mean background.",
    ],
    required_aircraft_parts: [
      "fuselage",
      "left_wing",
      "right_wing",
      "tail",
      "engines_if_visible",
      "landing_gear_if_visible",
    ],
    forbidden_regions: ["sky", "clouds", "runway", "ground_lights", "buildings", "background"],
    supported_response_examples: {
      polygon_outline: {
        coordinate_space: "original_pixels",
        image_width: width,
        image_height: height,
        confidence: 0.86,
        outline: [
          [Math.round(width * 0.12), Math.round(height * 0.52)],
          [Math.round(width * 0.28), Math.round(height * 0.46)],
          [Math.round(width * 0.72), Math.round(height * 0.48)],
          [Math.round(width * 0.88), Math.round(height * 0.55)],
          [Math.round(width * 0.72), Math.round(height * 0.61)],
          [Math.round(width * 0.28), Math.round(height * 0.59)],
        ],
        holes: [],
      },
      coco_segmentation: {
        coordinate_space: "original_pixels",
        image_width: width,
        image_height: height,
        segmentation: [
          Math.round(width * 0.12),
          Math.round(height * 0.52),
          Math.round(width * 0.28),
          Math.round(height * 0.46),
          Math.round(width * 0.72),
          Math.round(height * 0.48),
          Math.round(width * 0.88),
          Math.round(height * 0.55),
          Math.round(width * 0.72),
          Math.round(height * 0.61),
          Math.round(width * 0.28),
          Math.round(height * 0.59),
        ],
      },
      mask_data_url: {
        mask_data_url: "data:image/png;base64,REPLACE_WITH_BLACK_WHITE_AIRCRAFT_MASK_PNG",
      },
      mask_base64: {
        mask_base64: "REPLACE_WITH_BLACK_WHITE_AIRCRAFT_MASK_PNG_BASE64",
        mask_mime_type: "image/png",
      },
    },
    accepted_wrappers: [
      "The JSON may be returned directly.",
      "The JSON may be nested under data/result/predictions.",
      "The JSON may be included inside output_text or a chat message content string.",
      "The JSON may be prefixed with PLANE_MASK_JSON.",
    ],
  };
}

function buildAiResponseSchema() {
  const pointSchema = {
    type: "array",
    minItems: 2,
    maxItems: 2,
    items: { type: "number" },
  };
  const polygonSchema = {
    type: "array",
    items: pointSchema,
  };
  return {
    $schema: "https://json-schema.org/draft/2020-12/schema",
    $id: "https://ai-plane-brightener.local/schemas/plane-mask-response.schema.json",
    title: "AI Plane Brightener Plane Mask Response",
    description:
      "Structured response for a vision AI that must return the complete aircraft shape, not a bounding box. The web app brightens only inside the returned mask.",
    type: "object",
    additionalProperties: false,
    required: [
      "analysis_summary",
      "kind",
      "coordinate_space",
      "image_width",
      "image_height",
      "confidence",
      "outline",
      "polygon",
      "contour",
      "polygons",
      "contours",
      "holes",
      "segmentation",
      "mask_data_url",
      "mask_base64",
      "mask_png_base64",
      "mask_image_base64",
      "mask_mime_type",
      "included_parts",
      "warnings",
    ],
    properties: {
      analysis_summary: {
        type: "string",
        description: "Short Chinese or English summary of the aircraft outline decision.",
      },
      kind: {
        type: "string",
        enum: [
          "outline",
          "polygons",
          "contours",
          "segmentation",
          "mask_data_url",
          "mask_base64",
          "mask_png_base64",
          "mask_image_base64",
        ],
      },
      coordinate_space: {
        type: "string",
        enum: ["original_pixels", "sent_image_pixels", "normalized", "percent"],
        description:
          "Use original_pixels when possible. Use sent_image_pixels only with image_width/image_height for the sent image.",
      },
      image_width: {
        type: "number",
        minimum: 0,
        description: "Coordinate-space width.",
      },
      image_height: {
        type: "number",
        minimum: 0,
        description: "Coordinate-space height.",
      },
      confidence: {
        type: "number",
        minimum: 0,
        maximum: 1,
      },
      outline: polygonSchema,
      polygon: polygonSchema,
      contour: polygonSchema,
      polygons: {
        type: "array",
        items: polygonSchema,
      },
      contours: {
        type: "array",
        items: polygonSchema,
      },
      holes: {
        type: "array",
        items: polygonSchema,
      },
      segmentation: {
        type: "array",
        items: { type: "number" },
        description: "COCO-style flat [x1,y1,x2,y2,...] polygon coordinates.",
      },
      mask_data_url: {
        type: "string",
        description: "Black/white aircraft mask image. White/bright pixels mean aircraft only.",
      },
      mask_base64: {
        type: "string",
        description: "Base64 encoded black/white PNG mask. Pair with mask_mime_type.",
      },
      mask_png_base64: {
        type: "string",
      },
      mask_image_base64: {
        type: "string",
      },
      mask_mime_type: {
        type: "string",
        enum: ["image/png", "image/webp", ""],
      },
      included_parts: {
        type: "array",
        items: {
          type: "string",
          enum: [
            "fuselage",
            "left_wing",
            "right_wing",
            "tail",
            "engines",
            "landing_gear_if_visible",
            "vertical_tail",
            "horizontal_tail",
          ],
        },
      },
      warnings: {
        type: "array",
        items: { type: "string" },
      },
    },
  };
}

function buildAiReportText(item) {
  const analysis = item.aiAnalysis;
  const quality = analysis.quality;
  const metrics = quality
    ? [
        `mask coverage: ${formatPercent(quality.coverage)}`,
        `image coverage: ${formatPercent(quality.imageCoverage)}`,
        `box image coverage: ${formatPercent(quality.boxImageCoverage)}`,
        `image/box ratio: ${formatRatio(quality.imageToBoxRatio)}`,
        `span: ${formatPercent(quality.widthSpan)} x ${formatPercent(quality.heightSpan)}`,
        `tips: L${formatPercent(quality.leftTipCoverage)} R${formatPercent(quality.rightTipCoverage)} T${formatPercent(quality.topTipCoverage)} B${formatPercent(quality.bottomTipCoverage)}`,
        `slices: H${formatPercent(quality.minHorizontalSliceCoverage)} V${formatPercent(quality.minVerticalSliceCoverage)}`,
        `weak runs: H${formatPercent(quality.horizontalWeakRun)} V${formatPercent(quality.verticalWeakRun)}`,
        `main component: ${formatPercent(quality.mainComponentRatio)}`,
        `model size: ${quality.modelSize}`,
      ].join("\n")
    : "no mask quality metrics";

  return [
    "AI Plane Brightener - AI Outline Analysis",
    `file: ${item.file.name}`,
    `created: ${analysis.createdAt}`,
    `ai endpoint: ${analysis.endpoint}`,
    `ai model: ${analysis.model}`,
    `parsed source: ${analysis.parsedSource || "unparsed"}`,
    `has mask canvas: ${analysis.hasMaskCanvas ? "yes" : "no"}`,
    "",
    "Mask metrics",
    metrics,
    "",
    "Prompt",
    analysis.prompt,
    "",
    "AI result",
    analysis.text,
    "",
  ].join("\n");
}

function buildVisionAiRequest(endpoint, model, prompt, images, options = {}) {
  const structuredOutput =
    options.structuredOutput ?? Boolean(els.aiStructuredOutput?.checked);
  const responseSchema = structuredOutput ? buildAiStructuredOutputSchema() : null;
  const kind = getAiEndpointKind(endpoint);
  if (kind === "anthropic") {
    return {
      model,
      max_tokens: 4096,
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: prompt },
            ...images.map((image) => ({
              type: "image",
              source: dataUrlToAnthropicImageSource(image.image_url),
            })),
          ],
        },
      ],
      temperature: 0.1,
    };
  }
  if (kind === "chat") {
    const request = {
      model,
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: prompt },
            ...images.map((image) => ({
              type: "image_url",
              image_url: { url: image.image_url },
            })),
          ],
        },
      ],
      temperature: 0.1,
    };
    if (responseSchema) {
      request.response_format = {
        type: "json_schema",
        json_schema: {
          name: "plane_mask_response",
          strict: true,
          schema: responseSchema,
        },
      };
    }
    return request;
  }
  const request = {
    model,
    input: [
      {
        role: "user",
        content: [
          { type: "input_text", text: prompt },
          ...images.map((image) => ({
            type: "input_image",
            image_url: image.image_url,
          })),
        ],
      },
    ],
    temperature: 0.1,
  };
  if (responseSchema) {
    request.text = {
      format: {
        type: "json_schema",
        name: "plane_mask_response",
        strict: true,
        schema: responseSchema,
      },
    };
  }
  return request;
}

function dataUrlToAnthropicImageSource(dataUrl) {
  const match = String(dataUrl || "").match(/^data:([^;,]+);base64,(.+)$/);
  if (!match) {
    return {
      type: "base64",
      media_type: "image/png",
      data: "",
    };
  }
  return {
    type: "base64",
    media_type: match[1],
    data: match[2],
  };
}

function downloadAiIntegrationGuide() {
  const guide = buildAiIntegrationGuide();
  const blob = new Blob([guide], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "ai_plane_brightener_integration_guide.md";
  link.click();
  URL.revokeObjectURL(url);
  setAiStatus("AI 接入说明已生成。里面包含请求体、返回格式和调试顺序。", "ready");
}

function buildAiIntegrationGuide() {
  const endpoint = els.aiEndpoint.value.trim() || "https://api.openai.com/v1/responses";
  const model = els.aiModel.value.trim() || "gpt-4.1-mini";
  const auth = summarizeAiAuthForExport();
  return [
    "# AI Plane Brightener 接入说明",
    "",
    "目标：让外部视觉 AI 严格识别夜间照片中的完整飞机形状，然后网页只对飞机 mask 内部增亮。",
    "",
    "## 当前配置摘要",
    "",
    `- endpoint: ${endpoint}`,
    `- model: ${model}`,
    `- authMode: ${auth.authMode}`,
    `- extraHeaderNames: ${auth.extraHeaderNames.length ? auth.extraHeaderNames.join(", ") : "(none)"}`,
    "- API Key 不会写入导出的请求 JSON、分析报告、原始响应或本说明文件。",
    "",
    "## 推荐流程",
    "",
    "1. 在网页里填 API 地址、模型和 API Key。",
    "2. 点“测试 AI 连接”，确认代理和认证能通。",
    "3. 导入夜间飞机照片并先处理一次，让网页生成原图、检查图、黑白 mask、增亮结果。",
    "4. 点“下载 AI 请求 JSON”，交给外部 AI 或自己的代理调试。",
    "5. 点“下载代理测试 JSON”，可以得到一个直接发给 `/api/ai-analyze` 的测试包，里面用占位 API Key。",
    "6. 优先使用 requestBodies.maskApplication；它要求 AI 返回可直接应用的飞机轮廓或黑白 mask。",
    "   请求 JSON 还包含 responseSchema；支持 structured output / JSON schema 的模型可以直接用它约束返回格式。",
    "   严格输出模式下，返回对象需要包含 analysis_summary、kind 以及完整字段集合，未使用字段可留空数组或空字符串。",
    "7. 如果不支持 structured output，就关闭页面里的“支持时启用 JSON Schema 输出”，改用普通文本 + PLANE_MASK_JSON 输出。",
    "8. 如果 AI 响应不能被网页解析，点“下载 AI 原始响应”，检查字段位置，再调整模型提示词或代理格式。",
    "",
    "## 本地代理调用格式",
    "",
    "网页通过本机代理 `/api/ai-analyze` 转发请求，避免浏览器 CORS 限制。",
    "",
    "```json",
    JSON.stringify(
      {
        endpoint,
        apiKey: "<YOUR_API_KEY>",
        authMode: auth.authMode,
        extraHeaders: auth.extraHeaderNames.reduce((headers, name) => {
          headers[name] = "<HEADER_VALUE>";
          return headers;
        }, {}),
        requestBody: "<use requestBodies.maskApplication from downloaded JSON>",
      },
      null,
      2,
    ),
    "```",
    "",
    "Bearer 模式会自动发送 `Authorization: Bearer <YOUR_API_KEY>`。自定义请求头模式只发送 extraHeaders。",
    "",
    "## AI 输入材料",
    "",
    "下载的请求 JSON 会包含 4 张图：",
    "",
    "- `1. 原图`：原始夜间飞机照片。",
    "- `2. 检查图`：原图上叠加当前青色 mask 和亮色描边，用于找漏选/误选。",
    "- `3. 黑白飞机蒙版`：白色表示当前会被增亮的区域。",
    "- `4. 增亮结果`：当前处理结果。",
    "",
    "requestBodies 里有两套请求：",
    "",
    "- `outlineAnalysis`：让 AI 评价当前轮廓质量，适合调参和排错。",
    "- `maskApplication`：让 AI 返回可直接应用的轮廓/mask，适合最终自动处理。",
    "",
    "## AI 必须返回的内容",
    "",
    "最佳返回格式是最后单独输出 `PLANE_MASK_JSON`，里面给完整飞机外轮廓：",
    "",
    "```json",
    JSON.stringify(
      {
        coordinate_space: "original_pixels",
        image_width: 6000,
        image_height: 4000,
        confidence: 0.88,
        outline: [
          [720, 2080],
          [1680, 1840],
          [4320, 1920],
          [5280, 2200],
          [4320, 2440],
          [1680, 2360],
        ],
        holes: [],
      },
      null,
      2,
    ),
    "```",
    "",
    "也支持这些格式：",
    "",
    "- COCO `segmentation` 平铺坐标数组。",
    "- `mask_data_url`: data:image/png;base64,...",
    "- `mask_base64` + `mask_mime_type: image/png`。",
    "- 完整 AI 响应 JSON，只要里面嵌套了上述字段，网页会递归查找。",
    "",
    "## 严格识别要求",
    "",
    "- 不能返回矩形检测框。",
    "- 必须尽量包含机身、左右机翼、尾翼、可见发动机、可见起落架。",
    "- 不要包含天空、云、灯光、地面、跑道、建筑。",
    "- 坐标优先使用原图像素坐标，并写 `coordinate_space: original_pixels`。",
    "- 如果只按发送给 AI 的缩放图坐标返回，必须写对应的 `image_width` / `image_height`。",
    "- 如果返回黑白 mask，白色/亮色像素只能代表飞机，黑色/透明必须代表背景。",
    "",
    "## 调试顺序",
    "",
    "1. 连接失败：先看 API 地址、模型名、认证方式、额度。",
    "2. AI 有响应但网页不能应用：下载原始响应，看是否含 `PLANE_MASK_JSON`、`segmentation`、`mask_data_url` 或 `mask_base64`。",
    "3. 轮廓变成大块背景：要求模型改用黑白 PNG mask，或强调“不要天空/灯光/跑道”。",
    "4. 飞机被截断：要求模型包含翼尖、尾翼、发动机和起落架可见部分。",
    "5. 仍然不准：用同一张照片同时导出请求 JSON、返回模板、原始响应，定位是模型识别问题还是返回格式问题。",
    "",
  ].join("\n");
}

function extractAiText(data) {
  if (!data) {
    return "";
  }
  if (typeof data.output_text === "string") {
    return data.output_text.trim();
  }
  const chatText = data.choices?.[0]?.message?.content;
  if (typeof chatText === "string") {
    return chatText.trim();
  }
  if (Array.isArray(chatText)) {
    return chatText.map((part) => part.text || "").join("").trim();
  }
  if (Array.isArray(data.content)) {
    const text = data.content
      .map((part) => {
        if (typeof part === "string") {
          return part;
        }
        return part?.text || "";
      })
      .join("")
      .trim();
    if (text) {
      return text;
    }
  }
  if (Array.isArray(data.output)) {
    return data.output
      .flatMap((item) => item.content || [])
      .map((part) => part.text || part.output_text || "")
      .join("")
      .trim();
  }
  return JSON.stringify(data, null, 2);
}

function setAiStatus(message, type) {
  els.aiStatus.classList.remove("ready", "error");
  if (type) {
    els.aiStatus.classList.add(type);
  }
  els.aiStatus.textContent = message;
}

function startAiProcess(mode, message = "") {
  const flow = AI_PROCESS_FLOWS[mode] || AI_PROCESS_FLOWS.analysis;
  state.aiProcess = {
    mode,
    stage: flow[0],
    errorStage: "",
    message,
  };
  renderAiProcess();
}

function setAiProcessStage(stage, message = "") {
  state.aiProcess.stage = stage;
  if (message) {
    state.aiProcess.message = message;
  }
  renderAiProcess();
}

function finishAiProcess(message = "") {
  state.aiProcess.stage = "done";
  if (message) {
    state.aiProcess.message = message;
  }
  renderAiProcess();
}

function failAiProcess(message = "") {
  state.aiProcess.errorStage = state.aiProcess.stage;
  state.aiProcess.stage = "error";
  state.aiProcess.message = message;
  renderAiProcess();
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderAiProcess() {
  if (!els.aiProcess) {
    return;
  }
  const flow = AI_PROCESS_FLOWS[state.aiProcess.mode] || AI_PROCESS_FLOWS.analysis;
  const visibleSteps = AI_PROCESS_STEPS.filter((step) => flow.includes(step.id));
  const renderedStage = state.aiProcess.stage === "error" ? state.aiProcess.errorStage : state.aiProcess.stage;
  const stageIndex = visibleSteps.findIndex((step) => step.id === renderedStage);
  const currentIndex = stageIndex >= 0 ? stageIndex : -1;
  const activeMode =
    state.aiProcess.mode === "connection"
      ? "连接测试"
      : state.aiProcess.mode === "apply"
        ? "直接应用"
        : state.aiProcess.mode === "paste"
          ? "粘贴结果"
          : "轮廓分析";
  const message = state.aiProcess.message ? `<div class="ai-step-detail">${escapeHtml(state.aiProcess.message)}</div>` : "";
  els.aiProcess.innerHTML = [
    `<div class="ai-step-title">${escapeHtml(activeMode)}</div>`,
    message,
    ...visibleSteps.map((step, index) => {
      const stateClass =
        state.aiProcess.stage === "error" && index === currentIndex
          ? "error"
          : state.aiProcess.stage === "done" || index < currentIndex
            ? "done"
            : index === currentIndex
              ? "active"
              : "";
      return `
        <div class="ai-step ${stateClass}">
          <div class="ai-step-dot"></div>
          <div>
            <div class="ai-step-title">${escapeHtml(step.title)}</div>
            <div class="ai-step-detail">${escapeHtml(step.detail)}</div>
          </div>
        </div>
      `;
    }),
  ].join("");
}

function appendAiTrace(kind, message, detail = "") {
  const entry = {
    createdAt: new Date().toISOString(),
    kind,
    message,
    detail,
  };
  state.aiTrace.push(entry);
  if (state.aiTrace.length > 80) {
    state.aiTrace.splice(0, state.aiTrace.length - 80);
  }
  renderAiTrace();
  updateButtons();
}

function renderAiTrace() {
  if (!els.aiTrace) {
    return;
  }
  if (!state.aiTrace.length) {
    els.aiTrace.textContent = "AI 流程日志会显示在这里。";
    return;
  }
  els.aiTrace.textContent = state.aiTrace
    .slice(-20)
    .map((entry) => {
      const time = entry.createdAt.split("T")[1]?.replace("Z", "") || entry.createdAt;
      return [`${time} ${entry.kind}: ${entry.message}`, entry.detail].filter(Boolean).join("\n");
    })
    .join("\n\n");
}

function formatRatio(value) {
  return Number.isFinite(value) ? `${value.toFixed(2)}x` : "-";
}

function safeJsonParse(value) {
  if (!value) {
    return null;
  }
  try {
    return JSON.parse(value);
  } catch {
    return null;
  }
}

function updateButtons() {
  const hasImages = state.images.length > 0;
  const hasModel = Boolean(state.session);
  const item = state.images[state.currentIndex];
  const aiEndpoint = normalizeAiEndpoint(els.aiEndpoint.value.trim());
  const imageAiSupported = supportsAiImageInput(aiEndpoint);
  const hasReportableItems = state.images.some((image) =>
    ["done", "error"].includes(image.status) || image.maskQuality || image.resultCanvas,
  );
  els.processCurrent.disabled = state.busy || !hasImages || !hasModel;
  els.processAll.disabled = state.busy || !hasImages || !hasModel;
  els.downloadCurrent.disabled = state.busy || !item?.resultCanvas;
  els.downloadMask.disabled = state.busy || !item?.maskCanvas;
  els.downloadProof.disabled = state.busy || !item?.maskCanvas;
  els.downloadQualityReport.disabled = state.busy || !hasReportableItems;
  els.testAiConnection.disabled = state.aiBusy;
  els.analyzeCurrent.disabled = state.busy || state.aiBusy || !imageAiSupported || !item?.maskCanvas;
  els.applyAiOutline.disabled =
    state.busy || state.aiBusy || !imageAiSupported || !item?.maskCanvas || !item?.resultCanvas;
  els.applyAiOutline.title = imageAiSupported ? "" : buildImageUnsupportedMessage(aiEndpoint);
  els.downloadAiReport.disabled = state.busy || state.aiBusy || !item?.aiAnalysis;
  els.downloadAiRequest.disabled = state.busy || state.aiBusy || !item?.maskCanvas || !item?.resultCanvas;
  els.downloadAiProxyPayload.disabled = state.busy || state.aiBusy || !item?.maskCanvas || !item?.resultCanvas;
  els.downloadAiTrace.disabled = state.busy || state.aiBusy || state.aiTrace.length === 0;
  els.downloadAiResponseTemplate.disabled = state.busy || state.aiBusy;
  els.downloadAiResponseSchema.disabled = state.busy || state.aiBusy;
  els.downloadAiIntegrationGuide.disabled = state.busy || state.aiBusy;
  els.applyPastedAiResult.disabled = state.busy || state.aiBusy || !item?.bitmap || !els.aiPasteResult.value.trim();
  els.downloadAiRawResponse.disabled =
    state.busy || state.aiBusy || !(item?.aiRawResponse || state.aiRawResponse);
}

function setBusy(value) {
  state.busy = value;
  updateButtons();
}

function setStatus(message, type) {
  els.runtimeStatus.classList.remove("ready", "error");
  if (type === "ready") {
    els.runtimeStatus.classList.add("ready");
  }
  if (type === "error") {
    els.runtimeStatus.classList.add("error");
  }
  els.runtimeStatus.querySelector("span").textContent = message;
}

function setLog(message) {
  els.processLog.textContent = message;
}

function revokeImageUrls() {
  for (const item of state.images) {
    URL.revokeObjectURL(item.url);
  }
}

function blend(original, adjusted, alpha) {
  return original * (1 - alpha) + adjusted * alpha;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function luminance(r, g, b) {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function runMaskPixelSelfTest() {
  const width = 72;
  const height = 48;
  const source = new OffscreenCanvas(width, height);
  const sourceCtx = source.getContext("2d", { willReadFrequently: true });
  sourceCtx.fillStyle = "rgb(7, 10, 17)";
  sourceCtx.fillRect(0, 0, width, height);
  sourceCtx.fillStyle = "rgb(210, 178, 118)";
  sourceCtx.beginPath();
  sourceCtx.arc(8, 8, 2, 0, Math.PI * 2);
  sourceCtx.fill();
  sourceCtx.fillStyle = "rgb(46, 50, 58)";
  sourceCtx.fillRect(24, 20, 29, 9);

  const hardMask = new OffscreenCanvas(width, height);
  const hardCtx = hardMask.getContext("2d", { willReadFrequently: true });
  hardCtx.fillStyle = "rgb(0, 0, 0)";
  hardCtx.fillRect(0, 0, width, height);
  hardCtx.fillStyle = "rgb(255, 255, 255)";
  hardCtx.fillRect(24, 20, 29, 9);

  const feathered = featherInsideMask(hardMask, 8);
  const result = brightenImage(source, feathered, {
    strength: 1.2,
    shadowLift: 0.75,
    maxLuma: 0.55,
    contrast: 0.08,
    detailBoost: 0.35,
  });

  const originalData = sourceCtx.getImageData(0, 0, width, height).data;
  const resultData = result.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, width, height).data;
  const hardData = hardCtx.getImageData(0, 0, width, height).data;
  const featherData = feathered.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, width, height).data;

  let outsideDelta = 0;
  let insideDelta = 0;
  let featherOutside = 0;
  for (let i = 0; i < originalData.length; i += 4) {
    const delta = Math.max(
      Math.abs(resultData[i] - originalData[i]),
      Math.abs(resultData[i + 1] - originalData[i + 1]),
      Math.abs(resultData[i + 2] - originalData[i + 2]),
    );
    if (hardData[i] === 0) {
      outsideDelta = Math.max(outsideDelta, delta);
      featherOutside = Math.max(featherOutside, featherData[i]);
    } else if (featherData[i] > 0) {
      insideDelta = Math.max(insideDelta, delta);
    }
  }

  const resultPayload = {
    ok: outsideDelta === 0 && featherOutside === 0 && insideDelta > 0,
    outsideDelta,
    featherOutside,
    insideDelta,
  };
  document.documentElement.dataset.maskSelftest = JSON.stringify(resultPayload);
}

async function runAiRequestSelfTest() {
  const images = [
    { label: "1. original", image_url: "data:image/png;base64,AAAA", sentWidth: 1600, sentHeight: 900, sourceWidth: 3200, sourceHeight: 1800, scaleX: 0.5, scaleY: 0.5 },
    { label: "2. proof", image_url: "data:image/png;base64,BBBB", sentWidth: 1600, sentHeight: 900, sourceWidth: 3200, sourceHeight: 1800, scaleX: 0.5, scaleY: 0.5 },
    { label: "3. mask", image_url: "data:image/png;base64,CCCC", sentWidth: 1600, sentHeight: 900, sourceWidth: 3200, sourceHeight: 1800, scaleX: 0.5, scaleY: 0.5 },
    { label: "4. bright", image_url: "data:image/png;base64,DDDD", sentWidth: 1600, sentHeight: 900, sourceWidth: 3200, sourceHeight: 1800, scaleX: 0.5, scaleY: 0.5 },
  ];
  const responses = buildVisionAiRequest(
    "https://api.openai.com/v1/responses",
    "mock-vision",
    "check aircraft outline",
    images,
  );
  const chat = buildVisionAiRequest(
    "https://api.example.com/v1/chat/completions",
    "mock-vision",
    "check aircraft outline",
    images,
  );
  const responsesContent = responses.input?.[0]?.content || [];
  const chatContent = chat.messages?.[0]?.content || [];
  const responsesImages = responsesContent.filter((part) => part.type === "input_image");
  const chatImages = chatContent.filter((part) => part.type === "image_url");
  const mockBitmap = { width: 100, height: 50 };
  const parsedMask = parseAiPlaneMask(
    `分析：轮廓可用。\nPLANE_MASK_JSON:\n{"image_width":100,"image_height":50,"outline":[[0.1,0.2],[0.9,0.2],[0.8,0.7],[0.2,0.8]],"holes":[]}`,
    mockBitmap,
  );
  const scaledPixelMask = parseAiPlaneMask(
    `PLANE_MASK_JSON {"image_width":1000,"image_height":500,"coordinate_space":"sent_image_pixels","outline":[[100,100],[900,100],[800,350],[200,400]]}`,
    { width: 4000, height: 2000 },
  );
  const nestedSegmentationMask = parseAiPlaneMask(
    `{"data":{"predictions":[{"label":"airplane","original_width":200,"original_height":100,"segmentation":[20,20,180,20,160,80,40,80]}]}}`,
    { width: 200, height: 100 },
  );
  const pastedResponseMask = parseAiPlaneMaskFromPastedResult(
    JSON.stringify({
      output_text:
        '结论：可用\nPLANE_MASK_JSON {"coordinate_space":"normalized","outline":[[0.2,0.2],[0.8,0.2],[0.7,0.7],[0.3,0.8]]}',
    }),
    { width: 300, height: 150 },
  ).aiOutline;
  const tinyMask = new OffscreenCanvas(4, 4);
  const tinyMaskCtx = tinyMask.getContext("2d");
  tinyMaskCtx.fillStyle = "black";
  tinyMaskCtx.fillRect(0, 0, 4, 4);
  tinyMaskCtx.fillStyle = "white";
  tinyMaskCtx.fillRect(1, 1, 2, 2);
  const maskDataUrl = await canvasToDataUrl(tinyMask);
  const pastedMaskImage = await parseAiMaskFromPastedResult(
    JSON.stringify({ mask_data_url: maskDataUrl }),
    { width: 8, height: 8 },
  );
  const pastedMaskPixels = pastedMaskImage.maskCanvas
    ? countHardMaskCanvasPixels(pastedMaskImage.maskCanvas, { width: 8, height: 8 })
    : 0;
  const responseMaskImage = await parseAiMaskFromResponsePayload(
    { output_text: JSON.stringify({ mask_data_url: maskDataUrl }) },
    "",
    { width: 8, height: 8 },
  );
  const responseMaskPixels = responseMaskImage.maskCanvas
    ? countHardMaskCanvasPixels(responseMaskImage.maskCanvas, { width: 8, height: 8 })
    : 0;
  const maskBase64 = maskDataUrl.split(",")[1] || "";
  const responseBase64MaskImage = await parseAiMaskFromResponsePayload(
    { result: { mask_base64: maskBase64, mask_mime_type: "image/png" } },
    "",
    { width: 8, height: 8 },
  );
  const responseBase64MaskPixels = responseBase64MaskImage.maskCanvas
    ? countHardMaskCanvasPixels(responseBase64MaskImage.maskCanvas, { width: 8, height: 8 })
    : 0;
  const responseTemplate = buildAiResponseTemplate(300, 150);
  const responseSchema = buildAiResponseSchema();
  const rawResponseSnapshot = buildAiRawResponseSnapshot({
    endpoint: "https://api.example.test/v1/responses",
    model: "mock-vision",
    responseStatus: 200,
    proxyPayload: {
      ok: true,
      data: { result: { mask_base64: maskBase64, segmentation: [1, 1, 2, 1, 2, 2] } },
    },
    extractedText: "",
    requestKind: "selftest",
  });
  const exportPayload = buildAiRequestExportPayload(
    {
      file: { name: "selftest.jpg" },
      bitmap: { width: 3200, height: 1800 },
      maskCanvas: {},
      resultCanvas: {},
      maskQuality: null,
    },
    "https://api.openai.com/v1/responses",
    "mock-vision",
    images,
  );
  const integrationGuide = buildAiIntegrationGuide();
  const proxyTestPayload = buildAiProxyTestPayload(exportPayload, "maskApplication");
  const badAiMask = new OffscreenCanvas(100, 50);
  const badAiMaskCtx = badAiMask.getContext("2d");
  badAiMaskCtx.fillStyle = "white";
  badAiMaskCtx.fillRect(0, 0, 100, 50);
  let rejectedBadAiMask = false;
  try {
    applyAiMaskCanvasToItem({ bitmap: { width: 100, height: 50 } }, badAiMask, "selftest-bad-ai");
  } catch (error) {
    rejectedBadAiMask =
      String(error.message || error).includes("严格质量检查") &&
      String(error.message || error).includes("覆盖过大");
  }
  appendAiTrace("selftest", "AI trace selftest", "trace-ok");
  const traceSelftest =
    state.aiTrace.some((entry) => entry.kind === "selftest" && entry.detail === "trace-ok") &&
    els.aiTrace.textContent.includes("AI trace selftest");
  const resultPayload = {
    ok:
      responses.model === "mock-vision" &&
      chat.model === "mock-vision" &&
      responsesContent[0]?.type === "input_text" &&
      chatContent[0]?.type === "text" &&
      responsesImages.length === 4 &&
      chatImages.length === 4 &&
      responsesImages[2]?.image_url === "data:image/png;base64,CCCC" &&
      chatImages[3]?.image_url?.url === "data:image/png;base64,DDDD" &&
      parsedMask?.polygons?.[0]?.[0]?.[0] === 10 &&
      parsedMask?.polygons?.[0]?.[2]?.[1] === 35 &&
      scaledPixelMask?.polygons?.[0]?.[0]?.[0] === 400 &&
      scaledPixelMask?.polygons?.[0]?.[2]?.[1] === 1400 &&
      nestedSegmentationMask?.polygons?.[0]?.length === 4 &&
      nestedSegmentationMask?.polygons?.[0]?.[1]?.[0] === 180 &&
      pastedResponseMask?.polygons?.[0]?.[0]?.[0] === 60 &&
      pastedResponseMask?.polygons?.[0]?.[3]?.[1] === 120 &&
      pastedMaskPixels > 0 &&
      pastedMaskPixels < 64 &&
      responseMaskPixels === pastedMaskPixels &&
      responseMaskImage.source.includes("api-response") &&
      responseBase64MaskPixels === pastedMaskPixels &&
      responseTemplate.supported_response_examples.polygon_outline.image_width === 300 &&
      Array.isArray(responseTemplate.supported_response_examples.coco_segmentation.segmentation) &&
      Boolean(responseTemplate.supported_response_examples.mask_data_url.mask_data_url) &&
      Boolean(responseTemplate.supported_response_examples.mask_base64.mask_base64) &&
      responseSchema.title === "AI Plane Brightener Plane Mask Response" &&
      responseSchema.additionalProperties === false &&
      Array.isArray(responseSchema.required) &&
      responseSchema.required.includes("analysis_summary") &&
      responseSchema.required.includes("kind") &&
      responseSchema.required.includes("mask_base64") &&
      Boolean(responseSchema.properties.outline) &&
      Boolean(responseSchema.properties.mask_base64) &&
      rawResponseSnapshot.parsed.hasMaskBase64 &&
      rawResponseSnapshot.parsed.hasSegmentation &&
      exportPayload.requestBody === exportPayload.requestBodies.outlineAnalysis &&
      exportPayload.responseSchema.title === responseSchema.title &&
      exportPayload.prompts.maskApplication.includes("PLANE_MASK_JSON") &&
      exportPayload.requestBodies.maskApplication.input?.[0]?.content?.[0]?.text.includes("PLANE_MASK_JSON") &&
      exportPayload.images.length === 4 &&
      exportPayload.auth.authMode === "bearer" &&
      Array.isArray(exportPayload.auth.extraHeaderNames) &&
      integrationGuide.includes("requestBodies.maskApplication") &&
      integrationGuide.includes("responseSchema") &&
      integrationGuide.includes("/api/ai-analyze") &&
      integrationGuide.includes("PLANE_MASK_JSON") &&
      !integrationGuide.includes("test-key") &&
      proxyTestPayload.proxyUrl === "/api/ai-analyze" &&
      proxyTestPayload.requestKind === "maskApplication" &&
      proxyTestPayload.requestBody === exportPayload.requestBodies.maskApplication &&
      proxyTestPayload.apiKey === "<PASTE_API_KEY_HERE>" &&
      rejectedBadAiMask &&
      traceSelftest &&
      !JSON.stringify(exportPayload).includes("apiKey") &&
      !JSON.stringify(rawResponseSnapshot).includes("apiKey"),
    responsesImageCount: responsesImages.length,
    chatImageCount: chatImages.length,
    responsesTextType: responsesContent[0]?.type || "",
    chatTextType: chatContent[0]?.type || "",
    parsedPolygonPoints: parsedMask?.polygons?.[0]?.length || 0,
    scaledPixelFirstX: scaledPixelMask?.polygons?.[0]?.[0]?.[0] ?? null,
    nestedSegmentationPoints: nestedSegmentationMask?.polygons?.[0]?.length || 0,
    pastedResponsePoints: pastedResponseMask?.polygons?.[0]?.length || 0,
    pastedMaskPixels,
    responseMaskPixels,
    responseBase64MaskPixels,
    responseTemplateFormats: Object.keys(responseTemplate.supported_response_examples).length,
    responseSchemaRequiredFields: responseSchema.required.length,
    rawResponseHasMaskBase64: rawResponseSnapshot.parsed.hasMaskBase64,
    dualRequestBodies: Object.keys(exportPayload.requestBodies || {}).length,
    exportHasMaskApplication: Boolean(exportPayload.requestBodies?.maskApplication),
    exportAuthMode: exportPayload.auth.authMode,
    integrationGuideHasProxy: integrationGuide.includes("/api/ai-analyze"),
    integrationGuideHasSchema: integrationGuide.includes("responseSchema"),
    proxyPayloadKind: proxyTestPayload.requestKind,
    rejectedBadAiMask,
    traceSelftest,
  };
  document.documentElement.dataset.aiSelftest = JSON.stringify(resultPayload);
}

function countHardMaskCanvasPixels(maskCanvas, bitmap) {
  const data = maskCanvas
    .getContext("2d", { willReadFrequently: true })
    .getImageData(0, 0, bitmap.width, bitmap.height).data;
  let count = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i] >= 128) {
      count += 1;
    }
  }
  return count;
}

window.__AI_PLANE_BRIGHTENER_TESTS__ = Object.freeze({
  featherInsideMask,
  brightenImage,
  parseAiPlaneMask,
  parseAiPlaneMaskFromPastedResult,
  parseAiMaskFromPastedResult,
  parseAiMaskFromResponsePayload,
  maskDataUrlToHardMaskCanvas,
  buildAiResponseTemplate,
  buildAiResponseSchema,
  buildAiRawResponseSnapshot,
  buildAiRequestExportPayload,
  buildAiProxyTestPayload,
  buildAiIntegrationGuide,
  assertAiAppliedMaskQuality,
  appendAiTrace,
  applyParsedAiMaskToItem,
  applyAiOutlineToItem,
  applyAiMaskCanvasToItem,
});



