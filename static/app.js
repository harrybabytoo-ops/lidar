import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { FBXLoader } from "three/addons/loaders/FBXLoader.js";
import { ColladaLoader } from "three/addons/loaders/ColladaLoader.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";

// ── Colormaps ─────────────────────────────────────────────────────────────────
const COLORMAPS = {
  Turbo: [
    [0.190,0.072,0.232],[0.125,0.212,0.496],[0.044,0.345,0.643],
    [0.007,0.467,0.693],[0.012,0.579,0.701],[0.059,0.680,0.659],
    [0.148,0.769,0.576],[0.266,0.843,0.462],[0.400,0.899,0.338],
    [0.545,0.931,0.220],[0.688,0.930,0.133],[0.812,0.886,0.083],
    [0.918,0.807,0.090],[0.980,0.698,0.121],[0.990,0.561,0.124],
    [0.948,0.404,0.093],[0.851,0.249,0.059],[0.697,0.107,0.026],
  ],
  Viridis: [
    [0.267,0.005,0.329],[0.283,0.130,0.449],[0.253,0.265,0.530],
    [0.207,0.372,0.553],[0.164,0.472,0.558],[0.128,0.567,0.551],
    [0.135,0.659,0.517],[0.208,0.749,0.447],[0.373,0.822,0.344],
    [0.588,0.877,0.204],[0.796,0.902,0.100],[0.993,0.906,0.144],
  ],
  Jet: [
    [0.000,0.000,0.500],[0.000,0.000,1.000],[0.000,0.500,1.000],
    [0.000,1.000,1.000],[0.500,1.000,0.500],[1.000,1.000,0.000],
    [1.000,0.500,0.000],[1.000,0.000,0.000],[0.500,0.000,0.000],
  ],
  Plasma: [
    [0.050,0.030,0.528],[0.224,0.018,0.583],[0.365,0.011,0.617],
    [0.491,0.011,0.629],[0.611,0.040,0.614],[0.722,0.110,0.573],
    [0.819,0.196,0.507],[0.898,0.296,0.427],[0.955,0.413,0.338],
    [0.988,0.546,0.249],[0.996,0.690,0.163],[0.980,0.839,0.098],
  ],
  Hot: [
    [0.000,0.000,0.000],[0.500,0.000,0.000],[1.000,0.000,0.000],
    [1.000,0.500,0.000],[1.000,1.000,0.000],[1.000,1.000,1.000],
  ],
};

function sampleColormap(t, name) {
  const lut = COLORMAPS[name] || COLORMAPS.Turbo;
  t = Math.max(0, Math.min(1, t));
  const pos = t * (lut.length - 1);
  const lo = Math.floor(pos), hi = Math.min(lo + 1, lut.length - 1), f = pos - lo;
  return [lut[lo][0]+(lut[hi][0]-lut[lo][0])*f, lut[lo][1]+(lut[hi][1]-lut[lo][1])*f, lut[lo][2]+(lut[hi][2]-lut[lo][2])*f];
}

// ── Built-in sensor geometries ────────────────────────────────────────────────
const MAT_BODY  = new THREE.MeshStandardMaterial({ color:0x2c2c2c, roughness:0.45, metalness:0.7 });
const MAT_DARK  = new THREE.MeshStandardMaterial({ color:0x1a1a1a, roughness:0.6,  metalness:0.5 });
const MAT_GLASS = new THREE.MeshStandardMaterial({ color:0x335566, roughness:0.1,  metalness:0.2, transparent:true, opacity:0.55 });
const MAT_LED   = new THREE.MeshStandardMaterial({ color:0x58a6ff, roughness:0.2,  metalness:0.5, emissive:0x003366 });

function mk(geo, mat) { return new THREE.Mesh(geo, mat); }

function buildSpinnerLidar({ r, h, bandH, bandY, color }) {
  const g = new THREE.Group();
  const mat = MAT_BODY.clone(); mat.color.setHex(color);
  // Build in native Z-up coordinates (cylinder axis along +Z)
  const body = mk(new THREE.CylinderGeometry(r, r, h, 48), mat);
  body.rotation.x = Math.PI / 2;
  g.add(body);
  const top = mk(new THREE.CylinderGeometry(r*0.85, r*0.9, h*0.08, 48), mat);
  top.rotation.x = Math.PI / 2;
  top.position.z = h/2 + h*0.04; g.add(top);
  const band = mk(new THREE.CylinderGeometry(r+0.001, r+0.001, bandH, 48, 1, true), MAT_GLASS.clone());
  band.rotation.x = Math.PI / 2;
  band.position.z = bandY; g.add(band);
  const base = mk(new THREE.CylinderGeometry(r*0.7, r*0.7, h*0.06, 32), MAT_DARK.clone());
  base.rotation.x = Math.PI / 2;
  base.position.z = -h/2 - h*0.03; g.add(base);
  return g;
}

function buildSolidStateLidar({ w, d, h, color }) {
  // Native LiDAR Z-up coordinates: +X forward (aperture), +Y left (width), +Z up (height)
  const g = new THREE.Group();
  const mat = MAT_BODY.clone(); mat.color.setHex(color);
  g.add(mk(new THREE.BoxGeometry(d, w, h), mat));
  const ap = mk(new THREE.BoxGeometry(d*0.04, w*0.72, h*0.55), MAT_GLASS.clone());
  ap.position.x = d/2 + 0.001; g.add(ap);
  const brk = mk(new THREE.BoxGeometry(d*0.5, w*0.4, h*0.15), MAT_DARK.clone());
  brk.position.set(0, 0, -h/2 - h*0.075); g.add(brk);
  const led = mk(new THREE.SphereGeometry(0.003, 8, 8), MAT_LED.clone());
  led.position.set(d/2 + 0.003, w*0.42, h*0.35); g.add(led);
  return g;
}

function buildIPhoneProLidar() {
  const root = new THREE.Group();
  const g = new THREE.Group();
  // Titanium frame body (approx 71.5mm x 149.6mm x 8.25mm)
  const frameMat = new THREE.MeshStandardMaterial({ color: 0x3a3d42, roughness: 0.35, metalness: 0.8 });
  const backMat  = new THREE.MeshStandardMaterial({ color: 0x25282e, roughness: 0.5,  metalness: 0.4 });
  const bumpMat  = new THREE.MeshStandardMaterial({ color: 0x1e2026, roughness: 0.3,  metalness: 0.5 });
  const lensMat  = new THREE.MeshStandardMaterial({ color: 0x0d131a, roughness: 0.1,  metalness: 0.9 });
  const lidarMat = new THREE.MeshStandardMaterial({ color: 0x0b0f14, roughness: 0.08, metalness: 0.85, emissive: 0x082238 });

  g.add(mk(new THREE.BoxGeometry(0.0715, 0.1496, 0.00825), frameMat));
  const backPlate = mk(new THREE.BoxGeometry(0.068, 0.146, 0.001), backMat);
  backPlate.position.z = 0.0042;
  g.add(backPlate);

  // Camera plateau (top-left on back)
  const bump = mk(new THREE.BoxGeometry(0.036, 0.038, 0.003), bumpMat);
  bump.position.set(-0.014, 0.050, 0.0056);
  g.add(bump);

  // Three Pro camera lenses
  const lensGeo = new THREE.CylinderGeometry(0.0068, 0.0068, 0.0022, 24);
  lensGeo.rotateX(Math.PI / 2);
  [[-0.023, 0.059], [-0.023, 0.041], [-0.006, 0.050]].forEach(([x, y]) => {
    const l = mk(lensGeo.clone(), lensMat.clone());
    l.position.set(x, y, 0.0076);
    g.add(l);
  });

  // dToF LiDAR Scanner sensor (bottom-right of camera bump)
  const lidarGeo = new THREE.CylinderGeometry(0.0036, 0.0036, 0.0015, 20);
  lidarGeo.rotateX(Math.PI / 2);
  const lidar = mk(lidarGeo, lidarMat);
  lidar.position.set(-0.006, 0.037, 0.0073);
  g.add(lidar);

  g.rotation.x = Math.PI / 2;
  root.add(g);
  return root;
}

const BUILTIN_SENSORS = {
  "hesai-pandar40": { label:"Hesai Pandar40P",  make(){ return buildSpinnerLidar({r:0.0475,h:0.070,bandH:0.032,bandY:0.005,color:0x282828}); }},
  "hesai-pandar64": { label:"Hesai Pandar64",   make(){ return buildSpinnerLidar({r:0.058, h:0.072,bandH:0.038,bandY:0.002,color:0x282828}); }},
  "hesai-xt32":     { label:"Hesai XT32",        make(){ return buildSpinnerLidar({r:0.0515,h:0.068,bandH:0.034,bandY:0.000,color:0x303030}); }},
  "hesai-at128":    { label:"Hesai AT128",        make(){ return buildSolidStateLidar({w:0.204,d:0.100,h:0.035,color:0x222222}); }},
  "hesai-ot128":    { label:"Hesai OT128",        make(){ return buildSpinnerLidar({r:0.0575,h:0.100,bandH:0.046,bandY:0.008,color:0x252525}); }},
  "hesai-falcon":   { label:"Hesai Falcon",       make(){ return buildSolidStateLidar({w:0.155,d:0.076,h:0.060,color:0x1e1e1e}); }},
  "rs-emx":         { label:"Robosense RS-LiDAR-EMX", make(){ return buildSolidStateLidar({w:0.120,d:0.080,h:0.030,color:0x161920}); }},
  "rs-16":          { label:"Robosense RS-16",    make(){ return buildSpinnerLidar({r:0.0515,h:0.087,bandH:0.044,bandY:-0.004,color:0x1c1c1c}); }},
  "rs-32":          { label:"Robosense RS-32",    make(){ return buildSpinnerLidar({r:0.0515,h:0.090,bandH:0.048,bandY:-0.002,color:0x1c1c1c}); }},
  "rs-helios":      { label:"Robosense RS-Helios",make(){ return buildSpinnerLidar({r:0.058, h:0.096,bandH:0.052,bandY:0.000,color:0x1c1c1c}); }},
  "rs-m1":          { label:"Robosense RS-M1",   make(){ return buildSolidStateLidar({w:0.120,d:0.056,h:0.040,color:0x1a1a1a}); }},
  "huawei-mdc":     { label:"Huawei MDC LiDAR",  make(){ return buildSolidStateLidar({w:0.140,d:0.056,h:0.035,color:0x1a1a1a}); }},
  "apple-iphone-pro": { label:"Apple iPhone Pro LiDAR", make(){ return buildIPhoneProLidar(); }},
};

// ── Scene setup ───────────────────────────────────────────────────────────────
const container = document.getElementById("viewport-canvas");
const placeholder = document.getElementById("plot-placeholder");

// ★ No preserveDrawingBuffer — eliminates flicker; screenshot force-renders before toDataURL
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x090d13);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
container.appendChild(renderer.domElement);

// CSS2D label renderer (for measurement annotations)
const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.style.cssText = "position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none;";
container.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(55, 1, 0.001, 5000);
// Standard LiDAR / ROS Z-up coordinate system: +X forward, +Y left, +Z up
camera.up.set(0, 0, 1);
camera.position.set(-15, -12, 10);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.screenSpacePanning = true;
controls.enableRotate = true;
controls.rotateSpeed = 0.85;
controls.minPolarAngle = 0.001;
controls.maxPolarAngle = Math.PI - 0.001;
controls.minAzimuthAngle = -Infinity;
controls.maxAzimuthAngle = Infinity;
controls.minDistance = 0.05;
controls.maxDistance = 2000;
controls.autoRotateSpeed = 1.0;

// ★ Dirty-flag: only render when something changes
let needsRender = true;
function markDirty() { needsRender = true; }
controls.addEventListener("change", markDirty);

// Lights (Z-up)
scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(40, 30, 80); sun.castShadow = true; scene.add(sun);
const fill = new THREE.DirectionalLight(0x88aaff, 0.4);
fill.position.set(-30, -40, 20); scene.add(fill);
const back = new THREE.DirectionalLight(0xffeecc, 0.25);
back.position.set(0, -30, -25); scene.add(back);

// Ground grid lies on XY plane (Z = 0)
const gridHelper = new THREE.GridHelper(200, 40, 0x1e2a38, 0x161e26);
gridHelper.rotation.x = Math.PI / 2;
scene.add(gridHelper);
const axesHelper = new THREE.AxesHelper(0.5);
scene.add(axesHelper);

const axisLabelsGroup = new THREE.Group();
[
  ["+X", [0.58, 0, 0], "#f87171"],
  ["+Y", [0, 0.58, 0], "#4ade80"],
  ["+Z", [0, 0, 0.58], "#60a5fa"],
].forEach(([txt, pos, color]) => {
  const el = document.createElement("div");
  el.className = "axis-tip-label";
  el.style.color = color;
  el.textContent = txt;
  const obj = new CSS2DObject(el);
  obj.position.set(pos[0], pos[1], pos[2]);
  axisLabelsGroup.add(obj);
});
scene.add(axisLabelsGroup);

// Resize
const resizeObs = new ResizeObserver(() => {
  const w = container.clientWidth, h = container.clientHeight;
  renderer.setSize(w, h);
  labelRenderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  markDirty();
});
resizeObs.observe(container);
{
  const w = container.clientWidth, h = container.clientHeight;
  renderer.setSize(w, h); labelRenderer.setSize(w, h);
  camera.aspect = w / h; camera.updateProjectionMatrix();
}

// ── State ─────────────────────────────────────────────────────────────────────
let pointCloud  = null;
let cloudData   = null;
let cloudRadius = 10;
let sensorModel = null;
let colorMode   = "height";
let modelOpacity = 1.0;
let modelScaleExp = 0;

// ── DOM refs ──────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const fileInput          = $("file-input");
const dropzone           = $("dropzone");
const fileNameDisplay    = $("file-selected-name");
const submitButton       = $("submit-button");
const maxPointsInput     = $("max-points");
const maxPointsVal       = $("max-points-val");
const pointSizeInput     = $("point-size");
const pointSizeVal       = $("point-size-val");
const colorscaleSelect   = $("colorscale-select");
const colorModeGroup     = $("color-mode-group");
const btnModeRgb         = $("btn-mode-rgb");
const btnModeIntensity   = $("btn-mode-intensity");
const btnModeRing        = $("btn-mode-ring");
const liveVendorSelect   = $("live-vendor-select");
const liveModelSelect    = $("live-model-select");
const liveRsOptions      = $("live-robosense-options");
const liveRsMode         = $("live-rs-mode");
const liveRsMsop         = $("live-rs-msop");
const liveRsDifop        = $("live-rs-difop");
const rsNetStatusEl      = $("rs-net-status");
const liveIPhoneOptions  = $("live-iphone-options");
const liveIPhoneMode     = $("live-iphone-mode");
const iphoneMobileUrlEl  = $("iphone-mobile-url");
const iphonePushUrlEl    = $("iphone-push-url");
const btnCopyIPhoneUrl   = $("btn-copy-iphone-url");
const liveFpsRange       = $("live-fps-range");
const liveFpsVal         = $("live-fps-val");
const liveDot            = $("live-dot");
const liveStateText      = $("live-state-text");
const liveFpsDisplay     = $("live-fps");
const liveCapsEl         = $("live-caps");
const btnLiveConnect     = $("btn-live-connect");
const btnLiveDisconnect  = $("btn-live-disconnect");
const btnLiveToggle      = $("btn-live-toggle-stream");
const btnLiveExportPly   = $("btn-live-export-ply");
const btnPlaySamples     = $("btn-play-samples");
const demoBanner         = $("demo-banner");
const demoTitleEl        = $("demo-title");
const demoIndexEl        = $("demo-index");
const btnDemoPrev        = $("btn-demo-prev");
const btnDemoPause       = $("btn-demo-pause");
const btnDemoNext        = $("btn-demo-next");
const toggleGrid         = $("toggle-grid");
const toggleRotate       = $("toggle-rotate");
const btnScreenshot      = $("btn-screenshot");
const btnResetCamera     = $("btn-reset-camera");
const topbarInfo         = $("topbar-info");
const statsEl            = $("stats");
const statusText         = $("status-text");
const statusFile         = $("status-file");
const statusPoints       = $("status-points");
const statusModel        = $("status-model");
const builtinSelect      = $("builtin-model-select");
const modelFileInput     = $("model-file-input");
const modelDropzone      = $("model-dropzone");
const modelFileName      = $("model-file-name");
const toggleModel        = $("toggle-model");
const modelOpacityInput  = $("model-opacity");
const modelOpacityVal    = $("model-opacity-val");
const modelScaleInput    = $("model-scale");
const modelScaleVal      = $("model-scale-val");
const btnClearModel      = $("btn-clear-model");
const modelLoading       = $("model-loading");
const modelLoadingText   = $("model-loading-text");
const btnMeasurePick     = $("btn-measure-pick");
const btnMeasureDist     = $("btn-measure-distance");
const btnMeasureAngle    = $("btn-measure-angle");
const btnMeasureBbox     = $("btn-measure-bbox");
const btnMeasureClear    = $("btn-measure-clear");
const measureHint        = $("measure-hint");
const pickDetailCard     = $("pick-detail-card");
const measureResults     = $("measure-results");

// ── Point cloud file events ───────────────────────────────────────────────────
["dragenter","dragover"].forEach(e => dropzone.addEventListener(e, ev => { ev.preventDefault(); dropzone.classList.add("is-dragover"); }));
["dragleave","drop"].forEach(e => dropzone.addEventListener(e, ev => { ev.preventDefault(); dropzone.classList.remove("is-dragover"); }));
dropzone.addEventListener("drop", ev => { const f = ev.dataTransfer.files[0]; if (f) { fileInput.files = ev.dataTransfer.files; onCloudFileSelected(f.name); } });
fileInput.addEventListener("change", () => { if (fileInput.files[0]) onCloudFileSelected(fileInput.files[0].name); });

function onCloudFileSelected(name) {
  fileNameDisplay.textContent = name;
  fileNameDisplay.style.display = "block";
  submitButton.disabled = false;
  statusFile.textContent = name;
}

submitButton.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) return;
  stopDemoLoop({ hideBanner: true });
  stopLivePolling();
  submitButton.disabled = true;
  setStatus("正在解析点云…");
  const payload = new FormData();
  payload.append("file", file);
  payload.append("max_points", maxPointsInput.value);
  try {
    const resp = await fetch("/api/preview", { method:"POST", body:payload });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "预览失败");
    cloudData = data;
    placeholder.style.display = "none";
    updateColorModeButtons(data);
    buildPointCloud(data);
    renderStats(data);
    topbarInfo.textContent = `${data.filename}  ·  ${fmt(data.point_count)} 点  ·  ${data.format}`;
    statusPoints.textContent = `${fmt(data.preview_count)} 点（预览）`;
    btnScreenshot.disabled = false;
    setStatus("点云已加载");
  } catch (err) {
    setStatus("错误：" + err.message, true);
    statsEl.innerHTML = statRow("错误", err.message);
  } finally {
    submitButton.disabled = false;
  }
});

// ── Slider / control events ───────────────────────────────────────────────────
maxPointsInput.addEventListener("input", () => { maxPointsVal.textContent = Number(maxPointsInput.value).toLocaleString("zh-CN"); });

pointSizeInput.addEventListener("input", () => {
  pointSizeVal.textContent = pointSizeInput.value;
  if (pointCloud) { pointCloud.material.size = getPointWorldSize(); markDirty(); }
});

colorscaleSelect.addEventListener("change", () => { if (cloudData) { rebuildPointColors(); markDirty(); } });

toggleGrid.addEventListener("change", () => {
  gridHelper.visible = axesHelper.visible = axisLabelsGroup.visible = toggleGrid.checked;
  markDirty();
});

toggleRotate.addEventListener("change", () => {
  controls.autoRotate = toggleRotate.checked;
  demoAutoRotateOn = false;
  markDirty();
});

btnScreenshot.addEventListener("click", () => {
  renderer.render(scene, camera);          // force render before toDataURL
  const url = renderer.domElement.toDataURL("image/png");
  Object.assign(document.createElement("a"), { href:url, download:`lidar-${Date.now()}.png` }).click();
});

btnResetCamera.addEventListener("click", () => fitCamera());

document.querySelectorAll(".btn-cam").forEach(btn => btn.addEventListener("click", () => setCameraPreset(btn.dataset.view)));

// Color mode
colorModeGroup.addEventListener("click", e => {
  const btn = e.target.closest(".btn-mode");
  if (!btn || btn.disabled) return;
  colorModeGroup.querySelectorAll(".btn-mode").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  colorMode = btn.dataset.mode;
  $("colorscale-group").style.display = (colorMode === "rgb" || colorMode === "flat") ? "none" : "";
  if (cloudData) { rebuildPointColors(); markDirty(); }
});

function updateColorModeButtons(data) {
  btnModeRgb.disabled       = !data.has_color;
  btnModeIntensity.disabled = !data.has_intensity;
  if (btnModeRing) btnModeRing.disabled = !data.has_ring;
  if (
    (colorMode==="rgb" && !data.has_color) ||
    (colorMode==="intensity" && !data.has_intensity) ||
    (colorMode==="ring" && !data.has_ring)
  ) {
    colorMode = "height";
    colorModeGroup.querySelectorAll(".btn-mode").forEach(b => b.classList.toggle("active", b.dataset.mode==="height"));
    $("colorscale-group").style.display = "";
  }
}

// ── 3D Model events ───────────────────────────────────────────────────────────
builtinSelect.addEventListener("change", () => {
  const key = builtinSelect.value;
  clearModel();
  if (!key) {
    statusModel.textContent = "无模型";
    updateEmptyViewportState();
    return;
  }
  const spec = BUILTIN_SENSORS[key];
  if (!spec) return;
  sensorModel = spec.make();
  scene.add(sensorModel);
  applyModelSettings();
  if (!pointCloud) fitCamera();
  statusModel.textContent = spec.label;
  placeholder.style.display = "none";
  btnScreenshot.disabled = false;
  modelFileInput.value = "";
  modelFileName.style.display = "none";
  setStatus("传感器模型已加载");
  markDirty();
});

["dragenter","dragover"].forEach(e => modelDropzone.addEventListener(e, ev => { ev.preventDefault(); modelDropzone.classList.add("is-dragover"); }));
["dragleave","drop"].forEach(e => modelDropzone.addEventListener(e, ev => { ev.preventDefault(); modelDropzone.classList.remove("is-dragover"); }));
modelDropzone.addEventListener("drop", ev => { const f = ev.dataTransfer.files[0]; if (f) { modelFileInput.files = ev.dataTransfer.files; uploadAndLoadModel(f); } });
modelFileInput.addEventListener("change", () => { const f = modelFileInput.files[0]; if (f) uploadAndLoadModel(f); });

async function uploadAndLoadModel(file) {
  showModelLoading(`上传 ${file.name}…`);
  modelFileName.textContent = file.name;
  modelFileName.style.display = "block";
  const fd = new FormData(); fd.append("model", file);
  try {
    const resp = await fetch("/api/upload-model", { method:"POST", body:fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "上传失败");
    showModelLoading(`加载 ${file.name}…`);
    await loadModelFromUrl(data.url, file.name);
    builtinSelect.value = "";
    statusModel.textContent = file.name;
    setStatus("3D 模型已加载");
    markDirty();
  } catch (err) {
    setStatus("模型加载失败：" + err.message, true);
    modelFileName.textContent = "加载失败：" + err.message;
  } finally {
    hideModelLoading();
  }
}

async function loadModelFromUrl(url, filename) {
  const ext = filename.split(".").pop().toLowerCase();
  clearModel();
  return new Promise((resolve, reject) => {
    const onLoad = (obj) => {
      let root = obj.scene ?? obj.object ?? obj;
      if (root instanceof THREE.BufferGeometry) {
        root = new THREE.Mesh(root, new THREE.MeshStandardMaterial({ color:0x888888, roughness:0.5, metalness:0.3 }));
      }
      root.traverse(c => { if (c.isMesh && !c.material) c.material = new THREE.MeshStandardMaterial({ color:0x888888, roughness:0.5 }); });
      autoNormalizeModel(root);
      sensorModel = new THREE.Group(); sensorModel.add(root);
      scene.add(sensorModel);
      applyModelSettings();
      if (!pointCloud) fitCamera();
      placeholder.style.display = "none";
      btnScreenshot.disabled = false;
      resolve();
    };
    const onError = e => reject(new Error(`加载失败：${e.message || e}`));
    if (ext==="glb"||ext==="gltf") new GLTFLoader().load(url, onLoad, undefined, onError);
    else if (ext==="obj")  new OBJLoader().load(url, onLoad, undefined, onError);
    else if (ext==="stl")  new STLLoader().load(url, onLoad, undefined, onError);
    else if (ext==="fbx")  new FBXLoader().load(url, onLoad, undefined, onError);
    else if (ext==="dae")  new ColladaLoader().load(url, onLoad, undefined, onError);
    else if (ext==="ply")  new PLYLoader().load(url, geo => {
      geo.computeVertexNormals();
      onLoad(geo.index
        ? new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color:0x888888, roughness:0.5, metalness:0.3 }))
        : new THREE.Points(geo, new THREE.PointsMaterial({ size:0.02, vertexColors:!!geo.attributes.color })));
    }, undefined, onError);
    else if (ext==="stp"||ext==="step") loadStepModel(url).then(onLoad).catch(onError);
    else reject(new Error(`不支持的模型格式 .${ext}`));
  });
}

/** STP/STEP via occt-import-js (OpenCASCADE WASM) */
async function loadStepModel(url) {
  if (typeof occtimportjs === "undefined") throw new Error("occt-import-js 未加载，请检查网络连接后刷新页面");
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`下载失败 (${resp.status})`);
  const buffer = await resp.arrayBuffer();
  if (!loadStepModel._occt) {
    showModelLoading("初始化 OpenCASCADE WASM（首次约需 5–10 秒）…");
    loadStepModel._occt = await occtimportjs({ locateFile: p => `https://unpkg.com/occt-import-js@0.0.22/dist/${p}` });
    showModelLoading("解析 STEP 文件…");
  }
  const result = loadStepModel._occt.ReadStepFile(new Uint8Array(buffer), null);
  if (!result?.meshes?.length) throw new Error("STEP 文件解析成功但未找到网格，请确认文件含实体几何");
  const group = new THREE.Group();
  for (const mesh of result.meshes) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(mesh.attributes.position.array), 3));
    if (mesh.attributes.normal) geo.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(mesh.attributes.normal.array), 3));
    if (mesh.index) geo.setIndex(new THREE.BufferAttribute(new Uint32Array(mesh.index.array), 1));
    if (!mesh.attributes.normal) geo.computeVertexNormals();
    const color = mesh.color ? new THREE.Color(...mesh.color).getHex() : 0x7a8a9a;
    group.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color, roughness:0.4, metalness:0.55, side:THREE.DoubleSide })));
  }
  return group;
}

function autoNormalizeModel(root) {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z);
  const scaleFactor = maxDim > 0 ? 1.0 / maxDim : 1.0;
  root.scale.multiplyScalar(scaleFactor);
  root.updateMatrixWorld(true);
  const scaledBox = new THREE.Box3().setFromObject(root);
  const center = scaledBox.getCenter(new THREE.Vector3());
  root.position.sub(center);
}

toggleModel.addEventListener("change", () => { if (sensorModel) { sensorModel.visible = toggleModel.checked; markDirty(); } });

modelOpacityInput.addEventListener("input", () => {
  modelOpacity = Number(modelOpacityInput.value) / 100;
  modelOpacityVal.textContent = modelOpacityInput.value + "%";
  if (sensorModel) { applyModelOpacity(sensorModel, modelOpacity); markDirty(); }
});

modelScaleInput.addEventListener("input", () => {
  modelScaleExp = parseFloat(modelScaleInput.value);
  const s = Math.pow(10, modelScaleExp);
  modelScaleVal.textContent = s < 10 ? s.toFixed(2) + "×" : s.toFixed(0) + "×";
  if (sensorModel) { applyCombinedScale(sensorModel); markDirty(); }
});

btnClearModel.addEventListener("click", () => {
  clearModel(); builtinSelect.value = ""; modelFileInput.value = "";
  modelFileName.style.display = "none"; statusModel.textContent = "无模型";
  updateEmptyViewportState();
  setStatus("模型已清除"); markDirty();
});

function updateEmptyViewportState() {
  const hasContent = Boolean(pointCloud || sensorModel);
  placeholder.style.display = hasContent ? "none" : "";
  btnScreenshot.disabled = !hasContent;
}

function disposeObject3D(root) {
  const disposedMats = new Set();
  root.traverse(c => {
    if (c.isCSS2DObject) c.element.remove();
    if (c.geometry) c.geometry.dispose();
    if (c.material) {
      const mats = Array.isArray(c.material) ? c.material : [c.material];
      mats.forEach(m => {
        if (m && !disposedMats.has(m)) {
          disposedMats.add(m);
          m.dispose?.();
        }
      });
    }
  });
}

function clearModel() {
  if (sensorModel) {
    scene.remove(sensorModel);
    disposeObject3D(sensorModel);
    sensorModel = null; markDirty();
  }
}
function applyModelSettings() {
  if (!sensorModel) return;
  sensorModel.visible = toggleModel.checked;
  applyModelOpacity(sensorModel, modelOpacity);
  applyCombinedScale(sensorModel);
}
function applyCombinedScale(g) { g.scale.setScalar(Math.pow(10, modelScaleExp)); }
function applyModelOpacity(group, opacity) {
  group.traverse(c => {
    if (!c.isMesh) return;
    const mats = Array.isArray(c.material) ? c.material : [c.material];
    mats.forEach(m => {
      if (m.userData.baseOpacity === undefined) {
        m.userData.baseOpacity = m.opacity ?? 1.0;
        m.userData.baseTransparent = Boolean(m.transparent);
      }
      const targetOpacity = m.userData.baseOpacity * opacity;
      m.opacity = targetOpacity;
      m.transparent = m.userData.baseTransparent || targetOpacity < 1;
    });
  });
}
function showModelLoading(text) { modelLoadingText.textContent = text; modelLoading.style.display = "flex"; }
function hideModelLoading() { modelLoading.style.display = "none"; }

// ── Point cloud rendering ─────────────────────────────────────────────────────
function fillPointColors(data, vertColors) {
  const pts = data.points, n = pts.length;
  let zMin = Infinity, zMax = -Infinity;
  for (const p of pts) { zMin = Math.min(zMin, p[2]); zMax = Math.max(zMax, p[2]); }
  const zRange = zMax - zMin || 1, scale = colorscaleSelect.value;

  let ringMax = 1;
  if (colorMode === "ring" && data.ring_ids) {
    for (const r of data.ring_ids) if (r > ringMax) ringMax = r;
  }

  for (let i = 0; i < n; i++) {
    let rgb;
    if (colorMode === "rgb" && data.colors) rgb = data.colors[i];
    else if (colorMode === "intensity" && data.intensities) rgb = sampleColormap(data.intensities[i], scale);
    else if (colorMode === "ring" && data.ring_ids) rgb = sampleColormap(data.ring_ids[i] / ringMax, scale);
    else if (colorMode === "flat") rgb = [0.345, 0.651, 1.0];
    else rgb = sampleColormap((pts[i][2] - zMin) / zRange, scale);
    vertColors[i * 3]     = rgb[0];
    vertColors[i * 3 + 1] = rgb[1];
    vertColors[i * 3 + 2] = rgb[2];
  }
}

function buildPointCloud(data, { refitCamera = true } = {}) {
  const pts = data.points, n = pts.length;

  // Reuse existing BufferGeometry when point count matches (smooth live streaming)
  if (pointCloud && pointCloud.geometry.attributes.position.count === n) {
    const posArr = pointCloud.geometry.attributes.position.array;
    for (let i = 0; i < n; i++) {
      posArr[i * 3]     = pts[i][0];
      posArr[i * 3 + 1] = pts[i][1];
      posArr[i * 3 + 2] = pts[i][2];
    }
    fillPointColors(data, pointCloud.geometry.attributes.color.array);
    pointCloud.geometry.attributes.position.needsUpdate = true;
    pointCloud.geometry.attributes.color.needsUpdate = true;
    if (refitCamera) {
      pointCloud.geometry.computeBoundingSphere();
      cloudRadius = pointCloud.geometry.boundingSphere.radius || 10;
      raycaster.params.Points.threshold = Math.max(cloudRadius * 0.015, 0.01);
      fitCamera();
    }
    markDirty();
    return;
  }

  if (pointCloud) { scene.remove(pointCloud); pointCloud.geometry.dispose(); pointCloud.material.dispose(); pointCloud = null; }
  const positions = new Float32Array(n * 3), vertColors = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    positions[i * 3]     = pts[i][0];
    positions[i * 3 + 1] = pts[i][1];
    positions[i * 3 + 2] = pts[i][2];
  }
  fillPointColors(data, vertColors);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color",    new THREE.BufferAttribute(vertColors, 3));
  geo.computeBoundingSphere();
  cloudRadius = geo.boundingSphere.radius || 10;
  raycaster.params.Points.threshold = Math.max(cloudRadius * 0.015, 0.01);
  pointCloud = new THREE.Points(geo, new THREE.PointsMaterial({ size:getPointWorldSize(), vertexColors:true, sizeAttenuation:true }));
  scene.add(pointCloud);
  if (refitCamera) fitCamera();
  markDirty();
}

function rebuildPointColors() {
  if (!cloudData || !pointCloud) return;
  fillPointColors(cloudData, pointCloud.geometry.attributes.color.array);
  pointCloud.geometry.attributes.color.needsUpdate = true;
}

function getPointWorldSize() { return parseFloat(pointSizeInput.value) * cloudRadius / 500; }

// ── Camera helpers ────────────────────────────────────────────────────────────
function getTargetBoundingSphere() {
  if (pointCloud) {
    pointCloud.geometry.computeBoundingSphere();
    return pointCloud.geometry.boundingSphere;
  }
  if (sensorModel) {
    const box = new THREE.Box3().setFromObject(sensorModel);
    const sphere = new THREE.Sphere();
    box.getBoundingSphere(sphere);
    return sphere;
  }
  return null;
}

function fitCamera() {
  const sphere = getTargetBoundingSphere();
  if (!sphere) return;
  camera.up.set(0, 0, 1);
  controls.target.copy(sphere.center);
  const r = Math.max(sphere.radius, 0.15);
  // Stand behind-right-above looking along +X forward (Z-up LiDAR perspective)
  const dir = new THREE.Vector3(-0.9, -0.7, 0.55).normalize();
  camera.position.copy(sphere.center).addScaledVector(dir, r * 2.4);
  camera.near = Math.max(r * 0.001, 0.005);
  camera.far = Math.max(r * 100, 2000);
  controls.minDistance = Math.max(r * 0.02, 0.05);
  controls.maxDistance = Math.max(r * 40, 500);
  camera.updateProjectionMatrix();
  controls.update();
  markDirty();
}

function setCameraPreset(view) {
  const sphere = getTargetBoundingSphere() || new THREE.Sphere(new THREE.Vector3(), 1);
  const r = Math.max(sphere.radius, 0.15) * 2.4;
  const c = sphere.center;
  // Z-up LiDAR views (+X forward, +Y left, +Z up)
  const dirs = {
    iso:   new THREE.Vector3(-0.9, -0.7, 0.55),   // 斜后上方等轴测
    top:   new THREE.Vector3(-0.001, 0, 1),       // 顶视图 (+Z俯视, +X朝上)
    front: new THREE.Vector3(-1, 0, 0.02),        // 正视图 (从雷达后方沿 +X 正向前看)
    back:  new THREE.Vector3(1, 0, 0.02),         // 后视图 (从前方 +X 回望雷达)
    left:  new THREE.Vector3(0, 1, 0.02),         // 左侧视 (从 +Y 观察)
    right: new THREE.Vector3(0, -1, 0.02),        // 右侧视 (从 -Y 观察, +X朝右)
    side:  new THREE.Vector3(0, -1, 0.02),        // 兼容旧标识
  };
  camera.up.set(0, 0, 1);
  controls.target.copy(c);
  camera.position.copy(c).addScaledVector((dirs[view] || dirs.iso).clone().normalize(), r);
  camera.near = Math.max(sphere.radius * 0.001, 0.005);
  camera.far = Math.max(sphere.radius * 100, 2000);
  camera.updateProjectionMatrix();
  controls.update();
  markDirty();
}

// ── Measurement system ────────────────────────────────────────────────────────
const raycaster = new THREE.Raycaster();
raycaster.params.Points.threshold = 0.08;
const _mouse = new THREE.Vector2();

let measureMode   = null;  // 'pick' | 'distance' | 'angle' | null
let pendingPts    = [];    // collecting points for ongoing measurement
let pickedPoints  = [];    // history of inspected points in 'pick' mode
let nextPickSeq   = 1;     // monotonic label counter (P1, P2, ...)
let activePickId  = null;  // currently focused pick record id
let measureGroup  = null;  // Three.js group for all measurement visuals
let bboxGroup     = null;  // bounding-box display (independent toggle)
let hoverSphere   = null;  // 3D highlight core dot
let hoverRadius   = 0;
let hoverHudObj   = null;  // CSS2D crosshair + live coordinate HUD
let hoverHudText  = null;
let _mouseDown    = null;  // for click-vs-drag detection

function pickHit(clientX, clientY) {
  const rect = renderer.domElement.getBoundingClientRect();
  _mouse.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  _mouse.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(_mouse, camera);

  // Dynamically adapt point picking radius to current camera distance
  const camDist = camera.position.distanceTo(controls.target);
  raycaster.params.Points.threshold = Math.max(0.015, Math.min(camDist * 0.022, 0.5));

  const targets = [];
  if (pointCloud)  targets.push(pointCloud);
  if (sensorModel) sensorModel.traverse(c => { if (c.isMesh || c.isPoints) targets.push(c); });
  const hits = raycaster.intersectObjects(targets, false);
  if (!hits.length) return null;

  // Prefer the hit closest to the cursor ray among near-front candidates
  let hit = hits[0];
  if (hit.object === pointCloud && hits.length > 1) {
    const nearDepthLimit = hit.distance + Math.max(raycaster.params.Points.threshold * 3.0, 0.08);
    let best = hit;
    let bestRayDist = hit.distanceToRay ?? Infinity;
    for (let i = 1; i < hits.length && i < 64; i++) {
      const cand = hits[i];
      if (cand.object !== pointCloud || cand.distance > nearDepthLimit) break;
      const dRay = cand.distanceToRay ?? Infinity;
      if (dRay < bestRayDist) {
        best = cand;
        bestRayDist = dRay;
      }
    }
    hit = best;
  }

  let pt = hit.point.clone();
  let source = "model";
  let index = null;
  let intensity = null;
  let ring = null;
  let color = null;

  if (hit.object === pointCloud && typeof hit.index === "number") {
    source = "pointcloud";
    index = hit.index;
    const posAttr = pointCloud.geometry.attributes.position;
    if (posAttr && index < posAttr.count) {
      pt = new THREE.Vector3(posAttr.getX(index), posAttr.getY(index), posAttr.getZ(index));
    } else if (cloudData?.points?.[index]) {
      const raw = cloudData.points[index];
      pt = new THREE.Vector3(raw[0], raw[1], raw[2]);
    }
    if (cloudData?.intensities && cloudData.intensities[index] !== undefined) {
      intensity = cloudData.intensities[index];
    }
    if (cloudData?.ring_ids && cloudData.ring_ids[index] !== undefined) {
      ring = cloudData.ring_ids[index];
    }
    if (cloudData?.colors && cloudData.colors[index]) {
      color = cloudData.colors[index];
    }
  }

  return {
    point: pt,
    source,
    index,
    distanceToOrigin: pt.length(),
    intensity,
    ring,
    color,
  };
}

function pickPoint(clientX, clientY) {
  const hit = pickHit(clientX, clientY);
  return hit ? hit.point : null;
}

function markerR() {
  const camDist = camera.position.distanceTo(controls.target);
  return Math.max(camDist * 0.008, 0.008);
}

function ensureMeasureGroup() {
  if (!measureGroup) { measureGroup = new THREE.Group(); scene.add(measureGroup); }
}

function addMarker(pt, color = 0xffcc00, parent = measureGroup) {
  const m = new THREE.Mesh(
    new THREE.SphereGeometry(markerR(), 14, 10),
    new THREE.MeshBasicMaterial({ color, depthTest:false, transparent:true, opacity:0.95 })
  );
  m.position.copy(pt);
  parent.add(m);
  return m;
}

function addLine(p1, p2, color = 0xffcc00, parent = measureGroup, opacity = 0.85) {
  const geo = new THREE.BufferGeometry().setFromPoints([p1, p2]);
  const mat = new THREE.LineDashedMaterial({ color, dashSize:markerR()*3, gapSize:markerR()*1.8, depthTest:false, transparent:true, opacity });
  const line = new THREE.Line(geo, mat);
  line.computeLineDistances();
  parent.add(line);
  return line;
}

function addAnnotation(text, position, color = "#ffcc00", parent = measureGroup) {
  const div = document.createElement("div");
  div.className = "measure-label";
  div.style.cssText = `border-color:${color};color:${color}`;
  div.textContent = text;
  const obj = new CSS2DObject(div);
  obj.position.copy(position);
  parent.add(obj);
  return obj;
}

function fmtLen(v) { return Math.abs(v) < 1 ? `${(v*1000).toFixed(2)} mm` : `${v.toFixed(4)} m`; }
function fmtDeg(d) { return `${d.toFixed(3)}°`; }

function commitDistance(p1, p2) {
  const dist = p1.distanceTo(p2);
  const mid  = p1.clone().lerp(p2, 0.5).add(new THREE.Vector3(0, 0, markerR() * 2.5));
  addLine(p1, p2);
  addAnnotation(fmtLen(dist), mid);
  appendResult(`📏 距离: ${fmtLen(dist)}`);
  markDirty();
}

function commitAngle(pVertex, pArm1, pArm2) {
  const v1 = pArm1.clone().sub(pVertex);
  const v2 = pArm2.clone().sub(pVertex);
  if (v1.lengthSq() === 0 || v2.lengthSq() === 0) return;
  v1.normalize();
  v2.normalize();
  const deg = THREE.MathUtils.radToDeg(Math.acos(Math.max(-1, Math.min(1, v1.dot(v2)))));
  addLine(pVertex, pArm1, 0x88ccff);
  addLine(pVertex, pArm2, 0x88ccff);
  const bisector = v1.clone().add(v2);
  if (bisector.lengthSq() < 1e-6) bisector.set(0, 0, 1);
  else bisector.normalize();
  const labelPos = pVertex.clone().addScaledVector(bisector, markerR() * 4);
  addAnnotation(fmtDeg(deg), labelPos, "#88ccff");
  appendResult(`📐 角度: ${fmtDeg(deg)}`);
  markDirty();
}

function toggleBbox() {
  if (bboxGroup) {
    disposeObject3D(bboxGroup);
    scene.remove(bboxGroup); bboxGroup = null;
    btnMeasureBbox?.classList.remove("active");
    markDirty(); return;
  }
  const target = sensorModel || pointCloud;
  if (!target) { setStatus("请先加载模型或点云", true); return; }

  const box  = new THREE.Box3().setFromObject(target);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());

  bboxGroup = new THREE.Group();
  const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z));
  const eLine = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color:0x00ff88, depthTest:false, transparent:true, opacity:0.7 }));
  eLine.position.copy(center);
  bboxGroup.add(eLine);

  function bboxLabel(text, pos, col="#00ff88") {
    const div = document.createElement("div");
    div.className = "measure-label";
    div.style.cssText = `border-color:${col};color:${col}`;
    div.textContent = text;
    const obj = new CSS2DObject(div);
    obj.position.copy(pos);
    bboxGroup.add(obj);
  }

  // Three orthogonal dimension labels at box edges (Z-up)
  bboxLabel(`X: ${fmtLen(size.x)}`, new THREE.Vector3(center.x, box.min.y - markerR()*2, box.max.z));
  bboxLabel(`Y: ${fmtLen(size.y)}`, new THREE.Vector3(box.min.x - markerR()*2, center.y, box.max.z));
  bboxLabel(`Z: ${fmtLen(size.z)}`, new THREE.Vector3(box.min.x - markerR()*2, box.min.y, center.z));

  scene.add(bboxGroup);
  btnMeasureBbox?.classList.add("active");
  appendResult(`📦 包围盒  X:${fmtLen(size.x)}  Y:${fmtLen(size.y)}  Z:${fmtLen(size.z)}`);
  markDirty();
}

function focusCameraOnPoint(pt) {
  const offset = camera.position.clone().sub(controls.target);
  const dist = Math.min(Math.max(offset.length(), 0.4), Math.max(cloudRadius * 1.5, 2.0));
  if (offset.lengthSq() < 1e-6) offset.set(-1, -0.7, 0.5);
  offset.normalize().multiplyScalar(dist);
  controls.target.copy(pt);
  camera.position.copy(pt).add(offset);
  controls.update();
  markDirty();
}

function highlightPickRow(id) {
  activePickId = id;
  for (const rec of pickedPoints) {
    rec.rowEl?.classList.toggle("selected", rec.id === id);
  }
}

function removePick(id) {
  const idx = pickedPoints.findIndex(r => r.id === id);
  if (idx === -1) return;
  const [rec] = pickedPoints.splice(idx, 1);
  if (rec.group) {
    disposeObject3D(rec.group);
    measureGroup?.remove(rec.group);
    rec.group = null;
  }
  rec.rowEl?.remove();

  if (pickedPoints.length > 0) {
    const nextRec = pickedPoints[pickedPoints.length - 1];
    renderPickDetailCard(nextRec);
  } else {
    activePickId = null;
    if (pickDetailCard) {
      pickDetailCard.innerHTML = "";
      pickDetailCard.style.display = "none";
    }
  }
  setStatus(`已清除 ${rec.label}`);
  markDirty();
}

function renderPickDetailCard(record) {
  if (!pickDetailCard) return;
  highlightPickRow(record.id);
  const p = record.point;
  const coordStr = `${p.x.toFixed(4)}, ${p.y.toFixed(4)}, ${p.z.toFixed(4)}`;
  const horiz = Math.hypot(p.x, p.y);
  const yawDeg = THREE.MathUtils.radToDeg(Math.atan2(p.y, p.x));
  const pitchDeg = THREE.MathUtils.radToDeg(Math.atan2(p.z, horiz));

  const metaRows = [
    ["来源", record.source === "pointcloud" ? `点云 #${record.index}` : "3D 模型表面"],
    ["距原点 R", `${record.distanceToOrigin.toFixed(4)} m`],
    ["水平/俯仰角", `${yawDeg.toFixed(2)}° / ${pitchDeg.toFixed(2)}°`],
  ];
  if (record.intensity !== null) {
    metaRows.push(["反射强度", Number(record.intensity).toFixed(4)]);
  }
  if (record.ring !== null) {
    metaRows.push(["线束 Ring", String(record.ring)]);
  }
  let colorHtml = "";
  if (record.color) {
    const r = Math.round(record.color[0] * 255);
    const g = Math.round(record.color[1] * 255);
    const b = Math.round(record.color[2] * 255);
    colorHtml = `<div class="pick-meta-row"><span>RGB</span><span><i class="pick-color-swatch" style="background:rgb(${r},${g},${b})"></i>${r}, ${g}, ${b}</span></div>`;
  }

  pickDetailCard.innerHTML = `
    <div class="pick-detail-head">
      <span>🎯 ${escapeHtml(record.label)}</span>
      <div class="pick-detail-actions">
        <button class="btn-copy" type="button" id="btn-focus-pick" title="将旋转中心聚焦到此点">聚焦</button>
        <button class="btn-copy" type="button" id="btn-copy-pick-coord">复制</button>
        <button class="btn-copy btn-danger" type="button" id="btn-delete-pick" title="清除此选点">清除</button>
      </div>
    </div>
    <div class="pick-coord-grid">
      <div class="pick-coord-cell"><span>X 前 (m)</span><strong>${p.x.toFixed(4)}</strong></div>
      <div class="pick-coord-cell"><span>Y 左 (m)</span><strong>${p.y.toFixed(4)}</strong></div>
      <div class="pick-coord-cell"><span>Z 高 (m)</span><strong>${p.z.toFixed(4)}</strong></div>
    </div>
    <div class="pick-meta-list">
      ${metaRows.map(([k, v]) => `<div class="pick-meta-row"><span>${escapeHtml(k)}</span><span>${escapeHtml(v)}</span></div>`).join("")}
      ${colorHtml}
    </div>
  `;
  pickDetailCard.style.display = "block";

  $("btn-focus-pick")?.addEventListener("click", () => {
    focusCameraOnPoint(record.point);
    setStatus(`已将视角中心聚焦至 ${record.label}`);
  });
  $("btn-delete-pick")?.addEventListener("click", () => removePick(record.id));
  const copyBtn = $("btn-copy-pick-coord");
  copyBtn?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(coordStr);
      copyBtn.textContent = "已复制";
      setTimeout(() => { copyBtn.textContent = "复制"; }, 1200);
    } catch (e) {
      setStatus("复制失败：" + coordStr);
    }
  });
}

function commitPick(hit) {
  const id = nextPickSeq++;
  const label = `P${id}`;
  const group = new THREE.Group();
  const p = hit.point;

  // 1) Vertical ground drop line to Z = 0 so 3D elevation & XY position are immediately clear
  if (Math.abs(p.z) > 0.01) {
    const groundPt = new THREE.Vector3(p.x, p.y, 0);
    addLine(p, groundPt, 0x38bdf8, group, 0.55);
    const foot = new THREE.Mesh(
      new THREE.RingGeometry(markerR() * 0.5, markerR() * 0.9, 16),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, depthTest: false, transparent: true, opacity: 0.7 })
    );
    foot.position.copy(groundPt);
    group.add(foot);
  }

  // 2) Bright core dot in 3D space
  addMarker(p, 0x38bdf8, group);

  // 3) Constant-size screen-space target ring + interactive tag with inline delete button
  const anchor = document.createElement("div");
  anchor.className = "pick-3d-anchor";
  anchor.innerHTML = `
    <span class="pick-3d-ring"></span>
    <span class="pick-3d-tag" title="点击查看属性">
      <strong>${escapeHtml(label)}</strong>
      <span>(${p.x.toFixed(3)}, ${p.y.toFixed(3)}, ${p.z.toFixed(3)})</span>
      <button type="button" class="pick-3d-del" title="清除 ${escapeHtml(label)}">×</button>
    </span>
  `;
  const tagObj = new CSS2DObject(anchor);
  tagObj.position.copy(p);
  group.add(tagObj);
  measureGroup.add(group);

  const record = { ...hit, id, label, group, rowEl: null };
  pickedPoints.push(record);

  const tagEl = anchor.querySelector(".pick-3d-tag");
  const del3dBtn = anchor.querySelector(".pick-3d-del");
  tagEl?.addEventListener("pointerdown", e => e.stopPropagation());
  tagEl?.addEventListener("click", e => {
    e.stopPropagation();
    if (e.target === del3dBtn) return;
    renderPickDetailCard(record);
  });
  del3dBtn?.addEventListener("pointerdown", e => e.stopPropagation());
  del3dBtn?.addEventListener("click", e => {
    e.stopPropagation();
    removePick(id);
  });

  if (measureResults) {
    const row = document.createElement("div");
    row.className = "measure-result-row pick-row";
    row.title = "点击查看该点完整属性";

    const txt = document.createElement("span");
    txt.className = "pick-row-text";
    txt.textContent = `🎯 ${label}  (${p.x.toFixed(3)}, ${p.y.toFixed(3)}, ${p.z.toFixed(3)})`;
    row.appendChild(txt);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "pick-row-del";
    delBtn.title = `清除 ${label}`;
    delBtn.textContent = "×";
    delBtn.addEventListener("click", e => {
      e.stopPropagation();
      removePick(id);
    });
    row.appendChild(delBtn);

    row.addEventListener("click", () => renderPickDetailCard(record));
    measureResults.appendChild(row);
    measureResults.scrollTop = measureResults.scrollHeight;
    record.rowEl = row;
  }

  renderPickDetailCard(record);
  setStatus(`已选中 ${label}: (${p.x.toFixed(4)}, ${p.y.toFixed(4)}, ${p.z.toFixed(4)})`);
  markDirty();
}

function hideHoverPreview() {
  if (hoverSphere) hoverSphere.visible = false;
  if (hoverHudObj) hoverHudObj.visible = false;
}

function clearMeasurements() {
  pendingPts = [];
  pickedPoints = [];
  nextPickSeq = 1;
  activePickId = null;
  if (measureGroup) {
    disposeObject3D(measureGroup);
    scene.remove(measureGroup); measureGroup = null;
  }
  if (bboxGroup) {
    disposeObject3D(bboxGroup);
    scene.remove(bboxGroup); bboxGroup = null;
  }
  if (hoverSphere) {
    disposeObject3D(hoverSphere);
    scene.remove(hoverSphere); hoverSphere = null; hoverRadius = 0;
  }
  if (hoverHudObj) {
    hoverHudObj.element.remove();
    scene.remove(hoverHudObj);
    hoverHudObj = null;
    hoverHudText = null;
  }
  if (pickDetailCard) { pickDetailCard.innerHTML = ""; pickDetailCard.style.display = "none"; }
  if (measureResults) measureResults.innerHTML = "";
  btnMeasureBbox?.classList.remove("active");
  updateMeasureHint(); markDirty();
}

function setMeasureMode(mode) {
  measureMode = measureMode === mode ? null : mode;
  pendingPts  = [];
  renderer.domElement.style.cursor = measureMode ? "crosshair" : "default";
  if (!measureMode) { hideHoverPreview(); markDirty(); }
  ["pick","distance","angle"].forEach(m => $(`btn-measure-${m}`)?.classList.toggle("active", measureMode === m));
  updateMeasureHint();
}

function updateMeasureHint() {
  if (!measureHint) return;
  if (!measureMode) { measureHint.textContent = "选择工具后点击点云或模型（双击点云可聚焦旋转中心）"; return; }
  if (measureMode === "pick") {
    measureHint.textContent = "移动瞄准点云并点击选点；点标签 × 可单独清除，按 Esc 退出";
  } else if (measureMode === "distance") {
    measureHint.textContent = pendingPts.length === 0 ? "点击选择第一点（按 Esc 退出）" : "点击选择第二点（按 Esc 取消）";
  } else {
    measureHint.textContent = ["点击选择顶点（角的顶部）","点击选择第一臂端点","点击选择第二臂端点"][pendingPts.length] ?? "";
  }
}

function appendResult(text) {
  if (!measureResults) return;
  const row = document.createElement("div");
  row.className = "measure-result-row";
  row.textContent = text;
  measureResults.appendChild(row);
}

// Pointer click (for measurement): only fire on left-click if mouse didn't drag
renderer.domElement.addEventListener("pointerdown", e => {
  if (measureMode && e.button === 0) _mouseDown = { x:e.clientX, y:e.clientY };
});

renderer.domElement.addEventListener("pointerup", e => {
  if (!measureMode || !_mouseDown || e.button !== 0) { _mouseDown = null; return; }
  const dx = e.clientX - _mouseDown.x, dy = e.clientY - _mouseDown.y;
  _mouseDown = null;
  if (Math.hypot(dx, dy) > 6) return;   // was a drag, ignore

  const hit = pickHit(e.clientX, e.clientY);
  if (!hit) return;
  ensureMeasureGroup();

  if (measureMode === "pick") {
    commitPick(hit);
    return;
  }

  const pt = hit.point;
  pendingPts.push(pt);

  if (measureMode === "distance") {
    addMarker(pt);
    if (pendingPts.length === 2) { commitDistance(pendingPts[0], pendingPts[1]); pendingPts = []; }
  } else if (measureMode === "angle") {
    addMarker(pt, pendingPts.length === 1 ? 0xff8844 : 0x88ccff);
    if (pendingPts.length === 3) { commitAngle(pendingPts[0], pendingPts[1], pendingPts[2]); pendingPts = []; }
  }
  updateMeasureHint();
});

// Double-click point cloud (when not in measure mode) to set orbit pivot
renderer.domElement.addEventListener("dblclick", e => {
  if (measureMode) return;
  const hit = pickHit(e.clientX, e.clientY);
  if (!hit) return;
  focusCameraOnPoint(hit.point);
  setStatus(`旋转中心已聚焦至 (${hit.point.x.toFixed(3)}, ${hit.point.y.toFixed(3)}, ${hit.point.z.toFixed(3)})`);
});

// Esc key exits active pick/measure mode
window.addEventListener("keydown", e => {
  if (e.key === "Escape" && measureMode) {
    setMeasureMode(measureMode);
    setStatus("已退出选点/测量模式");
  }
});

// Hover preview with crisp screen-space crosshair & floating coordinate HUD
renderer.domElement.addEventListener("pointermove", e => {
  if (!measureMode) return;
  // Don't raycast while actively dragging the camera
  if (e.buttons !== 0) { hideHoverPreview(); markDirty(); return; }
  const hit = pickHit(e.clientX, e.clientY);
  if (hit) {
    const pt = hit.point;
    const idxPart = hit.index !== null ? `  #${hit.index}` : "";
    statusText.textContent = `X: ${pt.x.toFixed(4)}   Y: ${pt.y.toFixed(4)}   Z: ${pt.z.toFixed(4)}${idxPart}`;

    const targetR = markerR() * 0.75;
    if (!hoverSphere) {
      hoverSphere = new THREE.Mesh(
        new THREE.SphereGeometry(targetR, 12, 8),
        new THREE.MeshBasicMaterial({ color:0xfbbf24, opacity:0.95, transparent:true, depthTest:false })
      );
      hoverRadius = targetR;
      scene.add(hoverSphere);
    } else if (Math.abs(hoverRadius - targetR) > targetR * 0.25) {
      hoverSphere.geometry.dispose();
      hoverSphere.geometry = new THREE.SphereGeometry(targetR, 12, 8);
      hoverRadius = targetR;
    }
    hoverSphere.position.copy(pt);
    hoverSphere.visible = true;

    if (!hoverHudObj) {
      const wrap = document.createElement("div");
      wrap.className = "pick-hover-anchor";
      const reticle = document.createElement("span");
      reticle.className = "pick-hover-reticle";
      const hud = document.createElement("span");
      hud.className = "pick-hover-hud";
      wrap.appendChild(reticle);
      wrap.appendChild(hud);
      hoverHudObj = new CSS2DObject(wrap);
      hoverHudText = hud;
      scene.add(hoverHudObj);
    }
    hoverHudText.textContent = `X ${pt.x.toFixed(3)}  Y ${pt.y.toFixed(3)}  Z ${pt.z.toFixed(3)} · R ${hit.distanceToOrigin.toFixed(2)}m`;
    hoverHudObj.position.copy(pt);
    hoverHudObj.visible = true;
  } else {
    hideHoverPreview();
  }
  markDirty();
});

renderer.domElement.addEventListener("pointerleave", () => {
  hideHoverPreview();
  markDirty();
  if (measureMode) setStatus(measureMode === "pick" ? "选点模式" : "测量模式");
});

// Measure buttons
btnMeasurePick?.addEventListener("click",  () => setMeasureMode("pick"));
btnMeasureDist?.addEventListener("click",  () => setMeasureMode("distance"));
btnMeasureAngle?.addEventListener("click", () => setMeasureMode("angle"));
btnMeasureBbox?.addEventListener("click",  () => toggleBbox());
btnMeasureClear?.addEventListener("click", () => clearMeasurements());

// ── Stats ─────────────────────────────────────────────────────────────────────
function renderStats(data) {
  const b = data.bounds;
  const rows = [
    ["文件名",   data.filename],
    ["格式",     data.format],
    ["原始点数", fmt(data.point_count)],
    ["预览点数", fmt(data.preview_count)],
    ["颜色",     data.has_color     ? "RGB 已检测" : "—"],
    ["强度",     data.has_intensity ? "已检测强度通道" : "—"],
    ["线束",     data.has_ring      ? "已检测 Ring 通道" : "—"],
    ["范围 X",   `${b.min[0]} … ${b.max[0]}`],
    ["范围 Y",   `${b.min[1]} … ${b.max[1]}`],
    ["范围 Z",   `${b.min[2]} … ${b.max[2]}`],
    ["中心点",   b.center.join(", ")],
    ["尺寸",     b.extent.map(v=>v.toFixed(3)).join(" × ") + " m"],
  ];
  if (data.frame_id) {
    rows.splice(2, 0, ["帧编号", `#${data.frame_id}  (${(data.fps ?? 0).toFixed(1)} FPS)`]);
  }
  statsEl.innerHTML = rows.map(([k,v]) => statRow(k,v)).join("");
}

// ── Live LiDAR stream client ──────────────────────────────────────────────────
let liveCatalog     = [];
let liveConnected   = false;
let liveStreaming   = false;
let livePollTimer   = null;
let liveLastFrameId = 0;
let liveFittedOnce  = false;
let liveConfigTimer = null;

async function initLiveLidarPanel() {
  if (!liveVendorSelect) return;
  try {
    const resp = await fetch("/api/lidar/vendors");
    if (!resp.ok) return;
    const data = await resp.json();
    liveCatalog = data.vendors || [];
    liveVendorSelect.innerHTML = "";
    for (const v of liveCatalog) {
      const opt = document.createElement("option");
      opt.value = v.key;
      opt.textContent = v.label;
      liveVendorSelect.appendChild(opt);
    }
    // Prefer RoboSense EMX when a 192.168.1.x Ethernet interface is detected
    try {
      const netResp = await fetch("/api/lidar/network");
      if (netResp.ok) {
        const netData = await netResp.json();
        if (netData.robosense_subnet_ready && liveCatalog.some(v => v.key === "robosense")) {
          liveVendorSelect.value = "robosense";
        }
      }
    } catch (e) { /* silent */ }
    populateLiveModels();

    // Sync if backend already has an active stream
    const stResp = await fetch("/api/lidar/status");
    if (stResp.ok) {
      const st = await stResp.json();
      applyLiveStatusUI(st);
      if (st.streaming) startLivePolling();
    }
  } catch (e) { /* silent */ }
}

function populateLiveModels() {
  if (!liveVendorSelect || !liveModelSelect) return;
  const vendor = liveCatalog.find(v => v.key === liveVendorSelect.value);
  liveModelSelect.innerHTML = "";
  if (!vendor) return;
  for (const m of vendor.models) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    if (m === vendor.default_model) opt.selected = true;
    liveModelSelect.appendChild(opt);
  }
  renderLiveCaps(vendor.capabilities || []);
  const isRS = vendor.key === "robosense";
  const isIPhone = vendor.key === "apple_iphone";
  if (liveRsOptions) liveRsOptions.style.display = isRS ? "" : "none";
  if (liveIPhoneOptions) liveIPhoneOptions.style.display = isIPhone ? "" : "none";
  if (isRS) refreshRoboSenseNetInfo();
  if (isIPhone) refreshIPhoneInfo();
}

async function refreshRoboSenseNetInfo() {
  if (!rsNetStatusEl) return;
  try {
    const resp = await fetch("/api/lidar/network");
    if (!resp.ok) return;
    const data = await resp.json();
    const rsIf = (data.interfaces || []).find(i => i.ip.startsWith("192.168.1."));
    const extra = data.status?.device?.extra;
    if (data.status?.connected && data.status?.vendor_key === "robosense" && extra?.mode === "udp") {
      if (extra.last_error) {
        rsNetStatusEl.className = "rs-net-status";
        rsNetStatusEl.textContent = `⚠ ${extra.last_error}`;
      } else {
        rsNetStatusEl.className = "rs-net-status ok";
        const peer = extra.peer_ip ? ` · 来源 ${extra.peer_ip}` : "";
        const temp = extra.temperature_c > 0 ? ` · ${extra.temperature_c}°C` : "";
        const cal = extra.angles_calibrated ? " · 已标定" : "";
        rsNetStatusEl.textContent = `UDP监听中 · MSOP ${extra.msop_packets || 0}包 / DIFOP ${extra.difop_packets || 0}包${cal}${peer}${temp}`;
      }
      return;
    }
    if (rsIf) {
      rsNetStatusEl.className = "rs-net-status ok";
      rsNetStatusEl.textContent = `✓ 已检测到雷达网口 ${rsIf.iface} (${rsIf.ip})，等待连接 EMX`;
    } else {
      rsNetStatusEl.className = "rs-net-status";
      rsNetStatusEl.textContent = "未检测到 192.168.1.x 网口（主机建议设静态 IP 192.168.1.102）";
    }
  } catch (e) { /* silent */ }
}

liveRsMode?.addEventListener("change", async () => {
  if (!liveConnected || liveVendorSelect?.value !== "robosense") return;
  try {
    await fetch("/api/lidar/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: liveRsMode.value }),
    });
    setStatus(liveRsMode.value === "udp" ? "已切换为速腾真机 UDP 监听模式" : "已切换为速腾 EMX 192 线本地仿真");
    refreshRoboSenseNetInfo();
  } catch (e) { /* silent */ }
});

async function refreshIPhoneInfo() {
  if (!iphonePushUrlEl) return;
  try {
    const resp = await fetch("/api/lidar/iphone/info");
    if (!resp.ok) return;
    const data = await resp.json();
    iphonePushUrlEl.textContent = data.push_url || "";
    iphonePushUrlEl.title = data.push_url || "";
    if (iphoneMobileUrlEl) {
      iphoneMobileUrlEl.textContent = data.mobile_url || "";
      iphoneMobileUrlEl.title = data.mobile_url || "";
    }
  } catch (e) { /* silent */ }
}

btnCopyIPhoneUrl?.addEventListener("click", async () => {
  const url = iphonePushUrlEl?.textContent || "";
  if (!url) return;
  try {
    await navigator.clipboard.writeText(url);
    btnCopyIPhoneUrl.textContent = "已复制";
    setTimeout(() => { btnCopyIPhoneUrl.textContent = "复制"; }, 1500);
  } catch (e) {
    setStatus("复制失败，请手动复制推流地址", true);
  }
});

liveIPhoneMode?.addEventListener("change", async () => {
  if (!liveConnected || liveVendorSelect?.value !== "apple_iphone") return;
  try {
    await fetch("/api/lidar/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: liveIPhoneMode.value }),
    });
    setStatus(liveIPhoneMode.value === "live" ? "等待 iPhone Pro 真机推流…" : "已切换为 iPhone Pro 本地仿真");
  } catch (e) { /* silent */ }
});

function renderLiveCaps(caps) {
  if (!liveCapsEl) return;
  liveCapsEl.innerHTML = "";
  for (const cap of caps) {
    const span = document.createElement("span");
    span.className = "cap-tag";
    span.textContent = cap;
    liveCapsEl.appendChild(span);
  }
}

function applyLiveStatusUI(st) {
  liveConnected = Boolean(st.connected);
  liveStreaming = Boolean(st.streaming);

  if (liveDot) {
    liveDot.className = "live-dot" + (liveStreaming ? " streaming" : liveConnected ? " connected" : "");
  }
  if (liveStateText) {
    liveStateText.textContent = liveStreaming
      ? `${st.device?.vendor || ""} ${st.device?.model || ""} · 推流中`
      : liveConnected
        ? `${st.device?.vendor || ""} ${st.device?.model || ""} · 已连接`
        : "未连接";
  }
  if (liveFpsDisplay) liveFpsDisplay.textContent = `${Number(st.fps || 0).toFixed(1)} FPS`;

  if (btnLiveConnect)    btnLiveConnect.disabled    = liveConnected;
  if (btnLiveDisconnect) btnLiveDisconnect.disabled = !liveConnected;
  if (btnLiveToggle) {
    btnLiveToggle.disabled = !liveConnected;
    btnLiveToggle.textContent = liveStreaming ? "暂停拉流" : "恢复拉流";
  }
  if (btnLiveExportPly) btnLiveExportPly.disabled = !liveConnected || !(st.latest_frame_id > 0);
  if (liveVendorSelect) liveVendorSelect.disabled = liveConnected;
  if (liveModelSelect)  liveModelSelect.disabled  = liveConnected;

  if (st.device?.capabilities) renderLiveCaps(st.device.capabilities);
}

function stopLivePolling() {
  if (livePollTimer) {
    clearTimeout(livePollTimer);
    livePollTimer = null;
  }
}

function startLivePolling() {
  stopLivePolling();
  const tick = async () => {
    if (!liveStreaming) return;
    try {
      const maxPts = Number(maxPointsInput.value) || 30000;
      const resp = await fetch(`/api/lidar/frame?max_points=${maxPts}&since_frame_id=${liveLastFrameId}`);
      if (resp.ok) {
        const data = await resp.json();
        if (liveFpsDisplay) liveFpsDisplay.textContent = `${Number(data.fps || 0).toFixed(1)} FPS`;
        if (data.has_frame) {
          liveLastFrameId = data.frame_id;
          cloudData = data;
          placeholder.style.display = "none";
          if (!liveFittedOnce && data.has_color) {
            colorMode = "rgb";
            colorModeGroup.querySelectorAll(".btn-mode").forEach(b => b.classList.toggle("active", b.dataset.mode === "rgb"));
            $("colorscale-group").style.display = "none";
          }
          updateColorModeButtons(data);
          buildPointCloud(data, { refitCamera: !liveFittedOnce });
          liveFittedOnce = true;
          renderStats(data);
          topbarInfo.textContent = `${data.filename}  ·  #${data.frame_id}  ·  ${fmt(data.point_count)} 点`;
          statusFile.textContent = `${data.vendor} ${data.model}`;
          statusPoints.textContent = `${fmt(data.preview_count)} 点（实时）`;
          btnScreenshot.disabled = false;
          if (btnLiveExportPly) btnLiveExportPly.disabled = false;
        }
        if (!data.streaming) {
          liveStreaming = false;
          if (btnLiveToggle) btnLiveToggle.textContent = "恢复拉流";
          return;
        }
      }
    } catch (e) { /* silent */ }
    if (liveStreaming) livePollTimer = setTimeout(tick, 120);
  };
  tick();
}

liveVendorSelect?.addEventListener("change", populateLiveModels);

liveFpsRange?.addEventListener("input", () => {
  const hz = Number(liveFpsRange.value);
  if (liveFpsVal) liveFpsVal.textContent = `${hz} Hz`;
  if (!liveConnected) return;
  clearTimeout(liveConfigTimer);
  liveConfigTimer = setTimeout(async () => {
    try {
      await fetch("/api/lidar/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame_rate: hz }),
      });
    } catch (e) { /* silent */ }
  }, 150);
});

btnLiveConnect?.addEventListener("click", async () => {
  const vendor = liveVendorSelect?.value;
  const model  = liveModelSelect?.value;
  const fps    = Number(liveFpsRange?.value || 10);
  if (!vendor) return;
  stopDemoLoop({ hideBanner: true });
  btnLiveConnect.disabled = true;
  setStatus(`正在连接 ${vendor} ${model}…`);
  try {
    const reqBody = {
      vendor,
      model,
      frame_rate: fps,
      points_per_frame: Math.min(Number(maxPointsInput.value) || 30000, 50000),
      auto_stream: true,
    };
    if (vendor === "apple_iphone" && liveIPhoneMode) {
      reqBody.mode = liveIPhoneMode.value;
    }
    if (vendor === "robosense") {
      if (liveRsMode) reqBody.mode = liveRsMode.value;
      if (liveRsMsop) reqBody.msop_port = Number(liveRsMsop.value || 6699);
      if (liveRsDifop) reqBody.difop_port = Number(liveRsDifop.value || 7788);
    }
    const resp = await fetch("/api/lidar/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "连接失败");
    liveLastFrameId = 0;
    liveFittedOnce = false;
    applyLiveStatusUI(data.status);

    // Auto-select matching built-in 3D sensor shell when no model is loaded
    if (!sensorModel) {
      const meta = liveCatalog.find(v => v.key === vendor);
      const builtinKey = meta?.builtin_sensor_map?.[model];
      if (builtinKey && BUILTIN_SENSORS[builtinKey]) {
        builtinSelect.value = builtinKey;
        builtinSelect.dispatchEvent(new Event("change"));
      }
    }

    setStatus(`已连接 ${vendor} ${model}，实时接收点云中`);
    if (vendor === "robosense") refreshRoboSenseNetInfo();
    startLivePolling();
  } catch (err) {
    setStatus("雷达连接失败：" + err.message, true);
    btnLiveConnect.disabled = false;
  }
});

btnLiveDisconnect?.addEventListener("click", async () => {
  stopLivePolling();
  try {
    const resp = await fetch("/api/lidar/disconnect", { method: "POST" });
    const data = await resp.json();
    if (data.status) applyLiveStatusUI(data.status);
  } catch (e) { /* silent */ }
  liveLastFrameId = 0;
  liveFittedOnce = false;
  setStatus("雷达已断开");
});

btnLiveToggle?.addEventListener("click", async () => {
  const endpoint = liveStreaming ? "/api/lidar/stream/stop" : "/api/lidar/stream/start";
  try {
    const resp = await fetch(endpoint, { method: "POST" });
    const data = await resp.json();
    if (resp.ok && data.ok) {
      applyLiveStatusUI(data.status);
      if (data.status.streaming) {
        startLivePolling();
        setStatus("实时点云推流已恢复");
      } else {
        stopLivePolling();
        setStatus("实时点云推流已暂停");
      }
    }
  } catch (e) { /* silent */ }
});

btnLiveExportPly?.addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = "/api/lidar/export?format=ply";
  link.download = "";
  link.click();
});

initLiveLidarPanel().then(() => {
  if (!liveConnected && !pointCloud) initDefaultSampleLoop();
  // Auto-detect incoming mobile / iPhone push even while desktop is idle or running demo loop
  setInterval(async () => {
    if (liveConnected && liveVendorSelect?.value === "robosense") {
      refreshRoboSenseNetInfo();
    }
    if (liveStreaming) return;
    try {
      const resp = await fetch("/api/lidar/status");
      if (!resp.ok) return;
      const st = await resp.json();
      if (st.streaming && st.latest_frame_id > liveLastFrameId) {
        stopDemoLoop({ hideBanner: true });
        if (st.vendor_key && liveVendorSelect) {
          liveVendorSelect.value = st.vendor_key;
          populateLiveModels();
          if (st.device?.model && liveModelSelect) liveModelSelect.value = st.device.model;
        }
        liveFittedOnce = false;
        applyLiveStatusUI(st);
        setStatus(`已接收到实时推送 (${st.device?.model || st.vendor_key})`);
        startLivePolling();
      }
    } catch (e) { /* silent */ }
  }, 2000);
});

// ── Default sample point-cloud auto-loop ──────────────────────────────────────
const DEMO_INTERVAL_MS = 8000;
let demoSamples      = [];
let demoIdx          = 0;
let demoActive       = false;
let demoPaused       = false;
let demoTimer        = null;
let demoLoading      = false;
let demoAutoRotateOn = false;

async function initDefaultSampleLoop() {
  try {
    const resp = await fetch("/api/samples");
    if (!resp.ok) return;
    const data = await resp.json();
    demoSamples = data.samples || [];
    if (!demoSamples.length) return;
    if (btnPlaySamples) btnPlaySamples.style.display = "block";
    // Auto-start loop when user hasn't loaded a file or connected live LiDAR
    if (!liveConnected && !fileInput.files.length) {
      startDemoLoop(0);
    }
  } catch (e) { /* silent */ }
}

function startDemoLoop(startIndex = 0) {
  if (!demoSamples.length) return;
  stopLivePolling();
  demoActive = true;
  demoPaused = false;
  demoIdx = ((startIndex % demoSamples.length) + demoSamples.length) % demoSamples.length;
  if (demoBanner) demoBanner.style.display = "flex";
  if (btnDemoPause) btnDemoPause.textContent = "⏸";
  // Enable gentle auto-rotate during showcase if user hasn't toggled it off manually
  if (!toggleRotate.checked) {
    toggleRotate.checked = true;
    controls.autoRotate = true;
    demoAutoRotateOn = true;
  }
  loadDemoSample(demoIdx);
}

function stopDemoLoop({ hideBanner = true } = {}) {
  demoActive = false;
  demoPaused = false;
  if (demoTimer) {
    clearTimeout(demoTimer);
    demoTimer = null;
  }
  if (hideBanner && demoBanner) demoBanner.style.display = "none";
  if (demoAutoRotateOn) {
    toggleRotate.checked = false;
    controls.autoRotate = false;
    demoAutoRotateOn = false;
  }
}

function scheduleNextDemo() {
  if (demoTimer) clearTimeout(demoTimer);
  if (!demoActive || demoPaused || demoSamples.length <= 1) return;
  demoTimer = setTimeout(() => {
    if (!demoActive || demoPaused) return;
    demoIdx = (demoIdx + 1) % demoSamples.length;
    loadDemoSample(demoIdx);
  }, DEMO_INTERVAL_MS);
}

async function loadDemoSample(index) {
  if (!demoSamples.length || demoLoading) return;
  const item = demoSamples[index];
  if (!item) return;
  demoLoading = true;
  if (demoTitleEl) demoTitleEl.textContent = item.title || item.filename;
  if (demoIndexEl) demoIndexEl.textContent = `${index + 1}/${demoSamples.length}`;
  setStatus(`默认演示加载中：${item.title || item.filename}…`);
  try {
    const maxPts = Number(maxPointsInput.value) || 50000;
    const resp = await fetch(`/api/samples/${encodeURIComponent(item.id)}?max_points=${maxPts}`);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "示例加载失败");
    // Abort render if user switched to upload or live LiDAR while fetching
    if (!demoActive) return;

    cloudData = data;
    placeholder.style.display = "none";

    // Prefer RGB for colored samples, height colormap otherwise
    const preferredMode = data.has_color ? "rgb" : "height";
    colorMode = preferredMode;
    colorModeGroup.querySelectorAll(".btn-mode").forEach(b => b.classList.toggle("active", b.dataset.mode === preferredMode));
    $("colorscale-group").style.display = preferredMode === "rgb" ? "none" : "";

    updateColorModeButtons(data);
    buildPointCloud(data, { refitCamera: true });
    renderStats(data);
    topbarInfo.textContent = `默认演示 · ${data.title || data.filename}  ·  ${fmt(data.point_count)} 点`;
    statusFile.textContent = item.filename;
    statusPoints.textContent = `${fmt(data.preview_count)} 点（示例）`;
    btnScreenshot.disabled = false;
    setStatus(`正在循环演示：${data.title || item.filename}`);
  } catch (err) {
    setStatus("示例加载失败：" + err.message, true);
  } finally {
    demoLoading = false;
    scheduleNextDemo();
  }
}

btnDemoPrev?.addEventListener("click", () => {
  if (!demoSamples.length) return;
  demoIdx = (demoIdx - 1 + demoSamples.length) % demoSamples.length;
  loadDemoSample(demoIdx);
});

btnDemoNext?.addEventListener("click", () => {
  if (!demoSamples.length) return;
  demoIdx = (demoIdx + 1) % demoSamples.length;
  loadDemoSample(demoIdx);
});

btnDemoPause?.addEventListener("click", () => {
  if (!demoActive) return;
  demoPaused = !demoPaused;
  btnDemoPause.textContent = demoPaused ? "▶" : "⏸";
  if (demoPaused) {
    if (demoTimer) { clearTimeout(demoTimer); demoTimer = null; }
    setStatus("默认演示已暂停");
  } else {
    setStatus("默认演示已恢复循环");
    scheduleNextDemo();
  }
});

btnPlaySamples?.addEventListener("click", () => {
  if (liveConnected) {
    btnLiveDisconnect?.click();
  }
  startDemoLoop(demoIdx);
});

// ── Animation loop (render on demand) ────────────────────────────────────────
function animate() {
  requestAnimationFrame(animate);
  controls.update();   // applies damping; fires 'change' → markDirty when moving
  if (controls.autoRotate) needsRender = true;
  if (needsRender) {
    renderer.render(scene, camera);
    labelRenderer.render(scene, camera);
    needsRender = false;
  }
}
animate();

// ── Helpers ───────────────────────────────────────────────────────────────────
function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, ch => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;",
  }[ch]));
}
function statRow(k, v) { return `<div class="stat-row"><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`; }
function setStatus(msg, isErr=false) { statusText.textContent=msg; statusText.style.color=isErr?"#ef4444":""; }
function fmt(n) { return new Intl.NumberFormat("zh-CN").format(n); }

// ── Init ──────────────────────────────────────────────────────────────────────
maxPointsVal.textContent  = Number(maxPointsInput.value).toLocaleString("zh-CN");
pointSizeVal.textContent  = pointSizeInput.value;
modelOpacityVal.textContent = "100%";
modelScaleVal.textContent   = "1.00×";
