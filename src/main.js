import * as THREE from 'three';
import { createSkinTextures, createTextileLibrary } from './textiles.js';
import {
  TAU,
  TORSO_FRAME_TOP,
  TORSO_MESH_TOP,
  CHARACTER_PRESETS,
  legSurfacePoint,
  closeNormalSeam,
  joinKnitNormals,
  createFigure,
} from './anatomy.js';
import { createAudioEngine } from './audio.js';
import { createSkirtDrape, createTearSystem, createYarnShadowPass, createStockingSim } from './physics.js';
import {
  PROVIDER_PRESETS,
  loadAIConfig,
  saveAIConfig,
  svgToTexture,
  generateAILook,
  generateAIPattern,
} from './ai.js';

const clamp = THREE.MathUtils.clamp;
const $ = (sel) => document.querySelector(sel);

// Custom ShaderMaterial outputs directly to sRGB framebuffer without linear-to-sRGB encoding,
// so parse hex strings into raw [0..1] sRGB components instead of Three.js's auto sRGB->Linear conversion.
function makeSrgbColor(hex) {
  return setSrgbColor(new THREE.Color(), hex);
}

function setSrgbColor(color, hex) {
  const clean = String(hex || '').trim().replace(/^#/, '');
  if (!/^[0-9a-f]{6}$/i.test(clean)) return color;
  const n = parseInt(clean, 16);
  return color.setRGB(((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255);
}

const stage = $('#stage');
const canvas = $('#scene');
const hint = $('#grabHint');

let renderer;
try {
  renderer = new THREE.WebGLRenderer({
    canvas,
    alpha: true,
    antialias: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: false,
  });
} catch (err) {
  const box = $('#error');
  box.hidden = false;
  box.textContent = '当前浏览器未能初始化 WebGL 视窗，请启用硬件加速后刷新页面。';
  throw err;
}
renderer.setClearColor(0x000000, 0);
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
const camera = new THREE.OrthographicCamera(-2, 2, 1.4, -1.4, 0.03, 25);

// 1x1 transparent fallback texture for unused custom image slots
const blankPixel = new THREE.DataTexture(new Uint8Array([0, 0, 0, 0]), 1, 1, THREE.RGBAFormat);
blankPixel.needsUpdate = true;

const fabric = { color: 1, skirt: 0, denier: 20, elastic: 65 };
const characterState = {
  preset: 'classic',
  skinHex: CHARACTER_PRESETS.classic.skinHex,
  roughBias: 0,
  mannequin: 0,
  thighScale: 1.0,
  hipScale: 1.0,
  heightScale: 1.0,
};

const wardrobe = createTextileLibrary(renderer);
const skinTextures = createSkinTextures(renderer);

const sharedUniforms = {
  fabric,
  inspectionLight: { value: 0 },
  silkPhase: { value: 0 },
  skirtStyle: { value: 0 },
  tartanTile: { value: wardrobe.skirts[1].map },
  // Character skin customization
  skinBaseColor: { value: makeSrgbColor(characterState.skinHex) },
  skinRoughBias: { value: 0 },
  mannequinMode: { value: 0 },
  // Custom stocking dye & uploaded graphic
  stockingTint: { value: makeSrgbColor('#4a1d28') },
  stockingTintMix: { value: 0 },
  customColorMode: { value: 0 },
  customGraphic: { value: blankPixel },
  customGraphicMix: { value: 0 },
  customGraphicRepeat: { value: new THREE.Vector2(3, 5) },
  // Custom skirt dye & uploaded map
  skirtCustomMap: { value: blankPixel },
  useSkirtCustomMap: { value: 0 },
  skirtCustomRepeat: { value: new THREE.Vector2(4, 2) },
  skirtTint: { value: makeSrgbColor('#3d526b') },
  skirtTintMix: { value: 0 },
};

const figure = createFigure(renderer, scene, wardrobe, skinTextures, sharedUniforms);
let poseMode = 'seated';
function applyPoseMode() {
  const standing = poseMode === 'standing';
  figure.body.children.forEach((part) => {
    part.visible = standing ? part !== figure.seatedPose : part === figure.seatedPose;
  });
  figure.legs.forEach((leg) => {
    leg.skin.visible = standing;
    leg.cloth.visible = standing;
  });
  figure.seatedFeet.visible = !standing;
  figure.seatedLegs.visible = !standing;
  figure.seatedPose.visible = !standing;
  hint.hidden = !standing;
  document.querySelectorAll('[data-pose]').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(btn.dataset.pose === poseMode));
  });
}
applyPoseMode();
const drape = createSkirtDrape(figure);
const tearSys = createTearSystem(figure, fabric);
const audio = createAudioEngine($('#soundOn'), $('#touchPulse'), fabric);
const sim = createStockingSim(figure, fabric, drape, audio, tearSys);
const renderYarnShadows = createYarnShadowPass(renderer, figure, fabric);

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
const inspectRay = new THREE.Raycaster();
const inspectPlane = new THREE.Plane();
const screenRight = new THREE.Vector3();
const screenUp = new THREE.Vector3();
const projectPt = new THREE.Vector3();
const dragPlane = new THREE.Plane();
const planeNormal = new THREE.Vector3();
const onPlane = new THREE.Vector3();

const clothMeshes = figure.legs.map((l) => l.cloth);
const inspectables = [
  figure.upperBody,
  figure.yoke,
  figure.pelvicSaddle,
  figure.waistband,
  figure.skirt,
  figure.hemFacing,
  figure.modalBriefs,
  ...clothMeshes,
];

let angle = 0;
let goalAngle = 0;
let pitch = 0.14;
let goalPitch = 0.14;
let currentView = 0;
let camHeight = 2.78;
let overviewHeight = 4.0;
let zoomFactor = 1;
const cameraFocus = new THREE.Vector3();

let activePointer = null;
let orbit = null;
let keyboardGrab = false;
let interacted = false;
let dressPinned = false;
let lastClock = 0;
let elapsed = 0;
let accumulator = 0;
let lastMeter = -1;
let toastTimer = null;

// Track custom uploaded / AI-generated textures for clean disposal
let activeCustomStockingTex = null;
let activeCustomPatternTex = null;
let activeCustomSkirtTex = null;
let activeBackdropUrl = null;
let aiReferenceDataUrl = null;

function effectiveFrameTop() {
  return TORSO_FRAME_TOP * figure.body.scale.y;
}

function effectiveMeshTop() {
  return TORSO_MESH_TOP * figure.body.scale.y;
}

function positionCamera() {
  const along = cameraFocus.x * Math.sin(angle) + cameraFocus.z * Math.cos(angle);
  const s = Math.sin(pitch);
  const top = effectiveMeshTop() - 0.032 - (camHeight * 0.5 + 0.6 * Math.abs(s) - along * s) / Math.cos(pitch);
  cameraFocus.y = Math.min(cameraFocus.y, effectiveFrameTop() - camHeight * 0.5, top);
  camera.position
    .set(Math.sin(angle) * 7 * Math.cos(pitch), 7 * Math.sin(pitch), Math.cos(angle) * 7 * Math.cos(pitch))
    .add(cameraFocus);
  camera.lookAt(cameraFocus);
  camera.updateMatrixWorld();

  const rightNear = 0.78 * Math.sin(angle) + 0.1 * Math.cos(angle) > 0;
  figure.legs[0].cloth.renderOrder = rightNear ? 1 : 2;
  figure.legs[1].cloth.renderOrder = rightNear ? 2 : 1;

  if (!interacted) {
    const p = figure.body.localToWorld(projectPt.copy(legSurfacePoint(0.59, 0.565, 1, 0.01))).project(camera);
    hint.style.left = `${((p.x + 1) * stage.clientWidth) / 2}px`;
    hint.style.top = `${((1 - p.y) * stage.clientHeight) / 2}px`;
  }
}

function constrainFocus() {
  const restY = poseMode === 'seated' ? 1.35 : effectiveFrameTop() - overviewHeight * 0.5;
  if (zoomFactor === 1) {
    cameraFocus.set(0, restY, 0);
    return;
  }
  const travel = (overviewHeight - camHeight) * 0.5;
  cameraFocus.y = clamp(
    cameraFocus.y,
    Math.max(0.13 + camHeight * 0.5, restY - travel * 1.35),
    Math.min(effectiveFrameTop() - camHeight * 0.5, restY + travel * 1.35)
  );
  const lat = Math.hypot(cameraFocus.x, cameraFocus.z);
  if (lat > 1.36) {
    cameraFocus.x *= 1.36 / lat;
    cameraFocus.z *= 1.36 / lat;
  }
}

function updateLens() {
  const aspect = stage.clientWidth / Math.max(1, stage.clientHeight);
  camHeight = overviewHeight / zoomFactor;
  constrainFocus();
  camera.left = (-camHeight * aspect) / 2;
  camera.right = -camera.left;
  camera.top = camHeight / 2;
  camera.bottom = -camera.top;
  camera.updateProjectionMatrix();
  positionCamera();
}

function resize() {
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  const aspectHeight = 2.28 / (w / Math.max(1, h));
  overviewHeight =
    poseMode === 'seated'
      ? clamp(aspectHeight, 2.5, 3.0)
      : clamp(aspectHeight, 3.96, effectiveFrameTop() - 0.16);
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.setSize(w, h, false);
  updateLens();
}
new ResizeObserver(resize).observe(stage);
resize();

// UI Helpers
function showToast(msg) {
  clearTimeout(toastTimer);
  const el = $('#toast');
  el.textContent = msg;
  el.classList.add('show');
  toastTimer = setTimeout(() => el.classList.remove('show'), 1800);
}

function onTap(btn, fn) {
  let start = null;
  btn.addEventListener('click', fn);
  btn.addEventListener(
    'touchstart',
    (e) => {
      const p = e.touches[0];
      start = e.touches.length === 1 ? [p.clientX, p.clientY] : null;
    },
    { passive: true }
  );
  btn.addEventListener('touchcancel', () => {
    start = null;
  });
  btn.addEventListener(
    'touchend',
    (e) => {
      const p = e.changedTouches[0];
      const o = start;
      start = null;
      if (!o || Math.hypot(p.clientX - o[0], p.clientY - o[1]) > 8) return;
      e.preventDefault();
      fn();
    },
    { passive: false }
  );
}

// Dock Dialog Coordination
const materialPanel = $('#materialPanel');
const materialsBtn = $('#materialsBtn');
const studioPanel = $('#studioPanel');
const studioBtn = $('#studioBtn');
const aiPanel = $('#aiPanel');
const aiBtn = $('#aiBtn');
const settingsPanel = $('#settingsPanel');
const settingsBtn = $('#settingsBtn');
const zoomSlider = $('#magnification');

const dockDialogs = [
  { dialog: materialPanel, btn: materialsBtn },
  { dialog: studioPanel, btn: studioBtn },
  { dialog: aiPanel, btn: aiBtn },
];

function setSettingsOpen(open) {
  settingsPanel.hidden = !open;
  settingsBtn.setAttribute('aria-expanded', String(open));
}

function openDockDialog(targetDialog, targetBtn) {
  if (targetDialog.open) {
    targetDialog.close();
    return;
  }
  setSettingsOpen(false);
  for (const { dialog } of dockDialogs) {
    if (dialog !== targetDialog && dialog.open) dialog.close();
  }
  targetDialog.show();
  targetBtn.setAttribute('aria-expanded', 'true');
}

for (const { dialog, btn } of dockDialogs) {
  onTap(btn, () => openDockDialog(dialog, btn));
  dialog.addEventListener('close', () => btn.setAttribute('aria-expanded', 'false'));
}

onTap(settingsBtn, () => {
  for (const { dialog } of dockDialogs) if (dialog.open) dialog.close();
  setSettingsOpen(settingsPanel.hidden);
  if (!settingsPanel.hidden) zoomSlider.focus({ preventScroll: true });
});

document.addEventListener('pointerdown', (e) => {
  if (!settingsPanel.hidden && !settingsPanel.contains(e.target) && !settingsBtn.contains(e.target)) {
    setSettingsOpen(false);
  }
});

// Cursor-anchored Zoom & Pan
function zoomAnchor(x, y) {
  const r = canvas.getBoundingClientRect();
  const ndc = new THREE.Vector2(((x - r.left) * 2) / r.width - 1, 1 - ((y - r.top) * 2) / r.height);
  inspectRay.setFromCamera(ndc, camera);
  const hit = inspectRay.intersectObjects(inspectables, false)[0];
  if (hit) return hit.point;
  inspectPlane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), cameraFocus);
  return inspectRay.ray.intersectPlane(inspectPlane, new THREE.Vector3()) || cameraFocus.clone();
}

function placeZoom(factor, anchor, x, y) {
  const r = canvas.getBoundingClientRect();
  zoomFactor = clamp(factor, 1, 8);
  const span = overviewHeight / zoomFactor;
  screenRight.setFromMatrixColumn(camera.matrixWorld, 0);
  screenUp.setFromMatrixColumn(camera.matrixWorld, 1);
  cameraFocus
    .copy(anchor)
    .addScaledVector(screenRight, (-(x - r.left - r.width / 2) * span) / r.height)
    .addScaledVector(screenUp, ((y - r.top - r.height / 2) * span) / r.height);
  updateLens();
  zoomSlider.value = String(zoomFactor);
  const label = `${zoomFactor.toFixed(2)}×`;
  $('#zoomValue').textContent = label;
  zoomSlider.setAttribute('aria-valuetext', label);
}

function zoomAt(factor, x, y) {
  const r = canvas.getBoundingClientRect();
  const px = x ?? r.left + r.width / 2;
  const py = y ?? r.top + r.height / 2;
  placeZoom(factor, zoomAnchor(px, py), px, py);
}

zoomSlider.addEventListener('input', () => zoomAt(Number(zoomSlider.value)));
onTap($('#resetZoomBtn'), () => {
  zoomAt(1);
  setSettingsOpen(false);
  settingsBtn.focus();
});

// Tab helper
function wireTabPair(tabA, tabB, onChange) {
  const tabs = [tabA, tabB];
  function select(idx) {
    tabs.forEach((t, i) => {
      const sel = i === idx;
      t.setAttribute('aria-selected', String(sel));
      t.tabIndex = sel ? 0 : -1;
      document.getElementById(t.getAttribute('aria-controls')).hidden = !sel;
    });
    onChange?.(idx);
  }
  tabs.forEach((t, i) => onTap(t, () => select(i)));
  return select;
}

const garmentTabs = [$('#stockingTab'), $('#skirtTab')];
wireTabPair(garmentTabs[0], garmentTabs[1], () => updateFabricLabel());
wireTabPair($('#charTab'), $('#imgTab'));

// Material Swatches & Custom Dye
function updateFabricLabel() {
  const isSkirt = garmentTabs[1].getAttribute('aria-selected') === 'true';
  const choice = isSkirt ? wardrobe.skirts[fabric.skirt] : wardrobe.stockings[fabric.color];
  $('#activeFabric').textContent = isSkirt ? choice.short : `${choice.name} · ${fabric.denier} D`;
  const sw = document.querySelector(isSkirt ? '[data-skirt][aria-pressed=true] canvas' : '[data-color][aria-pressed=true] canvas');
  if (sw) {
    const chip = materialsBtn.querySelector('.chip');
    chip.getContext('2d').drawImage(sw, 70, 0, 120, 140, 0, 0, chip.width, chip.height);
  }
}

function syncFabric(preserveCustomPattern = false) {
  const style = wardrobe.stockings[fabric.color];
  for (const leg of figure.legs) {
    leg.uniforms.uIvory.value = style.ivory;
    leg.uniforms.uDenier.value = fabric.denier;
    if (!preserveCustomPattern) {
      sharedUniforms.customColorMode.value = 0;
      leg.uniforms.uPatterned.value = style.map ? 1 : 0;
      if (style.map) {
        leg.uniforms.uYarnTile.value = style.map;
        leg.uniforms.uYarnRepeat.value.set(...style.repeat);
      }
    }
  }
  sharedUniforms.skirtStyle.value = fabric.skirt;
  if (wardrobe.skirts[fabric.skirt].map) {
    sharedUniforms.tartanTile.value = wardrobe.skirts[fabric.skirt].map;
  }
  for (const key of ['color', 'skirt']) {
    document.querySelectorAll(`[data-${key}]`).forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset[key] === fabric[key])));
  }
  $('#denier').value = String(fabric.denier);
  $('#elastic').value = String(fabric.elastic);
  $('#denValue').textContent = `${fabric.denier} D`;
  $('#elasticValue').textContent = `${fabric.elastic}%`;
  updateFabricLabel();
}

function paintSwatch(swatchCanvas, style, isSkirt, index) {
  const W = 320;
  const H = 128;
  swatchCanvas.width = W;
  swatchCanvas.height = H;
  const ctx = swatchCanvas.getContext('2d');
  const img = ctx.createImageData(W, H);
  const tile = style.map?.image;
  const texels = tile?.getContext('2d').getImageData(0, 0, tile.width, tile.height).data;
  const repeats = isSkirt ? [3.4, 1.35] : style.ivory ? [1.2, 0.52] : [10, 3.8];

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const u = x / W;
      const v = y / H;
      const phase = u * 13 + v * 3 + 0.65 * Math.sin(u * 7 - v * 2);
      const crest = Math.cos(phase);
      const shade = 0.84 + 0.13 * crest - 0.12 * Math.max(0, Math.cos(phase + 0.7)) ** 6;
      const thread = 2 * Math.cos(y * 2.76 + phase) + 1.5 * Math.cos(x * 2.22 + 0.76 * Math.sin(y * 2.7));
      const p = 4 * (y * W + x);
      let t = 0;
      if (tile) {
        const tx = Math.floor(((1 + u * repeats[0] + 0.035 * Math.sin(phase)) % 1) * tile.width);
        const ty = Math.floor(((1 + v * repeats[1] + 0.054 * Math.sin(phase + 0.5)) % 1) * tile.height);
        t = 4 * (ty * tile.width + tx);
      }
      for (let c = 0; c < 3; c++) {
        let base;
        if (isSkirt) {
          base = tile ? texels[t + c] : index === 3 ? [238, 237, 231][c] : [43, 47, 56][c];
          if (!index && Math.abs(v + 0.06 * Math.sin(phase) - 0.76) < 0.031) base = 185;
          if (!index && Math.abs(v + 0.06 * Math.sin(phase) - 0.88) < 0.021) base = 185;
        } else if (tile) {
          const cov = texels[t] / 255;
          const skin = [203, 170, 150][c];
          const dye = style.ivory ? [252, 249, 242][c] : [33, 32, 38][c];
          base = skin + (dye - skin) * cov;
        } else {
          base = style.ivory ? [238, 231, 214][c] : [53, 53, 61][c];
        }
        img.data[p + c] = clamp(base * shade + thread + (isSkirt ? 4 : 10) * Math.max(0, crest) ** 3, 0, 255);
      }
      img.data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function buildSwatches(container, styles, key) {
  for (const [idx, style] of styles.entries()) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'swatch';
    btn.dataset[key] = idx;
    btn.innerHTML = '<canvas aria-hidden="true"></canvas><span></span><i aria-hidden="true"><svg><use href="#ico-check"/></svg></i>';
    btn.querySelector('span').textContent = style.name;
    paintSwatch(btn.querySelector('canvas'), style, key === 'skirt', idx);
    onTap(btn, () => {
      fabric[key] = idx;
      if (key === 'skirt') {
        sharedUniforms.useSkirtCustomMap.value = 0;
        sharedUniforms.skirtTintMix.value = 0;
      } else {
        sharedUniforms.stockingTintMix.value = 0;
      }
      syncFabric(false);
    });
    container.append(btn);
  }
}
buildSwatches($('#stockingSwatches'), wardrobe.stockings, 'color');
buildSwatches($('#skirtSwatches'), wardrobe.skirts, 'skirt');

for (const key of ['denier', 'elastic']) {
  $(`#${key}`).addEventListener('input', (e) => {
    fabric[key] = +e.target.value;
    syncFabric(sharedUniforms.customColorMode.value > 0.5 || !!activeCustomPatternTex);
  });
}

function onStockingTintChange(e) {
  setSrgbColor(sharedUniforms.stockingTint.value, e.target.value);
  sharedUniforms.stockingTintMix.value = 1;
}
$('#stockingTintInput').addEventListener('input', onStockingTintChange);
$('#stockingTintInput').addEventListener('change', onStockingTintChange);
onTap($('#clearStockingTint'), () => {
  sharedUniforms.stockingTintMix.value = 0;
  showToast('已还原丝袜原色');
});

function onSkirtTintChange(e) {
  setSrgbColor(sharedUniforms.skirtTint.value, e.target.value);
  sharedUniforms.skirtTintMix.value = 1;
}
$('#skirtTintInput').addEventListener('input', onSkirtTintChange);
$('#skirtTintInput').addEventListener('change', onSkirtTintChange);
onTap($('#clearSkirtTint'), () => {
  sharedUniforms.skirtTintMix.value = 0;
  showToast('已还原短裙原色');
});

syncFabric();

// ==========================================
// Character Studio & Body Proportions
// ==========================================
document.querySelectorAll('[data-pose]').forEach((btn) => {
  onTap(btn, () => {
    release();
    poseMode = btn.dataset.pose;
    applyPoseMode();
    goalPitch = poseMode === 'seated' ? 0.14 : 0.01;
    if (reducedMotion) pitch = goalPitch;
    zoomFactor = 1;
    zoomSlider.value = '1';
    $('#zoomValue').textContent = '1.00×';
    zoomSlider.setAttribute('aria-valuetext', '1.00×');
    resize();
  });
});

function setBackdropGradient(inner, outer) {
  document.documentElement.style.setProperty('--bg-inner', inner);
  document.documentElement.style.setProperty('--bg-outer', outer);
}

const SKIN_TONE_SWATCHES = [
  { name: '瓷白冷调', hex: '#f6ddd5' },
  { name: '粉白柔和', hex: '#f1c7bc' },
  { name: '自然象牙', hex: '#edbeb0' },
  { name: '柔暖杏色', hex: '#e2ab92' },
  { name: '蜜糖小麦', hex: '#d39a79' },
  { name: '健康古铜', hex: '#b67a59' },
  { name: '深邃焦糖', hex: '#8b583e' },
  { name: '深棕乌木', hex: '#5f3b2a' },
];

function applyCharacterState(geometryChanged = true) {
  setSrgbColor(sharedUniforms.skinBaseColor.value, characterState.skinHex);
  sharedUniforms.skinRoughBias.value = characterState.roughBias;
  sharedUniforms.mannequinMode.value = characterState.mannequin;

  const xScale = characterState.hipScale * 0.55 + characterState.thighScale * 0.45;
  const zScale = characterState.thighScale * 0.65 + characterState.hipScale * 0.35;
  const yScale = characterState.heightScale;
  figure.body.scale.set(xScale, yScale, zScale);

  // Sync sliders & UI (avoid mutating color input value while native picker is active)
  const hexLower = characterState.skinHex.toLowerCase();
  const skinInput = $('#skinToneInput');
  if (skinInput.value.toLowerCase() !== hexLower) skinInput.value = hexLower;
  const skinHexLabel = $('#skinToneHex');
  if (skinHexLabel) skinHexLabel.textContent = hexLower;

  $('#skinGloss').value = String(characterState.roughBias);
  $('#skinGlossVal').textContent =
    characterState.mannequin > 0.5 ? '石膏哑光' : characterState.roughBias < -0.04 ? '光泽' : characterState.roughBias > 0.06 ? '柔雾' : '标准';
  $('#thighScale').value = String(characterState.thighScale);
  $('#thighScaleVal').textContent = `${characterState.thighScale.toFixed(2)}×`;
  $('#hipScale').value = String(characterState.hipScale);
  $('#hipScaleVal').textContent = `${characterState.hipScale.toFixed(2)}×`;
  $('#heightScale').value = String(characterState.heightScale);
  $('#heightScaleVal').textContent = `${characterState.heightScale.toFixed(2)}×`;

  document.querySelectorAll('[data-char-preset]').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(btn.dataset.charPreset === characterState.preset));
  });
  document.querySelectorAll('[data-skin-hex]').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(characterState.mannequin < 0.5 && btn.dataset.skinHex === hexLower));
  });
  if (geometryChanged) resize();
}

function applyCharacterPreset(key) {
  const preset = CHARACTER_PRESETS[key];
  if (!preset) return;
  characterState.preset = key;
  characterState.skinHex = preset.skinHex;
  characterState.roughBias = preset.roughBias;
  characterState.mannequin = preset.mannequin;
  characterState.thighScale = preset.thighScale;
  characterState.hipScale = preset.hipScale;
  characterState.heightScale = preset.heightScale;
  setBackdropGradient(preset.backdrop[0], preset.backdrop[1]);
  applyCharacterState(true);
}

const charPresetsEl = $('#charPresets');
for (const [key, preset] of Object.entries(CHARACTER_PRESETS)) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'preset-card';
  btn.dataset.charPreset = key;
  btn.setAttribute('aria-pressed', String(key === 'classic'));
  btn.innerHTML = `<span class="preset-dot" style="background:${preset.skinHex}"></span><span class="preset-meta"><b>${preset.name}</b><small>${preset.desc}</small></span>`;
  onTap(btn, () => {
    applyCharacterPreset(key);
    showToast(`已切换人物：${preset.name}`);
  });
  charPresetsEl.append(btn);
}

const skinSwatchesEl = $('#skinSwatches');
for (const tone of SKIN_TONE_SWATCHES) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'skin-dot';
  btn.dataset.skinHex = tone.hex.toLowerCase();
  btn.style.background = tone.hex;
  btn.title = tone.name;
  btn.setAttribute('aria-label', `选择肤色：${tone.name}`);
  btn.setAttribute('aria-pressed', String(tone.hex.toLowerCase() === characterState.skinHex.toLowerCase()));
  onTap(btn, () => {
    characterState.preset = 'custom';
    characterState.skinHex = tone.hex;
    characterState.mannequin = 0;
    applyCharacterState(false);
    showToast(`已切换肤色：${tone.name}`);
  });
  skinSwatchesEl.append(btn);
}

function onSkinToneChange(e) {
  characterState.preset = 'custom';
  characterState.skinHex = e.target.value;
  characterState.mannequin = 0;
  applyCharacterState(false);
}
$('#skinToneInput').addEventListener('input', onSkinToneChange);
$('#skinToneInput').addEventListener('change', onSkinToneChange);
$('#skinGloss').addEventListener('input', (e) => {
  characterState.preset = 'custom';
  characterState.roughBias = +e.target.value;
  applyCharacterState(false);
});
$('#thighScale').addEventListener('input', (e) => {
  characterState.preset = 'custom';
  characterState.thighScale = +e.target.value;
  applyCharacterState(true);
});
$('#hipScale').addEventListener('input', (e) => {
  characterState.preset = 'custom';
  characterState.hipScale = +e.target.value;
  applyCharacterState(true);
});
$('#heightScale').addEventListener('input', (e) => {
  characterState.preset = 'custom';
  characterState.heightScale = +e.target.value;
  applyCharacterState(true);
});
onTap($('#resetCharBtn'), () => {
  applyCharacterPreset('classic');
  showToast('已重置人物比例与肤色');
});

// ==========================================
// Custom Image Uploads (Stocking / Skirt / Backdrop)
// ==========================================
function loadUploadedTexture(file, repeatMode = true) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const tex = new THREE.Texture(img);
      tex.wrapS = repeatMode ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
      tex.wrapT = repeatMode ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
      tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.needsUpdate = true;
      URL.revokeObjectURL(url);
      resolve(tex);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('图片读取失败'));
    };
    img.src = url;
  });
}

$('#stockingFile').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    const tex = await loadUploadedTexture(file, true);
    activeCustomStockingTex?.dispose();
    activeCustomStockingTex = tex;
    sharedUniforms.customGraphic.value = tex;
    sharedUniforms.customGraphicMix.value = +$('#stockingImgAlpha').value;
    $('#clearStockingImg').hidden = false;
    showToast('已应用自定义丝袜印花图片');
  } catch (err) {
    showToast(err.message);
  }
  e.target.value = '';
});

onTap($('#clearStockingImg'), () => {
  activeCustomStockingTex?.dispose();
  activeCustomStockingTex = null;
  sharedUniforms.customGraphic.value = blankPixel;
  sharedUniforms.customGraphicMix.value = 0;
  $('#clearStockingImg').hidden = true;
  showToast('已清除自定义丝袜印花');
});

$('#stockingImgAlpha').addEventListener('input', (e) => {
  const v = +e.target.value;
  $('#stockingImgAlphaVal').textContent = `${Math.round(v * 100)}%`;
  if (activeCustomStockingTex) sharedUniforms.customGraphicMix.value = v;
});

$('#stockingImgRepeat').addEventListener('input', (e) => {
  const n = +e.target.value;
  $('#stockingImgRepeatVal').textContent = `${n}×`;
  sharedUniforms.customGraphicRepeat.value.set(n, Math.max(2, Math.round(n * 1.65)));
});

$('#skirtFile').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    const tex = await loadUploadedTexture(file, true);
    activeCustomSkirtTex?.dispose();
    activeCustomSkirtTex = tex;
    sharedUniforms.skirtCustomMap.value = tex;
    sharedUniforms.useSkirtCustomMap.value = 1;
    $('#clearSkirtImg').hidden = false;
    showToast('已应用自定义短裙面料图片');
  } catch (err) {
    showToast(err.message);
  }
  e.target.value = '';
});

onTap($('#clearSkirtImg'), () => {
  activeCustomSkirtTex?.dispose();
  activeCustomSkirtTex = null;
  sharedUniforms.skirtCustomMap.value = blankPixel;
  sharedUniforms.useSkirtCustomMap.value = 0;
  $('#clearSkirtImg').hidden = true;
  showToast('已还原预设短裙面料');
});

$('#skirtImgRepeat').addEventListener('input', (e) => {
  const n = +e.target.value;
  $('#skirtImgRepeatVal').textContent = `${n}×`;
  sharedUniforms.skirtCustomRepeat.value.set(n * 2.5, Math.max(1, n * 0.65));
});

$('#backdropFile').addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  if (activeBackdropUrl) URL.revokeObjectURL(activeBackdropUrl);
  activeBackdropUrl = URL.createObjectURL(file);
  $('#backdropImg').src = activeBackdropUrl;
  $('#backdropLayer').hidden = false;
  $('#clearBackdropImg').hidden = false;
  showToast('已更换自定义场景背景');
  e.target.value = '';
});

onTap($('#clearBackdropImg'), () => {
  if (activeBackdropUrl) URL.revokeObjectURL(activeBackdropUrl);
  activeBackdropUrl = null;
  $('#backdropImg').removeAttribute('src');
  $('#backdropLayer').hidden = true;
  $('#clearBackdropImg').hidden = true;
  showToast('已还原默认影棚背景');
});

$('#backdropBlur').addEventListener('input', (e) => {
  const px = +e.target.value;
  $('#backdropBlurVal').textContent = `${px} px`;
  $('#backdropImg').style.filter = `blur(${px}px)`;
});

$('#backdropDim').addEventListener('input', (e) => {
  const v = +e.target.value;
  $('#backdropDimVal').textContent = `${Math.round(v * 100)}%`;
  $('#backdropScrim').style.background = `rgba(16, 26, 32, ${v})`;
});

// ==========================================
// AI Stylist & Pattern Director
// ==========================================
let aiConfig = loadAIConfig();

function syncAIConfigUI() {
  $('#aiProviderSelect').value = aiConfig.preset || 'offline';
  $('#aiEndpointInput').value = aiConfig.endpoint || '';
  $('#aiModelInput').value = aiConfig.model || '';
  $('#aiKeyInput').value = aiConfig.apiKey || '';
  const isOffline = aiConfig.protocol === 'offline';
  $('#aiEndpointRow').hidden = isOffline;
  $('#aiModelRow').hidden = isOffline;
  $('#aiKeyRow').hidden = isOffline;
  $('#aiModeBadge').textContent = isOffline
    ? '离线免 Key'
    : `${PROVIDER_PRESETS[aiConfig.preset]?.label || aiConfig.preset} · ${aiConfig.model || '未指定'}`;
}
syncAIConfigUI();

$('#aiProviderSelect').addEventListener('change', (e) => {
  const key = e.target.value;
  const preset = PROVIDER_PRESETS[key];
  aiConfig = {
    ...aiConfig,
    preset: key,
    protocol: preset.protocol,
    endpoint: preset.endpoint,
    model: preset.model,
  };
  saveAIConfig(aiConfig);
  syncAIConfigUI();
});

for (const [id, prop] of [
  ['#aiEndpointInput', 'endpoint'],
  ['#aiModelInput', 'model'],
  ['#aiKeyInput', 'apiKey'],
]) {
  $(id).addEventListener('change', (e) => {
    aiConfig[prop] = e.target.value.trim();
    saveAIConfig(aiConfig);
    syncAIConfigUI();
  });
}

$('#aiPromptChips').querySelectorAll('button').forEach((btn) => {
  onTap(btn, () => {
    $('#aiPromptInput').value = btn.dataset.prompt;
  });
});

$('#aiRefFile').addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    aiReferenceDataUrl = String(reader.result);
    $('#aiRefPreview').src = aiReferenceDataUrl;
    $('#aiRefPreviewWrap').hidden = false;
    showToast('已载入参考图，可点击「AI 一键生成整体造型」');
  };
  reader.readAsDataURL(file);
  e.target.value = '';
});

onTap($('#clearAiRef'), () => {
  aiReferenceDataUrl = null;
  $('#aiRefPreview').removeAttribute('src');
  $('#aiRefPreviewWrap').hidden = true;
});

function setAIResult(text, isError = false) {
  const box = $('#aiResultBox');
  box.hidden = false;
  box.classList.toggle('error', isError);
  box.textContent = text;
}

function setAIBusy(busy) {
  $('#aiRunLookBtn').disabled = busy;
  $('#aiGenStockingBtn').disabled = busy;
  $('#aiGenSkirtBtn').disabled = busy;
  $('#aiRunLookBtn').textContent = busy ? 'AI 构思中...' : 'AI 一键生成整体造型';
}

function applyAILookResult(plan) {
  if (plan.characterPreset && CHARACTER_PRESETS[plan.characterPreset]) {
    applyCharacterPreset(plan.characterPreset);
  }
  if (plan.body) {
    if (typeof plan.body.thighScale === 'number') characterState.thighScale = clamp(plan.body.thighScale, 0.86, 1.18);
    if (typeof plan.body.hipScale === 'number') characterState.hipScale = clamp(plan.body.hipScale, 0.88, 1.18);
    if (typeof plan.body.heightScale === 'number') characterState.heightScale = clamp(plan.body.heightScale, 0.9, 1.12);
  }
  if (plan.skinTone && /^#[0-9a-f]{6}$/i.test(plan.skinTone)) {
    characterState.skinHex = plan.skinTone;
    characterState.mannequin = 0;
  }
  if (typeof plan.skinRoughBias === 'number') {
    characterState.roughBias = clamp(plan.skinRoughBias, -0.14, 0.22);
  }
  applyCharacterState();

  if (typeof plan.stockingStyle === 'number') fabric.color = clamp(Math.round(plan.stockingStyle), 0, 3);
  if (typeof plan.skirtStyle === 'number') fabric.skirt = clamp(Math.round(plan.skirtStyle), 0, 3);
  if (typeof plan.denier === 'number') fabric.denier = clamp(Math.round(plan.denier), 8, 60);
  if (typeof plan.elastic === 'number') fabric.elastic = clamp(Math.round(plan.elastic), 20, 95);

  if (plan.stockingTint && /^#[0-9a-f]{6}$/i.test(plan.stockingTint)) {
    setSrgbColor(sharedUniforms.stockingTint.value, plan.stockingTint);
    sharedUniforms.stockingTintMix.value = 1;
    $('#stockingTintInput').value = plan.stockingTint;
  } else {
    sharedUniforms.stockingTintMix.value = 0;
  }

  if (plan.skirtTint && /^#[0-9a-f]{6}$/i.test(plan.skirtTint)) {
    setSrgbColor(sharedUniforms.skirtTint.value, plan.skirtTint);
    sharedUniforms.skirtTintMix.value = 1;
    $('#skirtTintInput').value = plan.skirtTint;
  } else {
    sharedUniforms.skirtTintMix.value = 0;
  }
  sharedUniforms.useSkirtCustomMap.value = 0;
  syncFabric(false);

  if (typeof plan.sideLight === 'boolean') {
    $('#sideLight').checked = plan.sideLight;
    sharedUniforms.inspectionLight.value = Number(plan.sideLight);
  }
  if (typeof plan.stillAir === 'boolean') {
    $('#stillAir').checked = plan.stillAir;
  }
  if (plan.backdropInner && plan.backdropOuter) {
    setBackdropGradient(plan.backdropInner, plan.backdropOuter);
  }
}

onTap($('#aiRunLookBtn'), async () => {
  const prompt = $('#aiPromptInput').value.trim();
  if (!prompt && !aiReferenceDataUrl) {
    setAIResult('请先输入一段造型描述，或点击上方快捷标签 / 上传参考图。', true);
    return;
  }
  setAIBusy(true);
  setAIResult('正在解析创意需求并同步 3D 人物、织物与灯光...');
  try {
    const plan = await generateAILook(prompt, aiReferenceDataUrl, aiConfig);
    applyAILookResult(plan);
    setAIResult(plan.summary || 'AI 造型方案已应用到 3D 场景。');
    showToast('AI 整体造型已应用');
  } catch (err) {
    setAIResult(err.message || '调用 AI 失败，请检查配置', true);
  } finally {
    setAIBusy(false);
  }
});

async function runAIPattern(target) {
  const prompt = $('#aiPromptInput').value.trim() || (target === 'stocking' ? '金色星月暗纹提花' : '复古英伦绿金格纹');
  setAIBusy(true);
  setAIResult(`正在生成无缝矢量${target === 'stocking' ? '丝袜提花' : '短裙面料'}贴图...`);
  try {
    const res = await generateAIPattern(prompt, target, aiConfig);
    const { texture } = await svgToTexture(res.svg, renderer, 512);
    if (target === 'stocking') {
      activeCustomPatternTex?.dispose();
      activeCustomPatternTex = texture;
      const rep = Array.isArray(res.repeat) ? res.repeat : [6, 12];
      sharedUniforms.customColorMode.value = res.colorMode ? 1 : 0;
      for (const leg of figure.legs) {
        leg.uniforms.uPatterned.value = 1;
        leg.uniforms.uYarnTile.value = texture;
        leg.uniforms.uYarnRepeat.value.set(rep[0], rep[1]);
      }
      syncFabric(true);
      showToast('AI 丝袜提花已织入 3D 模型');
    } else {
      activeCustomSkirtTex?.dispose();
      activeCustomSkirtTex = texture;
      const rep = Array.isArray(res.repeat) ? res.repeat : [12, 3.3];
      sharedUniforms.skirtCustomMap.value = texture;
      sharedUniforms.skirtCustomRepeat.value.set(rep[0], rep[1]);
      sharedUniforms.useSkirtCustomMap.value = 1;
      sharedUniforms.skirtTintMix.value = 0;
      $('#clearSkirtImg').hidden = false;
      showToast('AI 短裙面料已应用到 18 褶百褶裙');
    }
    setAIResult(res.summary || 'AI 无缝矢量纹理已生成并应用。');
  } catch (err) {
    setAIResult(err.message || '纹理生成失败', true);
  } finally {
    setAIBusy(false);
  }
}

onTap($('#aiGenStockingBtn'), () => runAIPattern('stocking'));
onTap($('#aiGenSkirtBtn'), () => runAIPattern('skirt'));

// Tension Meter & Status
const meter = $('.meter');
for (let i = 0; i < 24; i++) meter.appendChild(document.createElement('i'));

function showStatus() {
  const grab = sim.getGrab();
  const count = figure.legs.reduce((n, l) => n + l.holes.length, 0);
  $('#condition span').textContent =
    grab?.pinned || dressPinned
      ? '织物已固定'
      : drape.pinch
        ? '裙摆受力中'
        : grab?.held
          ? '拉伸中'
          : count
            ? `已产生 ${count} 处破口`
            : '织物完好';
  $('#condition').classList.toggle('damaged', !!count);
  $('#repairBtn').hidden = !count;
  $('#undoTearBtn').hidden = !tearSys.hasUndo();
}

function showTension(val) {
  const pct = Math.round(clamp(val, 0, 1) * 100);
  if (pct === lastMeter) return;
  lastMeter = pct;
  $('#strain').textContent = `${pct}%`;
  Array.from(meter.children).forEach((el, i) => {
    el.className = (i + 0.5) / 24 <= pct / 100 ? (pct > 82 ? 'hot' : 'on') : '';
  });
}

// Raycasting & Interaction
function updateRay(e) {
  const rect = canvas.getBoundingClientRect();
  pointerNDC.set(((e.clientX - rect.left) / rect.width) * 2 - 1, 1 - ((e.clientY - rect.top) / rect.height) * 2);
  raycaster.setFromCamera(pointerNDC, camera);
}

function hitCloth() {
  if (poseMode !== 'standing') return null;
  const hits = raycaster.intersectObjects(
    [figure.skirt, figure.hemFacing, figure.waistband, figure.upperBody, figure.yoke, figure.pelvicSaddle, figure.modalBriefs, ...clothMeshes],
    false
  );
  if (!hits.length) return null;
  const near = hits[0];
  if (near.object === figure.hemFacing) return figure.hemAttachment(near);
  if (near.object === figure.skirt) return near;
  const leg = near.object.userData.leg;
  if (!leg) return { blocked: true };
  if (near.point.y < 0.02) return null;
  const row = clamp(Math.floor((1 - near.uv.y) * leg.mask.height), 0, leg.mask.height - 1);
  const col = clamp(Math.floor((near.uv.x % 1) * leg.mask.width), 0, leg.mask.width - 1);
  if (leg.pen.getImageData(col, row, 1, 1).data[0] < 35) return { blocked: true };
  return near;
}

function syncViewButtons() {
  document.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.view === currentView)));
}

function startOrbit(e) {
  orbit = { x: e.clientX, y: e.clientY, angle, pitch };
  goalAngle = angle;
  goalPitch = pitch;
  currentView = -1;
  syncViewButtons();
  canvas.style.cursor = 'grabbing';
}

function finishOrbit() {
  if (!orbit) return;
  angle = goalAngle;
  pitch = goalPitch;
  orbit = null;
  positionCamera();
  canvas.style.cursor = 'grab';
}

function release(broken = false) {
  audio.stopStroke();
  finishOrbit();
  dressPinned = false;
  drape.release();
  $('#unpinBtn').hidden = true;
  sim.releaseGrab(broken);
  const id = activePointer;
  activePointer = null;
  keyboardGrab = false;
  if (id !== null && canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
  canvas.style.cursor = 'grab';
  showStatus();
}

// Multi-touch Pinch Zoom & Middle/Alt Pan
const contacts = new Map();
let cameraGesture = null;

function touchFrame() {
  const [a, b] = contacts.values();
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, dist: Math.max(6, Math.hypot(a.x - b.x, a.y - b.y)) };
}

function startTwoFinger() {
  const f = touchFrame();
  cameraGesture = { kind: 'touch', scale: zoomFactor, dist: f.dist, anchor: zoomAnchor(f.x, f.y) };
}

canvas.addEventListener('contextmenu', (e) => e.preventDefault());

canvas.addEventListener(
  'wheel',
  (e) => {
    e.preventDefault();
    if (activePointer !== null || keyboardGrab || cameraGesture) return;
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? stage.clientHeight : 1;
    zoomAt(zoomFactor * Math.exp(-clamp(e.deltaY * unit, -500, 500) * 0.0019), e.clientX, e.clientY);
  },
  { passive: false }
);

canvas.addEventListener(
  'pointerdown',
  (e) => {
    if (e.pointerType === 'touch') {
      contacts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (contacts.size < 2 && !cameraGesture) return;
      if (contacts.size === 2) {
        if (activePointer !== null) release();
        startTwoFinger();
      }
      for (const id of contacts.keys()) canvas.setPointerCapture(id);
    } else if ((e.button === 1 || (e.button === 0 && e.altKey)) && !cameraGesture && activePointer === null && !keyboardGrab) {
      cameraGesture = { kind: 'mouse', id: e.pointerId, anchor: zoomAnchor(e.clientX, e.clientY) };
      canvas.setPointerCapture(e.pointerId);
    } else {
      return;
    }
    e.stopImmediatePropagation();
    e.preventDefault();
  },
  { capture: true }
);

canvas.addEventListener(
  'pointermove',
  (e) => {
    if (contacts.has(e.pointerId)) contacts.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (!cameraGesture) return;
    if (cameraGesture.kind === 'touch' && contacts.size >= 2) {
      const f = touchFrame();
      placeZoom((cameraGesture.scale * f.dist) / cameraGesture.dist, cameraGesture.anchor, f.x, f.y);
    } else if (cameraGesture.id === e.pointerId) {
      placeZoom(zoomFactor, cameraGesture.anchor, e.clientX, e.clientY);
    }
    e.stopImmediatePropagation();
    e.preventDefault();
  },
  { capture: true }
);

for (const ev of ['pointerup', 'pointercancel']) {
  window.addEventListener(
    ev,
    (e) => {
      const tracked = contacts.delete(e.pointerId);
      if (!cameraGesture || (!tracked && cameraGesture.id !== e.pointerId)) return;
      if (cameraGesture.kind === 'touch' && contacts.size >= 2) startTwoFinger();
      if (!contacts.size || cameraGesture.id === e.pointerId) cameraGesture = null;
      e.stopImmediatePropagation();
    },
    { capture: true }
  );
}

canvas.addEventListener('pointerdown', (e) => {
  if (activePointer !== null || keyboardGrab || !(e.button === 0 || e.button === 2)) return;
  const grab = sim.getGrab();
  const rotate = e.button === 2 || e.shiftKey;
  if ((grab?.pinned || dressPinned) && !rotate) {
    release();
    return;
  }
  goalAngle = angle;
  goalPitch = pitch;
  updateRay(e);
  const hit = rotate ? null : hitCloth();
  if (hit?.blocked) {
    e.preventDefault();
    return;
  }
  if (!hit) {
    startOrbit(e);
  } else if (hit.object === figure.skirt) {
    interacted = true;
    hint.classList.add('gone');
    sim.parkPatch();
    drape.begin(hit);
    audio.begin();
    camera.getWorldDirection(planeNormal);
    dragPlane.setFromNormalAndCoplanarPoint(planeNormal, hit.point);
    figure.glove.group.visible = true;
    canvas.style.cursor = 'grabbing';
    showStatus();
  } else {
    interacted = true;
    hint.classList.add('gone');
    sim.beginGrab(hit.object.userData.leg, hit.uv, hit.point, hit.face);
    camera.getWorldDirection(planeNormal);
    dragPlane.setFromNormalAndCoplanarPoint(planeNormal, hit.point);
    canvas.style.cursor = 'grabbing';
    showStatus();
  }
  canvas.classList.add('pointer-focus');
  activePointer = e.pointerId;
  canvas.setPointerCapture(e.pointerId);
  canvas.focus({ preventScroll: true });
  e.preventDefault();
});

canvas.addEventListener('pointermove', (e) => {
  if (activePointer !== null && activePointer !== e.pointerId) return;
  if (orbit) {
    goalAngle = orbit.angle - ((e.clientX - orbit.x) * TAU) / Math.max(340, stage.clientWidth * 0.9);
    goalPitch = clamp(orbit.pitch + (e.clientY - orbit.y) * 0.0021, -0.13, 0.17);
    if (reducedMotion) {
      angle = goalAngle;
      pitch = goalPitch;
      positionCamera();
    }
    return;
  }
  updateRay(e);
  if (drape.pinch && !dressPinned && activePointer === e.pointerId) {
    const pin = drape.pinch;
    if (raycaster.ray.intersectPlane(dragPlane, onPlane)) {
      const delta = onPlane.sub(pin.world);
      const limit = 0.78;
      const dist = delta.length();
      sim.setTension(Math.min(0.99, dist / limit));
      pin.delta
        .copy(delta)
        .clampLength(0, limit)
        .addScaledVector(planeNormal, -Math.min(0.3, dist * 0.48))
        .applyQuaternion(figure.body.quaternion.clone().invert())
        .divide(figure.body.scale);
      audio.drag(pin.delta, sim.getTension(), true);
    }
    return;
  }
  const grab = sim.getGrab();
  if (grab?.held && !grab.pinned && activePointer === e.pointerId) {
    if (raycaster.ray.intersectPlane(dragPlane, onPlane)) {
      sim.updateTarget(onPlane.sub(grab.worldAnchor), planeNormal, () => {
        release(true);
        showToast('丝袜已产生破口');
      });
    }
  }
});

for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(type, (e) => {
    if (e.pointerId !== activePointer) return;
    if (orbit && (sim.getGrab()?.pinned || dressPinned)) {
      finishOrbit();
      activePointer = null;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    } else {
      release();
    }
  });
}

window.addEventListener('blur', () => {
  contacts.clear();
  cameraGesture = null;
  release();
});

// Undo, Repair, Views, Guide, Ambient, Fullscreen, Immersive
function undoTear() {
  if (!tearSys.hasUndo()) return;
  release();
  sim.parkPatch();
  tearSys.undoLastTear();
  showStatus();
  showToast('已撤销最近一次破口');
}

function repairAll() {
  release();
  sim.parkPatch();
  sim.settleReflex();
  figure.dressHull.clear();
  drape.reset();
  sim.setTension(0);
  const sw = sim.getSwing();
  sw.x = sw.y = sw.vx = sw.vy = 0;
  tearSys.repairAll();
  showStatus();
  showToast('织物已复原');
}

onTap($('#undoTearBtn'), undoTear);
onTap($('#repairBtn'), repairAll);
onTap($('#unpinBtn'), () => release());

document.querySelectorAll('[data-view]').forEach((btn) => {
  onTap(btn, () => {
    release();
    applyPoseMode();
    currentView = +btn.dataset.view;
    const yaw = (currentView * Math.PI) / 2;
    goalAngle = angle + Math.atan2(Math.sin(yaw - angle), Math.cos(yaw - angle));
    goalPitch = poseMode === 'seated' ? 0.14 : 0.01;
    syncViewButtons();
    if (reducedMotion) {
      angle = goalAngle;
      pitch = goalPitch;
      positionCamera();
    }
  });
});

const guideDialog = $('#guideDialog');
onTap($('#helpBtn'), () => guideDialog.showModal());
guideDialog.addEventListener('click', (e) => {
  if (e.target === guideDialog) guideDialog.close();
});

const ambientToggle = $('#ambientToggle');
ambientToggle.addEventListener('click', () => {
  const playing = audio.toggleAmbient();
  ambientToggle.setAttribute('aria-pressed', String(playing));
});

const expandBtn = $('#expandBtn');
expandBtn.addEventListener('click', async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (stage.classList.contains('expand-fallback')) stage.classList.remove('expand-fallback');
    else if (stage.requestFullscreen) await stage.requestFullscreen();
    else stage.classList.add('expand-fallback');
  } catch {
    stage.classList.toggle('expand-fallback');
  }
});

function setImmersive(enabled) {
  if (enabled) {
    for (const { dialog } of dockDialogs) if (dialog.open) dialog.close();
    setSettingsOpen(false);
  }
  stage.classList.toggle('immersive', enabled);
  (enabled ? canvas : settingsBtn).focus({ preventScroll: true });
}
$('#enterImmersiveBtn').addEventListener('click', () => setImmersive(true));
$('#immersiveToggle').addEventListener('click', () => setImmersive(!stage.classList.contains('immersive')));

const stillAir = $('#stillAir');
$('#sideLight').addEventListener('change', (e) => {
  sharedUniforms.inspectionLight.value = Number(e.target.checked);
});

// Keyboard Interaction
const keys = new Set();
const keyDelta = new THREE.Vector3();

canvas.addEventListener('keydown', (e) => {
  canvas.classList.remove('pointer-focus');
  if (!e.ctrlKey && !e.metaKey && activePointer === null && !keyboardGrab && !cameraGesture) {
    if (e.key === '+' || e.key === '=' || e.key === '-' || e.key === '0') {
      e.preventDefault();
      zoomAt(e.key === '0' ? 1 : zoomFactor * (e.key === '-' ? 1 / 1.15 : 1.15));
      return;
    }
  }
  if (e.code === 'Space') {
    e.preventDefault();
    if (e.repeat || sim.getGrab()?.held || drape.pinch || activePointer !== null) return;
    let hit = null;
    for (const y of [-0.03, -0.21, -0.33]) {
      for (const x of [0.18, -0.18, 0, 0.3, -0.3]) {
        raycaster.setFromCamera(new THREE.Vector2(x, y), camera);
        const cand = hitCloth();
        if (cand?.object?.userData.leg) {
          hit = cand;
          break;
        }
      }
      if (hit) break;
    }
    if (!hit) {
      showToast('请先复原织物或切换视角');
      return;
    }
    interacted = true;
    hint.classList.add('gone');
    sim.beginGrab(hit.object.userData.leg, hit.uv, hit.point, hit.face);
    camera.getWorldDirection(planeNormal);
    keyboardGrab = true;
    keyDelta.set(0, 0, 0);
    showStatus();
  } else if (e.code.startsWith('Arrow') && keyboardGrab) {
    e.preventDefault();
    keys.add(e.code);
  } else if (e.code.startsWith('Arrow') && !sim.getGrab()?.held && !drape.pinch) {
    e.preventDefault();
    currentView = -1;
    syncViewButtons();
    if (e.code === 'ArrowLeft') goalAngle -= Math.PI / 18;
    if (e.code === 'ArrowRight') goalAngle += Math.PI / 18;
    if (e.code === 'ArrowUp') goalPitch = clamp(goalPitch + 0.04, -0.13, 0.17);
    if (e.code === 'ArrowDown') goalPitch = clamp(goalPitch - 0.04, -0.13, 0.17);
  }
});

window.addEventListener('keyup', (e) => {
  keys.delete(e.code);
  if (e.code === 'Space' && keyboardGrab && !sim.getGrab()?.pinned) release();
});

window.addEventListener('keydown', (e) => {
  const typing = e.target.matches('input,textarea,select,[contenteditable=true]');
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.code === 'KeyZ' && tearSys.hasUndo() && !guideDialog.open && !typing) {
    e.preventDefault();
    undoTear();
    return;
  }
  if (e.key === 'Escape') {
    if (stage.classList.contains('immersive')) {
      e.preventDefault();
      setImmersive(false);
    } else if (!settingsPanel.hidden) {
      setSettingsOpen(false);
      settingsBtn.focus();
    } else {
      for (const { dialog, btn } of dockDialogs) {
        if (dialog.open && !guideDialog.open) {
          dialog.close();
          btn.focus();
          break;
        }
      }
    }
    return;
  }
  if (guideDialog.open || typing || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  if (e.code === 'KeyR' || e.code === 'Digit2') repairAll();
  if (e.code === 'Digit1' && (sim.getGrab()?.held || drape.pinch)) {
    const grab = sim.getGrab();
    if (grab?.pinned || dressPinned) {
      release();
      return;
    }
    if (drape.pinch) dressPinned = true;
    else grab.pinned = true;
    const id = activePointer;
    activePointer = null;
    keyboardGrab = false;
    if (id !== null && canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
    $('#unpinBtn').hidden = false;
    showStatus();
  }
});

// Main 90Hz Physics + Render Loop
const windEpoch = performance.now();
function animate(ms) {
  requestAnimationFrame(animate);
  if (document.hidden) {
    lastClock = 0;
    return;
  }
  const dt = lastClock ? Math.min((ms - lastClock) / 1000, 0.055) : 1 / 60;
  const grab = sim.getGrab();
  if (lastClock && !grab && !drape.active && !orbit && Math.abs(goalPitch - pitch) < 0.001 && Math.abs(goalAngle - angle) < 0.001 && ms - lastClock < 32) {
    return;
  }
  lastClock = ms;
  elapsed += dt;

  const sm = reducedMotion ? 1 : 1 - Math.exp(-dt * (orbit ? 28 : 12));
  angle += (goalAngle - angle) * sm;
  pitch += (goalPitch - pitch) * sm;
  positionCamera();

  if (keyboardGrab && grab?.held) {
    const horiz = (keys.has('ArrowRight') ? 1 : 0) - (keys.has('ArrowLeft') ? 1 : 0);
    const vert = (keys.has('ArrowUp') ? 1 : 0) - (keys.has('ArrowDown') ? 1 : 0);
    keyDelta.x += horiz * Math.cos(angle) * dt * 0.5;
    keyDelta.z -= horiz * Math.sin(angle) * dt * 0.5;
    keyDelta.y += vert * dt * 0.5;
    sim.updateTarget(keyDelta, planeNormal, () => {
      release(true);
      showToast('丝袜已产生破口');
    });
  }

  sim.tickReflex(dt);
  accumulator += dt;
  const step = 1 / 90;
  const windTime = (ms - windEpoch) * 0.001;
  while (accumulator >= step) {
    figure.dressHull.clear();
    sim.stepPhysics(step);
    drape.step(step, sim.getGrab(), Math.max(0, windTime - accumulator + step), stillAir.checked ? 0 : reducedMotion ? 0.32 : 1);
    accumulator -= step;
  }
  drape.flush();

  const sw = sim.getSwing();
  const ref = sim.getReflex();
  figure.body.rotation.z = clamp(-sw.x * 0.54 + ref.balance * 0.018, -0.045, 0.045) + (reducedMotion ? 0 : Math.sin(elapsed * 0.77) * 0.0022);
  figure.body.position.x = Math.sin(figure.body.rotation.z) * 0.22;
  figure.body.updateMatrixWorld(true);

  const liveGrab = sim.getGrab();
  if (liveGrab) {
    sim.updateContactSkin();
    sim.updateMeshStrain();
    for (const leg of liveGrab.meshLegs) {
      const g = leg.cloth.geometry;
      g.computeVertexNormals();
      closeNormalSeam(g, leg.U, leg.V);
    }
    joinKnitNormals(figure.joinedStitches, figure.legs);
  }

  sim.poseHand(dt, angle);
  showTension(sim.getTension());
  sharedUniforms.silkPhase.value = reducedMotion ? 0 : (ms * 0.00068) % TAU;
  renderYarnShadows();
  renderer.render(scene, camera);
}

requestAnimationFrame(animate);
