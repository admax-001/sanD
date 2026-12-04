import * as THREE from 'three';
import {
  BASE_VERTEX_SHADER,
  CLOTH_VERTEX_SHADER,
  ABDOMEN_VERTEX_SHADER,
  PILE_VERTEX_SHADER,
  LEG_SKIN_FRAGMENT,
  PELVIS_SKIN_FRAGMENT,
  ABDOMEN_SKIN_FRAGMENT,
  STOCKING_FRAGMENT,
  BRIEFS_FRAGMENT,
  SKIRT_FRAGMENT,
  PILE_FRAGMENT,
  HEM_LINING_FRAGMENT,
  WAISTBAND_FRAGMENT,
} from './shaders.js';

export const TAU = Math.PI * 2;
const clamp = THREE.MathUtils.clamp;

export const TORSO_HEIGHT = 3.92;
export const NAVEL_HEIGHT = 4.185;
export const LOWER_ABDOMEN_Y = 4.004;
export const DRESS_CENTER_Z = -0.048;
export const TORSO_FRAME_TOP = NAVEL_HEIGHT + 0.17;
export const TORSO_MESH_TOP = TORSO_FRAME_TOP + 0.038;
export const SKIRT_FRONT_WAIST = NAVEL_HEIGHT - 0.149;
export const SKIRT_SEAM_Y = SKIRT_FRONT_WAIST - 0.145;
export const TIGHTS_TOP = SKIRT_FRONT_WAIST - 0.023;
export const MERGED_PELVIS = 3.68;

export const LEG_COLS = 128;
export const LEG_ROWS = 140;
export const SADDLE_START_ROW = Math.round((3.18 / TORSO_HEIGHT) * LEG_ROWS);
export const SADDLE_END_ROW = Math.ceil((3.42 / TORSO_HEIGHT) * LEG_ROWS);
export const WELDED_HEIGHT = (SADDLE_END_ROW * TORSO_HEIGHT) / LEG_ROWS;
export const SADDLE_ANGLE = 0.75 * Math.PI;

export const SKIRT_COLS = 18 * 32;
export const SKIRT_ROWS = 36;
export const SEAM_THICKNESS = 0.006;

export function smooth(lo, hi, value) {
  const t = clamp((value - lo) / (hi - lo), 0, 1);
  return t * t * (3 - 2 * t);
}

export function gauss(x, center, width) {
  const t = (x - center) / width;
  return Math.exp(-t * t);
}

/** Monotone cubic Hermite slope estimator (Fritsch-Carlson style) */
export function computeSlopes(rows) {
  return rows.map((row, i) =>
    row.map((_, k) => {
      if (k === 0) return 0;
      const prev = rows[Math.max(0, i - 1)];
      const next = rows[Math.min(rows.length - 1, i + 1)];
      const h0 = row[0] - prev[0];
      const h1 = next[0] - row[0];
      if (!h0) return (next[k] - row[k]) / h1;
      if (!h1) return (row[k] - prev[k]) / h0;
      const d0 = (row[k] - prev[k]) / h0;
      const d1 = (next[k] - row[k]) / h1;
      if (d0 * d1 <= 0) return 0;
      const w0 = 2 * h1 + h0;
      const w1 = h1 + 2 * h0;
      return (w0 + w1) / (w0 / d0 + w1 / d1);
    })
  );
}

export function evalSpline(rows, slopes, x, col) {
  let i = 0;
  while (i < rows.length - 2 && x > rows[i + 1][0]) i++;
  const a = rows[i];
  const b = rows[i + 1];
  const h = b[0] - a[0];
  const t = clamp((x - a[0]) / h, 0, 1);
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    (2 * t3 - 3 * t2 + 1) * a[col] +
    (t3 - 2 * t2 + t) * h * slopes[i][col] +
    (-2 * t3 + 3 * t2) * b[col] +
    (t3 - t2) * h * slopes[i + 1][col]
  );
}

// Sagittal leg anatomical profile: [height, halfWidth, frontZ, centerX, backZ]
const LEG_PROFILE = [
  [0, 0.15, 0.095, 0.54, -0.245],
  [0.22, 0.154, 0.101, 0.538, -0.258],
  [0.48, 0.184, 0.142, 0.528, -0.273],
  [0.69, 0.228, 0.195, 0.502, -0.307],
  [0.87, 0.253, 0.222, 0.466, -0.326],
  [1.08, 0.25, 0.241, 0.422, -0.313],
  [1.37, 0.227, 0.265, 0.375, -0.258],
  [1.5, 0.224, 0.291, 0.353, -0.22],
  [1.62, 0.232, 0.311, 0.343, -0.202],
  [1.71, 0.236, 0.313, 0.345, -0.202],
  [1.83, 0.241, 0.311, 0.35, -0.212],
  [2.0, 0.26, 0.328, 0.363, -0.234],
  [2.26, 0.298, 0.367, 0.382, -0.261],
  [2.54, 0.346, 0.396, 0.401, -0.315],
  [2.79, 0.389, 0.409, 0.421, -0.39],
  [3.03, 0.424, 0.413, 0.427, -0.453],
  [3.24, 0.435, 0.41, 0.425, -0.498],
  [3.42, 0.424, 0.401, 0.422, -0.508],
  [3.65, 0.405, 0.386, 0.414, -0.468],
  [3.92, 0.38, 0.35, 0.4, -0.45],
];
const LEG_SLOPES = computeSlopes(LEG_PROFILE);
export const sampleLegProfile = (y, k) => evalSpline(LEG_PROFILE, LEG_SLOPES, y, k);

// Torso cross-sections: [y, halfWidth, frontZ, backZ]
const TORSO_SECTIONS = [
  [2.86, 0.852, 0.409, -0.45],
  [2.98, 0.867, 0.411, -0.507],
  [3.12, 0.878, 0.411, -0.567],
  [3.26, 0.876, 0.41, -0.612],
  [3.39, 0.861, 0.407, -0.633],
  [3.51, 0.839, 0.407, -0.632],
  [3.65, 0.798, 0.413, -0.597],
  [3.8, 0.745, 0.427, -0.545],
  [3.92, 0.7, 0.436, -0.456],
  [4.01, 0.652, 0.432, -0.365],
  [4.115, 0.602, 0.417, -0.308],
  [NAVEL_HEIGHT, 0.566, 0.405, -0.291],
  [4.32, 0.521, 0.389, -0.286],
  [TORSO_MESH_TOP, 0.515, 0.385, -0.29],
];
const TORSO_SLOPES = computeSlopes(TORSO_SECTIONS);
function torsoSection(y) {
  return {
    width: evalSpline(TORSO_SECTIONS, TORSO_SLOPES, y, 1),
    front: evalSpline(TORSO_SECTIONS, TORSO_SLOPES, y, 2),
    back: evalSpline(TORSO_SECTIONS, TORSO_SLOPES, y, 3),
  };
}

const THIGH_ARCH = [
  [2.48, 0.082, 0.177, 0.175],
  [2.7, 0.057, 0.153, 0.146],
  [2.87, 0.045, 0.137, 0.122],
  [2.99, 0.044, 0.124, 0.096],
  [3.09, 0.048, 0.111, 0.068],
  [3.145, 0.054, 0.103, 0.049],
  [3.185, 0.055, 0.091, 0.037],
  [3.23, 0.045, 0.078, 0.033],
  [3.27, 0.031, 0.066, 0.027],
  [3.32, 0.016, 0.049, 0.02],
  [3.37, 0.005, 0.029, 0.013],
  [3.42, 0, 0, 0],
];
const ARCH_SLOPES = computeSlopes(THIGH_ARCH);

const LEG_OPENING = [
  [-180, 3.154],
  [-163, 3.158],
  [-151, 3.168],
  [-142, 3.186],
  [-135, 3.211],
  [-132.5, 3.244],
  [-132.36, 3.32],
  [-131.75, 3.428],
  [-131.3, 3.485],
  [-130.25, 3.532],
  [-128.7, 3.57],
  [-125.3, 3.64],
  [-120.5, 3.7],
  [-114.5, 3.75],
  [-103.8, 3.8],
  [-90, 3.84],
  [-76.6, 3.86],
  [-48, 3.881],
  [-22, 3.887],
  [0, 3.879],
  [24, 3.862],
  [42.5, 3.838],
  [53.6, 3.8],
  [70.1, 3.75],
  [83, 3.7],
  [93.8, 3.64],
  [105.3, 3.55],
  [115, 3.44],
  [120.2, 3.345],
  [123.9, 3.29],
  [128, 3.245],
  [135, 3.211],
  [143, 3.178],
  [154, 3.162],
  [168, 3.155],
  [180, 3.154],
];
const OPENING_SLOPES = computeSlopes(LEG_OPENING);
OPENING_SLOPES[0][1] = 0;
OPENING_SLOPES[OPENING_SLOPES.length - 1][1] = 0;

const SEAT_SECTIONS = [
  [2.94, 0.441, 0.214, 0.159],
  [3.0, 0.456, 0.236, 0.156],
  [3.065, 0.508, 0.267, 0.151],
  [3.16, 0.568, 0.279, 0.146],
  [3.28, 0.62, 0.242, 0.136],
  [3.4, 0.65, 0.202, 0.123],
  [3.47, 0.654, 0.18, 0.119],
  [3.56, 0.644, 0.152, 0.122],
  [3.68, 0.605, 0.112, 0.133],
  [3.81, 0.536, 0.078, 0.148],
  [3.92, 0.476, 0.052, 0.159],
];
const SEAT_SLOPES = computeSlopes(SEAT_SECTIONS);

export const PLEAT_FOLDS = [
  [0, 0, 0.035],
  [0.065, 0.061, 0.027],
  [0.14, 0.108, 0.002],
  [0.24, 0.151, -0.095],
  [0.3, 0.196, -0.109],
  [0.4, 0.29, -0.045],
  [0.5, 0.4, -0.012],
  [0.67, 0.56, 0.008],
  [0.86, 0.82, 0.021],
  [1, 1, 0.035],
];
const FOLD_SLOPES = computeSlopes(PLEAT_FOLDS);

export function foldDepth(phase) {
  return (evalSpline(PLEAT_FOLDS, FOLD_SLOPES, phase, 2) + 0.109) / 0.144;
}

export function pleatAmount(v) {
  return (0.99 - 0.42 * smooth(0.36, 1, v)) * (1 - smooth(0.82, 1, v));
}

export function waistFit(y) {
  return smooth(SKIRT_SEAM_Y - 0.267, SKIRT_SEAM_Y - 0.018, y);
}

function glutealFold(ax) {
  return 3.008 + 0.72 * (ax - 0.275) ** 2 + 0.035 * gauss(ax, 0, 0.11);
}

function pelvicSurface(y, sn, cs, sec) {
  const x = sec.width * sn;
  const ax = Math.abs(x);
  const mid = 0.5 * (sec.front + sec.back);
  const depth = 0.5 * (sec.front - sec.back);
  const front = Math.max(0, cs);
  const back = Math.max(0, -cs);
  const shaped = 1 - smooth(3.8, 3.975, y);

  const fY = glutealFold(ax);
  const seat = gauss(y, 3.38, 0.52) * smooth(fY - 0.18, fY + 0.14, y);
  const cheek = 0.048 * gauss(ax, 0.34, 0.32) * seat;
  const groove = (0.148 * gauss(y, 3.31, 0.36) + 0.041 * gauss(y, 3.65, 0.33)) * gauss(x, 0, 0.096 + 0.055 * smooth(3.3, 3.87, y));
  const sacrum = 0.023 * gauss(y, 3.99, 0.24) * gauss(x, 0, 0.091) + 0.008 * gauss(y, 3.91, 0.18) * gauss(ax, 0.245, 0.11);
  const backArc = Math.pow(back, 1 - 0.27 * shaped);
  const belly = 0.03 * gauss(x, 0, 0.39) * gauss(y, 3.86, 0.33) + 0.012 * gauss(x, 0, 0.3) * gauss(y, 3.54, 0.25);
  const iliac = 0.023 * gauss(ax, 0.55, 0.155) * gauss(y, 4.0, 0.25);

  return new THREE.Vector3(x, y, mid + depth * (front - backArc) + shaped * ((groove + sacrum - cheek) * back + (belly + iliac) * front));
}

function halfPelvis(y, side, s, c) {
  const sec = torsoSection(y);
  const theta = Math.atan2(c, side * s);
  if (Math.abs(theta) <= 0.75 * Math.PI + 1e-8) {
    const phi = (theta * 2) / 3;
    return pelvicSurface(y, side * Math.cos(phi), Math.sin(phi), sec);
  }
  const zBack = pelvicSurface(y, 0, -1, sec).z;
  const zFront = pelvicSurface(y, 0, 1, sec).z;
  return new THREE.Vector3(0, y, zBack + (zFront - zBack) * clamp(0.5 + c / Math.SQRT2, 0, 1));
}

export function stanceOffset(y, side) {
  return side < 0 ? 0.018 * (1 - smooth(2.76, 3.19, y)) : 0;
}

function inguinalCrease(x, y) {
  const ax = Math.abs(x);
  const h = 3.14 + 1.34 * ax - 0.52 * ax * ax;
  const reach = smooth(0.042, 0.17, ax) * (1 - smooth(0.53, 0.76, ax));
  const width = 0.08 + 0.044 * ax;
  return 0.048 * reach * gauss(y, h, width) * (1 - smooth(3.83, 3.916, y));
}

function adductorWidth(y, medial, c) {
  const gap = evalSpline(THIGH_ARCH, ARCH_SLOPES, y, 1);
  const rail = evalSpline(THIGH_ARCH, ARCH_SLOPES, y, c >= 0 ? 2 : 3);
  const q = (1 - medial) / (1 - Math.SQRT1_2);
  return gap + (rail - gap) * q + 0.075 * Math.max(0, q - 1) ** 2;
}

export function legCenter(y, side) {
  const bend = gauss(y, 1.6, 0.7);
  const support = 0.407 + 0.063 * (1 - smooth(0.32, 1.64, y)) - 0.044 * gauss(y, 1.63, 0.56) + 0.022 * smooth(2.1, 3.23, y);
  return {
    x: side * support + (side < 0 ? 0.009 * bend : 0),
    z: 0.5 * (sampleLegProfile(y, 2) + sampleLegProfile(y, 4)) + (side < 0 ? -0.085 + 0.01 * bend : 0.018) * (1 - smooth(2.53, 3.09, y)),
  };
}

function halfDepth(y) {
  return 0.5 * (sampleLegProfile(y, 2) - sampleLegProfile(y, 4));
}

function thighRaw(u, v, side) {
  const y = v * TORSO_HEIGHT;
  const a = (u - 0.5) * TAU;
  const s = Math.sin(a);
  const c = Math.cos(a);
  const medial = -s * side;
  const rx = sampleLegProfile(y, 1);
  const rz = halfDepth(y);
  const center = legCenter(y, side);

  const anterior = Math.max(0, c);
  const posterior = Math.max(0, -c);
  const joint = side < 0 ? 1.59 : 1.63;
  const h = (y - joint) / 0.147;
  const halfFace = 0.32 + 0.18 * clamp((h + 1) * 0.5, 0, 1);
  const capR = Math.hypot((medial - 0.055) / halfFace, h + 0.074 * medial);
  const facet = 0.023 * Math.exp(-Math.pow(capR, 2.65));
  const recess =
    0.023 * gauss(y, joint - 0.1, 0.1) * gauss(medial, -0.5, 0.25) +
    0.015 * gauss(y, joint - 0.05, 0.12) * gauss(medial, 0.56, 0.22) +
    0.007 * gauss(y, joint - 0.15, 0.065) * gauss(medial, 0.12, 0.36);
  const quad = 0.032 * gauss(y, joint + 0.24, 0.18) * gauss(medial, 0.58, 0.34);
  const tibial = 0.008 * gauss(y, joint - 0.245, 0.145) * gauss(medial, 0.065, 0.24);
  const plane = 0.014 * gauss(y, 2.39, 0.39) * gauss(medial, -0.25, 0.44);
  const tendon = 0.01 * gauss(y, 1.44, 0.17) * s * s;
  const calfHeads = 0.026 * gauss(y, 0.97, 0.24) * gauss(medial, 0.44, 0.27) + 0.016 * gauss(y, 1.05, 0.23) * gauss(medial, -0.4, 0.27);
  const hams = 0.016 * gauss(y, joint + 0.1, 0.25) * (gauss(medial, -0.58, 0.21) + 0.78 * gauss(medial, 0.58, 0.19));
  const popliteal = 0.02 * gauss(y, joint - 0.025 + 0.024 * medial, 0.15) * gauss(medial, 0.03, 0.58);
  const calf = 0.022 * gauss(y, 0.87, 0.3) * Math.max(0, medial) + 0.014 * gauss(y, 1.07, 0.24) * Math.max(0, -medial);
  const condyle = (0.01 + 0.005 * medial) * gauss(y, joint + 0.02, 0.13) * medial * medial;

  const p = new THREE.Vector3(
    center.x + (rx + calf + condyle) * s,
    y + stanceOffset(y, side),
    center.z + rz * c + (facet + quad + tibial + plane - recess - tendon) * anterior + (popliteal - hams - calfHeads) * posterior
  );

  if (y > 2.86) {
    const upper = halfPelvis(y, side, s, c);
    const blend = smooth(2.86, MERGED_PELVIS, y);
    const saddle =
      3.255 +
      0.016 * Math.min(1, Math.abs(c) / Math.SQRT1_2) -
      (0.036 + 0.033 * posterior) * smooth(0.5, 0.71, medial) * smooth(0.12, 0.65, Math.abs(c));
    const join = smooth(saddle - 0.139, saddle, y) * smooth(0.51, 0.705, medial);
    p.y += (y - p.y) * join;
    p.x += (upper.x - p.x) * blend;
    const depthBlend = THREE.MathUtils.lerp(smooth(2.86, 3.57, y), smooth(2.87, 3.44, y), posterior);
    p.z += (upper.z - p.z) * (depthBlend + (1 - depthBlend) * join);
    p.z -= 0.023 * gauss(y, 3.16, 0.161) * posterior;
    p.z += 0.009 * smooth(2.74, 3.14, y) * (1 - smooth(3.31, 3.67, y)) * gauss(medial, 0.1, 0.82) * anterior;
    if (y < 3.918) {
      const f = smooth(0.015, 0.24, p.z);
      const apron = 0.018 * gauss(p.x, 0, 0.29) * gauss(y, 3.64, 0.21);
      const under = 0.029 * gauss(p.x, 0, 0.23) * gauss(y, 3.255, 0.119);
      p.z += f * (0.62 * apron - under) * (1 - smooth(3.81, 3.916, y));
    }
  }

  if (medial > 0.42 && y > 2.48 && y < MERGED_PELVIS) {
    const inf = smooth(2.48, 2.71, y) * smooth(0.42, Math.SQRT1_2 - 1e-8, medial);
    const inner = side * adductorWidth(y, medial, c);
    const upperX = halfPelvis(y, side, s, c).x;
    const target = THREE.MathUtils.lerp(inner, upperX, smooth(3.27, WELDED_HEIGHT, y));
    p.x += inf * (target - p.x);
  }

  if (y > 2.96 && y < 3.62) {
    const turn = smooth(2.96, 3.13, y) * (1 - smooth(3.15, 3.61, y));
    p.z -= (p.z + 0.034) * turn * gauss(p.x, 0, 0.19) * 0.33;
  }

  return p;
}

function cutHeight(theta) {
  return evalSpline(LEG_OPENING, OPENING_SLOPES, THREE.MathUtils.radToDeg(Math.atan2(Math.sin(theta), Math.cos(theta))), 1);
}

function saddleFloor(f) {
  return cutHeight(SADDLE_ANGLE + (TAU - 2 * SADDLE_ANGLE) * f);
}

const SADDLE_COURSE = (SADDLE_START_ROW * TORSO_HEIGHT) / LEG_ROWS;

export function courseOffset(theta) {
  const angle = Math.abs(theta);
  const end = Math.sign(theta) * SADDLE_ANGLE;
  return smooth(SADDLE_ANGLE - 0.3, SADDLE_ANGLE, angle) * (cutHeight(angle < SADDLE_ANGLE ? end : theta) - SADDLE_COURSE);
}

export function courseHeight(h, offset) {
  return h + offset * (1 - smooth(0, 0.19, Math.abs(h - SADDLE_COURSE)));
}

function courseAtHeight(y, offset) {
  if (!offset || Math.abs(y - SADDLE_COURSE) >= 0.19) return y / TORSO_HEIGHT;
  let h = y;
  for (let i = 0; i < 5; i++) h += y - courseHeight(h, offset);
  return h / TORSO_HEIGHT;
}

export function legAzimuth(u, side) {
  const a = (u - 0.5) * TAU;
  return Math.atan2(Math.cos(a), side * Math.sin(a));
}

const ARCH_CENTER_Y = 3.55;
const ARCH_CENTER_Z = -0.035;
const ARCH_SAMPLES = 256;
const ARCH_OFFSETS = (() => {
  const contour = [];
  function push(theta, y) {
    const u = 0.5 + Math.atan2(Math.cos(theta), Math.sin(theta)) / TAU;
    const p = thighRaw(u, y / TORSO_HEIGHT, 1);
    const z = p.z - ARCH_CENTER_Z;
    const h = ARCH_CENTER_Y - p.y;
    contour.push([Math.atan2(z, h), Math.hypot(z, h)]);
  }
  for (let i = 0; i <= 80; i++) push(-SADDLE_ANGLE, THREE.MathUtils.lerp(3.63, saddleFloor(1), i / 80));
  for (let i = 1; i <= 160; i++) {
    const f = 1 - i / 160;
    push(SADDLE_ANGLE + (TAU - 2 * SADDLE_ANGLE) * f, saddleFloor(f));
  }
  for (let i = 1; i <= 80; i++) push(SADDLE_ANGLE, THREE.MathUtils.lerp(saddleFloor(0), 3.63, i / 80));
  const out = new Float64Array(ARCH_SAMPLES + 1);
  let k = 0;
  for (let i = 0; i <= ARCH_SAMPLES; i++) {
    const a = Math.PI * (i / ARCH_SAMPLES - 0.5);
    while (k < contour.length - 2 && a > contour[k + 1][0]) k++;
    const l = contour[k];
    const r = contour[k + 1];
    const oldR = THREE.MathUtils.lerp(l[1], r[1], clamp((a - l[0]) / (r[0] - l[0]), 0, 1));
    const depth = a >= 0 ? 0.454 : 0.496;
    const targetR = 1 / Math.hypot(Math.cos(a) / 0.396, Math.sin(a) / depth);
    out[i] = targetR - oldR;
  }
  return out;
})();

export function legSurfacePoint(u, v, side, gap = 0) {
  const p = thighRaw(u, v, side);
  const y = v * TORSO_HEIGHT;
  if (Math.abs(p.x) < 0.33 && y > 2.96 && y < ARCH_CENTER_Y) {
    const h = ARCH_CENTER_Y - p.y;
    const z = p.z - ARCH_CENTER_Z;
    const r = Math.hypot(h, z);
    const coord = clamp((Math.atan2(z, h) / Math.PI + 0.5) * ARCH_SAMPLES, 0, ARCH_SAMPLES - 1e-5);
    const idx = Math.floor(coord);
    const off = THREE.MathUtils.lerp(ARCH_OFFSETS[idx], ARCH_OFFSETS[idx + 1], coord - idx);
    const inf = (1 - smooth(0.085, 0.33, Math.abs(p.x))) * smooth(2.96, 3.12, y) * (1 - smooth(3.43, ARCH_CENTER_Y, y));
    p.y -= (off * inf * h) / r;
    p.z += (off * inf * z) / r;
  }

  if (y > 2.94 && y < TORSO_HEIGHT) {
    const cs = Math.cos((u - 0.5) * TAU);
    const ax = Math.abs(p.x);
    const h = p.y;
    const front = smooth(0.2, 0.68, cs) * smooth(0.043, 0.12, ax) * (1 - smooth(0.34, 0.55, ax)) * smooth(3.04, 3.18, h) * (1 - smooth(3.38, 3.6, h));
    if (front > 0) {
      const center = legCenter(y, side);
      const dx = (p.x - center.x) / sampleLegProfile(y, 1);
      const dh = (h - ARCH_CENTER_Y) / 0.396;
      const thigh = center.z + halfDepth(y) * Math.sqrt(Math.max(0, 1 - dx * dx));
      const belly = ARCH_CENTER_Z + 0.454 * Math.sqrt(Math.max(0, 1 - dh * dh)) - 0.13 * ax * ax;
      const overlap = Math.max(0, 0.072 - Math.abs(thigh - belly));
      const skin = Math.max(thigh, belly) + (overlap * overlap) / (4 * 0.072);
      p.z += 0.82 * front * (skin - p.z);
    }
    p.z -= smooth(0.045, 0.27, p.z) * inguinalCrease(p.x, h);

    const under = (1 - smooth(0.06, 0.205, ax)) * (1 - smooth(3.28, 3.5, h));
    const rear = (1 - under) * smooth(0.23, 0.68, -cs) * smooth(2.99, 3.19, h) * (1 - smooth(3.79, TORSO_HEIGHT, h)) * (1 - smooth(0.47, 0.69, ax));
    if (rear > 0) {
      const sy = h - (glutealFold(ax) - 3.008) * (1 - smooth(3.18, 3.49, h));
      const peak = evalSpline(SEAT_SECTIONS, SEAT_SLOPES, sy, 1);
      const inset = evalSpline(SEAT_SECTIONS, SEAT_SLOPES, sy, 2);
      const breadth = evalSpline(SEAT_SECTIONS, SEAT_SLOPES, sy, 3);
      const medial = 0.6 * Math.exp(-Math.pow(ax / (0.64 * breadth), 1.55)) + 0.4 * Math.max(0, 1 - ax / 0.33) ** 2;
      const target = -peak + inset * medial + 0.91 * Math.max(0, ax - 0.3) ** 2;
      p.z += rear * (target - p.z);
    }
  }

  if (y > 2.84 && y < 3.42 && p.z < -0.12) {
    const ax = Math.abs(p.x);
    const fY = glutealFold(ax);
    const span = smooth(0.004, 0.08, ax) * (1 - smooth(0.44, 0.72, ax));
    const back = smooth(0.18, 0.76, -Math.cos((u - 0.5) * TAU));
    const turn = 0.016 * gauss(p.y, fY - 0.007, 0.05) - 0.009 * gauss(p.y, fY + 0.095, 0.112);
    p.z += span * back * turn * smooth(2.84, 2.96, y) * (1 - smooth(3.23, 3.42, y));
  }

  if (gap) {
    const center = legCenter(y, side);
    const medial = -Math.sin((u - 0.5) * TAU) * side;
    const sewn = Math.max(smooth(3.18, MERGED_PELVIS, y), smooth(3.03, 3.31, y) * smooth(0.7, 0.96, medial));
    const dx = p.x - center.x * (1 - sewn);
    const dz = p.z - center.z;
    const r = Math.hypot(dx, dz) || 1;
    p.x += (gap * dx) / r;
    p.z += (gap * dz) / r;
  }
  return p;
}

function legSlicePoint(u, y, side, gap = 0) {
  let h = clamp(y - stanceOffset(y, side), 0, TORSO_HEIGHT);
  let p = legSurfacePoint(u, h / TORSO_HEIGHT, side, gap);
  for (let i = 0; i < 6 && Math.abs(y - p.y) > 0.0001; i++) {
    const next = clamp(h + y - p.y, 0, TORSO_HEIGHT);
    if (next === h) break;
    h = next;
    p = legSurfacePoint(u, h / TORSO_HEIGHT, side, gap);
  }
  return p;
}

export function closeNormalSeam(geometry, cols, rows) {
  const normals = geometry.attributes.normal;
  for (let j = 0; j <= rows; j++) {
    const i = j * (cols + 1);
    const k = i + cols;
    const x = normals.getX(i) + normals.getX(k);
    const y = normals.getY(i) + normals.getY(k);
    const z = normals.getZ(i) + normals.getZ(k);
    const inv = 1 / Math.max(1e-8, Math.hypot(x, y, z));
    normals.setXYZ(i, x * inv, y * inv, z * inv);
    normals.setXYZ(k, x * inv, y * inv, z * inv);
  }
  if (geometry.userData.legSide) {
    const seamCols = geometry.userData.legSide > 0 ? [cols / 8, (3 * cols) / 8] : [(5 * cols) / 8, (7 * cols) / 8];
    for (let j = SADDLE_END_ROW; j <= rows; j++) {
      for (const col of seamCols) {
        const i = j * (cols + 1) + col;
        const y = normals.getY(i);
        const z = normals.getZ(i);
        const n = Math.hypot(y, z) || 1;
        normals.setXYZ(i, 0, y / n, z / n);
      }
    }
  }
  normals.needsUpdate = true;
}

function buildGrid(U, V, evalPoint, side = 0) {
  const pos = [];
  const uv = [];
  const idx = [];
  for (let j = 0; j <= V; j++) {
    for (let i = 0; i <= U; i++) {
      const p = evalPoint(i / U, j / V);
      pos.push(p.x, p.y, p.z);
      uv.push(i / U, j / V);
    }
  }
  for (let j = 0; j < V; j++) {
    for (let i = 0; i < U; i++) {
      const a = j * (U + 1) + i;
      const b = a + U + 1;
      if (side && j >= SADDLE_START_ROW && side * Math.sin(((i + 0.5) / U - 0.5) * TAU) < -Math.SQRT1_2) continue;
      idx.push(a, a + 1, b + 1, a, b + 1, b);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.userData.legSide = side;
  g.setIndex(idx);
  g.computeVertexNormals();
  closeNormalSeam(g, U, V);
  g.computeBoundingSphere();
  return g;
}

function saddleRail(theta, side, y) {
  const u = 0.5 + Math.atan2(side * Math.cos(theta), Math.sin(theta)) / TAU;
  return legSurfacePoint(u, y / TORSO_HEIGHT, side);
}

function saddleNormal(theta, y) {
  const front = Math.sin(theta) > 0 ? 1 : -1;
  const angle = Math.abs(Math.atan2(Math.sin(theta), Math.cos(theta)));
  const d = 0.0015;
  let along;
  if (angle >= SADDLE_ANGLE - 1e-5 && Math.abs(y - cutHeight(theta)) < 0.0002) {
    along = saddleRail(theta + d, 1, cutHeight(theta + d)).sub(saddleRail(theta - d, 1, cutHeight(theta - d)));
  } else {
    along = saddleRail(theta, 1, y - d * front).sub(saddleRail(theta, 1, y + d * front));
  }
  const len = Math.hypot(along.y, along.z) || 1;
  return [along.z / len, -along.y / len];
}

function saddleCrown(theta, y, width, ny, nz) {
  const u = 0.5 + Math.atan2(Math.cos(theta), Math.sin(theta)) / TAU;
  const d = 0.001;
  const across = legSurfacePoint(u + d, y / TORSO_HEIGHT, 1).sub(legSurfacePoint(u - d, y / TORSO_HEIGHT, 1));
  const up = legSurfacePoint(u, (y + d) / TORSO_HEIGHT, 1).sub(legSurfacePoint(u, (y - d) / TORSO_HEIGHT, 1));
  const n = across.cross(up).normalize();
  const slope = n.x / Math.max(0.2, n.y * ny + n.z * nz);
  const limit = THREE.MathUtils.lerp(0.62, 0.24, smooth(-0.58, 0.48, nz)) + 0.56 * gauss(nz, 0, 0.43);
  return 0.25 * width * limit * Math.tanh(slope / limit);
}

function saddleSection(theta, y) {
  const [ny, nz] = saddleNormal(theta, y);
  const a = saddleRail(theta, -1, y);
  const b = saddleRail(theta, 1, y);
  const width = b.x - a.x;
  const bow = saddleCrown(theta, y, width, ny, nz);
  const relief = 0.008 * smooth(0.022, 0.087, width) * smooth(-0.17, -0.03, a.z) * (1 - smooth(3.29, 3.51, a.y));
  return { a, b, ny, nz, bow, relief, width };
}

function briefWaist(theta) {
  const f = Math.sin((clamp(theta, -0.75 * Math.PI, 0.75 * Math.PI) * 2) / 3);
  const front = Math.max(f, 0);
  const back = Math.max(-f, 0);
  return 3.914 - 0.302 * front * front - 0.092 * back ** 3 + 0.015 * (4 * back * back * (1 - back * back));
}

function riseHeight(h) {
  return h + (TIGHTS_TOP - TORSO_HEIGHT) * smooth(3.49, TORSO_HEIGHT, h);
}

function tightsForm(theta, side, y) {
  if (y <= TORSO_HEIGHT) return saddleRail(theta, side, y);
  const phi = (clamp(theta, -SADDLE_ANGLE, SADDLE_ANGLE) * 2) / 3;
  return pelvicSurface(y, side * Math.cos(phi), Math.sin(phi), torsoSection(y));
}

function tightsSupport(theta, side, y) {
  const p = tightsForm(theta, side, y);
  const across = tightsForm(theta + 0.002, side, y).sub(tightsForm(theta - 0.002, side, y));
  const up = tightsForm(theta, side, y + 0.001).sub(tightsForm(theta, side, y - 0.001));
  const n = across.cross(up).multiplyScalar(-side).normalize();
  const medial = -Math.cos(theta);
  const ax = Math.abs(p.x);
  const seam = smooth(0.48, Math.SQRT1_2, medial) * smooth(cutHeight(theta) - 0.1, cutHeight(theta), y);
  if (seam > 0 && y < WELDED_HEIGHT + 0.05) {
    const [ny, nz] = saddleNormal(theta, y);
    n.lerp(new THREE.Vector3(0, ny, nz), seam * 0.87).normalize();
  }
  n.x *= smooth(0.0001, 0.073, ax);
  n.normalize();
  const anterior = smooth(0.06, 0.29, p.z) * (1 - smooth(0.46, 0.68, ax)) * smooth(2.97, 3.17, p.y);
  n.lerp(new THREE.Vector3(0, 0, 1), 0.82 * anterior).normalize();
  const overBrief = smooth(-0.16, 0.012, y - cutHeight(theta)) * (1 - smooth(-0.02, 0.075, y - briefWaist(theta)));
  p.addScaledVector(n, 0.004 + 0.019 * overBrief);
  p.z += anterior * inguinalCrease(p.x, p.y) - overBrief * 0.039 * gauss(p.x, 0, 0.13) * gauss(p.y, 3.48, 0.3) * smooth(0.17, 0.43, -p.z);
  return p;
}

function buildTightsGeometry(U, V, side) {
  const stride = U + 1;
  const g = buildGrid(
    U,
    V,
    (u, v) => {
      const theta = legAzimuth(u, side);
      const y = riseHeight(courseHeight(v * TORSO_HEIGHT, courseOffset(theta)));
      if (y < 2.94) return legSurfacePoint(u, y / TORSO_HEIGHT, side, 0.004);
      if (Math.abs(theta) > SADDLE_ANGLE + 1e-5 && v * V > SADDLE_START_ROW + 0.001) return new THREE.Vector3();
      return tightsSupport(theta, side, y);
    },
    side
  );

  const { position, uv } = g.attributes;
  const indices = Array.from(g.index.array);
  const stations = [];
  function addStation(theta, row) {
    const u = 0.5 + Math.atan2(side * Math.cos(theta), Math.sin(theta)) / TAU;
    const col = Math.round(U * u);
    const h = courseHeight((row * TORSO_HEIGHT) / V, courseOffset(legAzimuth(col / U, side)));
    stations.push({ edge: row * stride + col, u: col / U, v: row / V, section: saddleSection(theta, riseHeight(h)) });
  }
  for (let j = SADDLE_END_ROW; j > SADDLE_START_ROW; j--) addStation(SADDLE_ANGLE, j);
  for (let i = 0; i <= U / 4; i++) addStation(SADDLE_ANGLE + ((TAU - 2 * SADDLE_ANGLE) * i) / (U / 4), SADDLE_START_ROW);
  for (let j = SADDLE_START_ROW + 1; j <= SADDLE_END_ROW; j++) addStation(-SADDLE_ANGLE, j);

  const bands = 8;
  const spareCols = U / 4 - 1;
  const frontCol = Math.round(stations[0].u * U);
  let prev = stations.map((s) => s.edge);
  let slot = 0;

  for (let k = 1; k <= bands; k++) {
    const f = k / bands;
    const row = [];
    for (let j = 0; j < stations.length; j++) {
      const s = stations[j];
      const col = frontCol - side * (1 + (slot % spareCols));
      const id = (SADDLE_START_ROW + 1 + Math.floor(slot / spareCols)) * stride + col;
      slot++;
      const p = new THREE.Vector3().fromBufferAttribute(position, s.edge);
      const bend = 0.2 * s.section.bow * f * (2 - f);
      p.x *= 1 - f;
      p.y += s.section.ny * bend;
      p.z += s.section.nz * bend;
      position.setXYZ(id, p.x, p.y, p.z);
      const seamU = THREE.MathUtils.lerp(stations[0].u, stations[stations.length - 1].u, j / (stations.length - 1));
      uv.setXY(id, THREE.MathUtils.lerp(s.u, seamU, f), THREE.MathUtils.lerp(s.v, 1, f));
      row.push(id);
      if (j) {
        const a = prev[j - 1];
        const b = prev[j];
        const c = row[j - 1];
        const d = id;
        if (side > 0) indices.push(a, c, b, b, c, d);
        else indices.push(a, b, c, b, d, c);
      }
    }
    prev = row;
  }

  g.setIndex(indices);
  g.computeVertexNormals();
  closeNormalSeam(g, U, V);
  g.computeBoundingSphere();
  return g;
}

export function joinKnitNormals(joinedStitches, legs) {
  for (const { copies, faces } of joinedStitches) {
    let x = 0;
    let y = 0;
    let z = 0;
    for (const { geometry, face } of faces) {
      const p = geometry.attributes.position.array;
      const ix = geometry.index.array;
      const a = 3 * ix[face];
      const b = 3 * ix[face + 1];
      const c = 3 * ix[face + 2];
      const ux = p[b] - p[a];
      const uy = p[b + 1] - p[a + 1];
      const uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a];
      const vy = p[c + 1] - p[a + 1];
      const vz = p[c + 2] - p[a + 2];
      x += uy * vz - uz * vy;
      y += uz * vx - ux * vz;
      z += ux * vy - uy * vx;
    }
    const inv = 1 / (Math.hypot(x, y, z) || 1);
    for (const { leg, index } of copies) {
      leg.cloth.geometry.attributes.normal.setXYZ(index, x * inv, y * inv, z * inv);
    }
  }
  for (const leg of legs) leg.cloth.geometry.attributes.normal.needsUpdate = true;
}

function abdomenAzimuth(u) {
  const s = u * 2 - 1;
  const a = Math.abs(s);
  return Math.sign(s) * (a < 0.32 ? (a / 0.32) * 0.26 : 0.26 + ((a - 0.32) / 0.68) * (Math.PI - 0.26));
}

function waistbandTop(nx, nz) {
  const front = nz / Math.hypot(0.55 * nx, nz);
  return SKIRT_FRONT_WAIST + 0.066 * (1 - front * front) + 0.023 * (1 - front);
}

function waistSeamHeight(nx, nz) {
  return SKIRT_SEAM_Y + 0.86 * (waistbandTop(nx, nz) - SKIRT_FRONT_WAIST);
}

function waistbandEase(nx, nz) {
  const front = Math.max(0, nz);
  return 0.003 + 0.008 * front * front + 0.004 * nx * nx;
}

function waistRadius(y, nx, nz) {
  const { width, front, back } = torsoSection(y);
  const depth = (front - back) / 2;
  const off = DRESS_CENTER_Z - (front + back) / 2;
  const a = (nx / width) ** 2 + (nz / depth) ** 2;
  const b = (nz * off) / (depth * depth);
  return (-b + Math.sqrt(b * b + a * (1 - (off / depth) ** 2))) / a;
}

function buildPinchGlove(scene, knitBump) {
  const group = new THREE.Group();
  group.visible = false;
  scene.add(group);

  const gloveMat = new THREE.MeshStandardMaterial({ color: 0xe3ddd1, roughness: 0.92, bumpMap: knitBump, bumpScale: 0.0008 });
  const cuffMat = new THREE.MeshStandardMaterial({ color: 0xbcb9ad, roughness: 1.0, bumpMap: knitBump, bumpScale: 0.001 });
  const seamMat = new THREE.MeshStandardMaterial({ color: 0xbdb5a2, roughness: 1.0 });
  const joints = [];

  function loftSection(rows, mat, parent, depthScale) {
    const curve = new THREE.CatmullRomCurve3(rows.map((r) => new THREE.Vector3(r[0], r[1], r[2])));
    const geom = buildGrid(18, (rows.length - 1) * 5, (u, v) => {
      const p = curve.getPoint(v);
      const t = curve.getTangent(v);
      const across = new THREE.Vector3(0, 0, 1).cross(t).normalize();
      const depth = t.clone().cross(across);
      const phase = v * (rows.length - 1);
      const j = Math.min(rows.length - 2, Math.floor(phase));
      const f = phase - j;
      const r = THREE.MathUtils.lerp(rows[j][3], rows[j + 1][3], f * f * (3 - 2 * f));
      return p.addScaledVector(across, r * Math.cos(TAU * u)).addScaledVector(depth, r * depthScale * Math.sin(TAU * u));
    });
    parent.add(new THREE.Mesh(geom, mat));
  }

  loftSection(
    [
      [0.154, 0.025, 0.012, 0.005],
      [0.188, 0.025, 0.012, 0.061],
      [0.24, 0.018, 0.02, 0.084],
      [0.304, 0.006, 0.03, 0.078],
      [0.355, -0.004, 0.039, 0.063],
      [0.409, -0.012, 0.045, 0.053],
    ],
    gloveMat,
    group,
    0.69
  );

  function addFinger(rows, spread) {
    const root = new THREE.Vector3(...rows[0].slice(0, 3));
    const joint = new THREE.Group();
    joint.position.copy(root);
    group.add(joint);
    joints.push({ joint, spread });
    loftSection(
      rows.map(([x, y, z, r]) => [x - root.x, y - root.y, z - root.z, r]),
      gloveMat,
      joint,
      0.84
    );
  }

  // Index, thumb, middle, ring, pinky
  addFinger([[0.24, 0.03, 0.019, 0.039], [0.158, 0.065, 0.01, 0.031], [0.103, 0.071, 0.009, 0.027], [0.048, 0.041, 0.004, 0.021], [0.012, 0.017, 0, 0.016], [0, 0.01, 0, 0.003]], -0.22);
  addFinger([[0.27, -0.012, 0.031, 0.043], [0.196, -0.045, 0.044, 0.034], [0.117, -0.058, 0.039, 0.03], [0.067, -0.043, 0.02, 0.023], [0.019, -0.015, 0.004, 0.017], [0.001, -0.009, 0, 0.003]], 0.25);
  addFinger([[0.24, 0.064, -0.005, 0.03], [0.175, 0.102, -0.012, 0.027], [0.115, 0.091, -0.019, 0.023], [0.089, 0.056, -0.015, 0.017], [0.105, 0.036, -0.007, 0.003]], -0.14);
  addFinger([[0.268, 0.061, -0.035, 0.029], [0.217, 0.099, -0.046, 0.025], [0.169, 0.087, -0.058, 0.021], [0.15, 0.055, -0.048, 0.017], [0.168, 0.042, -0.032, 0.003]], -0.11);
  addFinger([[0.292, 0.045, -0.052, 0.022], [0.257, 0.077, -0.067, 0.02], [0.218, 0.069, -0.077, 0.017], [0.211, 0.045, -0.067, 0.014], [0.226, 0.039, -0.052, 0.003]], -0.09);

  const cuffAxis = new THREE.Vector3(1, -0.14, 0.12).normalize();
  const cuffRings = [
    [0.063, 0],
    [0.066, 0.004],
    [0.061, 0.042],
    [0.064, 0.047],
    [0.064, 0.052],
    [0.059, 0.055],
    [0.053, 0.052],
    [0.051, 0.04],
  ];
  const cuff = new THREE.Mesh(new THREE.LatheGeometry(cuffRings.map(([r, v]) => new THREE.Vector2(r, v)), 36), cuffMat);
  cuff.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), cuffAxis);
  cuff.position.set(0.354, -0.002, 0.038);
  group.add(cuff);

  const innerCap = new THREE.Mesh(new THREE.CircleGeometry(0.053, 36), new THREE.MeshStandardMaterial({ color: 0x56564f, roughness: 1, side: THREE.DoubleSide }));
  innerCap.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), cuffAxis);
  innerCap.position.copy(cuff.position).addScaledVector(cuffAxis, 0.038);
  group.add(innerCap);

  for (const dy of [-0.022, 0, 0.022]) {
    const seamCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.217, 0.022 + dy, 0.069),
      new THREE.Vector3(0.25, 0.02 + dy, 0.079),
      new THREE.Vector3(0.288, 0.014 + dy, 0.081),
      new THREE.Vector3(0.322, 0.008 + dy * 0.76, 0.08),
    ]);
    group.add(new THREE.Mesh(new THREE.TubeGeometry(seamCurve, 12, 0.0016, 5, false), seamMat));
  }

  return { group, joints };
}

export const CHARACTER_PRESETS = {
  classic: {
    name: '经典纤细',
    desc: '自然冷白 · 标准比例',
    skinHex: '#edbeb0',
    roughBias: 0,
    mannequin: 0,
    thighScale: 1.0,
    hipScale: 1.0,
    heightScale: 1.0,
    backdrop: ['#7a939a', '#1b2e38'],
  },
  athletic: {
    name: '运动健美',
    desc: '小麦光泽 · 紧致线条',
    skinHex: '#d39a79',
    roughBias: -0.07,
    mannequin: 0,
    thighScale: 1.06,
    hipScale: 1.02,
    heightScale: 1.03,
    backdrop: ['#877b72', '#262326'],
  },
  curvy: {
    name: '柔美丰腴',
    desc: '暖粉瓷肌 · 丰润曲线',
    skinHex: '#f1c7bc',
    roughBias: 0.02,
    mannequin: 0,
    thighScale: 1.11,
    hipScale: 1.12,
    heightScale: 0.97,
    backdrop: ['#8d7e87', '#2c2530'],
  },
  tall: {
    name: '高挑模特',
    desc: '清冷白皙 · 修长轮廓',
    skinHex: '#f3d1c8',
    roughBias: 0.01,
    mannequin: 0,
    thighScale: 0.93,
    hipScale: 0.95,
    heightScale: 1.08,
    backdrop: ['#6d8492', '#172531'],
  },
  mannequin: {
    name: '素描人台',
    desc: '哑光石膏 · 纯粹织物观察',
    skinHex: '#d9d6cf',
    roughBias: 0.2,
    mannequin: 1,
    thighScale: 1.0,
    hipScale: 1.0,
    heightScale: 1.0,
    backdrop: ['#667277', '#21292e'],
  },
};

export function createFigure(renderer, scene, wardrobe, skinTextures, shared) {
  const body = new THREE.Group();
  scene.add(body);

  // 1D Hem Contact Shadow Texture (192 azimuthal bins)
  const edgeBins = 192;
  const edgePixels = new Uint8Array(edgeBins * 4);
  const edgeTexture = new THREE.DataTexture(edgePixels, edgeBins, 1, THREE.RGBAFormat);
  edgeTexture.wrapS = THREE.RepeatWrapping;
  edgeTexture.minFilter = THREE.LinearFilter;
  edgeTexture.magFilter = THREE.LinearFilter;
  const edgeHeight = new Float32Array(edgeBins);
  const edgeRadius = new Float32Array(edgeBins);

  function updateEdgeShadow(attr, segs) {
    edgeHeight.fill(Infinity);
    const binAngle = (x, z) => (Math.atan2(x, z + 0.048) / TAU) * edgeBins;
    for (let i = 0; i < segs; i++) {
      const x = attr.getX(i);
      const z = attr.getZ(i);
      const x1 = attr.getX(i + 1);
      const z1 = attr.getZ(i + 1);
      const a = binAngle(x, z);
      let b = binAngle(x1, z1);
      if (b - a > edgeBins / 2) b -= edgeBins;
      if (b - a < -edgeBins / 2) b += edgeBins;
      const y = attr.getY(i);
      const y1 = attr.getY(i + 1);
      for (let k = Math.ceil(Math.min(a, b) - 0.5); k <= Math.floor(Math.max(a, b) - 0.5); k++) {
        const t = (k + 0.5 - a) / (b - a || 1);
        const bin = (k + edgeBins) % edgeBins;
        const h = y + (y1 - y) * t;
        if (h < edgeHeight[bin]) {
          edgeHeight[bin] = h;
          edgeRadius[bin] = Math.hypot(x + (x1 - x) * t, z + (z1 - z) * t + 0.048);
        }
      }
    }
    for (let k = 0; k < edgeBins; k++) {
      const i = 4 * k;
      edgePixels[i] = 255 * clamp((edgeHeight[k] - 2.1) / 1.9, 0, 1);
      edgePixels[i + 1] = 255 * clamp(edgeRadius[k] / 1.95, 0, 1);
      edgePixels[i + 3] = 255;
    }
    edgeTexture.needsUpdate = true;
  }

  function makeSkinUniforms(tiles, ox, oy) {
    return {
      uDermis: { value: skinTextures.dermis },
      uGrain: { value: skinTextures.grain },
      uSkinTiles: { value: tiles },
      uSkinOffset: { value: new THREE.Vector2(ox, oy) },
      uEdgeTexture: { value: edgeTexture },
      uInspectionLight: shared.inspectionLight,
      uSkinBaseColor: shared.skinBaseColor,
      uSkinRoughBias: shared.skinRoughBias,
      uMannequinMode: shared.mannequinMode,
    };
  }

  // Legs + Stockings
  function createLeg(side) {
    const U = LEG_COLS;
    const V = LEG_ROWS;
    const offsets = Array.from({ length: U + 1 }, (_, i) => courseOffset(legAzimuth(i / U, side)));
    const atY = (u, v) => courseHeight(v * TORSO_HEIGHT, offsets[Math.round(u * U)]);

    const skinMat = new THREE.ShaderMaterial({
      vertexShader: BASE_VERTEX_SHADER,
      fragmentShader: LEG_SKIN_FRAGMENT,
      uniforms: {
        ...makeSkinUniforms(3, side < 0 ? 0.23 : 0.78, side < 0 ? 0.64 : 0.17),
        uSide: { value: side < 0 ? 1 : -1 },
        uYarnLightMatrix: { value: new THREE.Matrix4() },
        uYarnDepth: { value: null },
        uYarnCoverage: { value: null },
      },
    });
    const skin = new THREE.Mesh(
      buildGrid(U, V, (u, v) => legSurfacePoint(u, atY(u, v) / TORSO_HEIGHT, side), side),
      skinMat
    );
    body.add(skin);

    const mask = document.createElement('canvas');
    mask.width = 1024;
    mask.height = 1536;
    const pen = mask.getContext('2d', { willReadFrequently: true });
    pen.fillStyle = '#ffffff';
    pen.fillRect(0, 0, mask.width, mask.height);
    const texture = new THREE.CanvasTexture(mask);
    texture.wrapS = THREE.RepeatWrapping;
    texture.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy());

    const uniforms = {
      uEdgeTexture: { value: edgeTexture },
      uInspectionLight: shared.inspectionLight,
      uIntegrity: { value: texture },
      uIvory: { value: 0 },
      uSilkPhase: shared.silkPhase,
      uPatterned: { value: 0 },
      uYarnTile: { value: wardrobe.stockings[2].map },
      uYarnRepeat: { value: new THREE.Vector2(1, 1) },
      uDenier: { value: shared.fabric.denier },
      uStockingTint: shared.stockingTint,
      uStockingTintMix: shared.stockingTintMix,
      uCustomColorMode: shared.customColorMode,
      uCustomGraphic: shared.customGraphic,
      uCustomGraphicMix: shared.customGraphicMix,
      uCustomGraphicRepeat: shared.customGraphicRepeat,
    };

    const clothMat = new THREE.ShaderMaterial({
      vertexShader: CLOTH_VERTEX_SHADER,
      fragmentShader: STOCKING_FRAGMENT,
      uniforms,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const clothGeom = buildTightsGeometry(U, V, side);
    const restWale = new Float32Array(clothGeom.attributes.position.count * 3);
    const verts = clothGeom.attributes.position;
    const lo = new THREE.Vector3();
    const hi = new THREE.Vector3();
    for (let j = 0; j <= V; j++) {
      for (let i = 0; i <= U; i++) {
        lo.fromBufferAttribute(verts, Math.max(0, j - 1) * (U + 1) + i);
        hi.fromBufferAttribute(verts, Math.min(V, j + 1) * (U + 1) + i);
        hi.sub(lo).normalize().toArray(restWale, 3 * (j * (U + 1) + i));
      }
    }
    clothGeom.setAttribute('restWale', new THREE.BufferAttribute(restWale, 3));
    clothGeom.setAttribute('stretch', new THREE.BufferAttribute(new Float32Array((U + 1) * (V + 1)), 1));

    const cloth = new THREE.Mesh(clothGeom, clothMat);
    cloth.frustumCulled = false;
    cloth.renderOrder = side < 0 ? 1 : 2;
    body.add(cloth);

    const leg = {
      U,
      V,
      side,
      skin,
      cloth,
      uniforms,
      mask,
      pen,
      texture,
      rest: clothGeom.attributes.position.array.slice(),
      baseSkin: skin.geometry.attributes.position.array.slice(),
      baseCloth: clothGeom.attributes.position.array.slice(),
      holes: [],
    };
    cloth.userData.leg = leg;
    return leg;
  }

  const legs = [createLeg(-1), createLeg(1)];

  const seatedPose = new THREE.Group();
  const seatedLegs = new THREE.Group();
  const seatedFeet = new THREE.Group();
  seatedPose.add(seatedLegs, seatedFeet);
  body.add(seatedPose);

  // Simple static foot prototype: ellipsoidal feet and toes with a translucent stocking shell.
  const feet = [];
  const footGeometry = new THREE.SphereGeometry(1, 24, 16);
  const footSkinMaterial = new THREE.MeshStandardMaterial({ color: 0xedbeb0, roughness: 0.72 });
  footSkinMaterial.onBeforeRender = () => footSkinMaterial.color.copy(shared.skinBaseColor.value);
  const footSoleMaterial = new THREE.MeshStandardMaterial({ color: 0xd4a99b, roughness: 0.86 });
  footSoleMaterial.onBeforeRender = () => footSoleMaterial.color.copy(shared.skinBaseColor.value).multiplyScalar(0.82);

  function addKnitAttributes(geometry, waleAt) {
    const position = geometry.attributes.position;
    const restWale = new Float32Array(position.count * 3);
    const riseWeave = new Float32Array(position.count * 3);
    const stretch = new Float32Array(position.count);
    const wale = new THREE.Vector3();
    for (let i = 0; i < position.count; i++) {
      waleAt(i, wale).normalize().toArray(restWale, i * 3);
    }
    geometry.setAttribute('restWale', new THREE.BufferAttribute(restWale, 3));
    geometry.setAttribute('riseWeave', new THREE.BufferAttribute(riseWeave, 3));
    geometry.setAttribute('stretch', new THREE.BufferAttribute(stretch, 1));
  }

  addKnitAttributes(footGeometry, (_, wale) => wale.set(0, 0, 1));

  function addFootPart(foot, material, position, scale, expansion = 1, rotation = [0, 0, 0]) {
    const mesh = new THREE.Mesh(footGeometry, material);
    mesh.position.set(...position);
    mesh.scale.set(scale[0] * expansion, scale[1] * expansion, scale[2] * expansion);
    mesh.rotation.set(...rotation);
    foot.add(mesh);
    return mesh;
  }

  for (const side of [-1, 1]) {
    const stagger = side < 0 ? 0 : 1;
    const knee = new THREE.Vector3(side * 0.54, 1.84 + stagger * 0.12, 0.53 + stagger * 0.06);
    const thighCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(side * 0.35, 3.2, -0.08),
      new THREE.Vector3(side * 0.48, 2.58 + stagger * 0.08, 0.32),
      knee,
    ]);
    const calfCurve = new THREE.CatmullRomCurve3([
      knee,
      new THREE.Vector3(side * 0.59, 1.28 + stagger * 0.06, 0.72),
      new THREE.Vector3(side * 0.54, 0.72 + stagger * 0.12, 0.62),
    ]);

    const stockingMaterial = legs[side < 0 ? 0 : 1].cloth.material;
    for (const [curve, radius] of [
      [thighCurve, 0.205],
      [calfCurve, 0.135],
    ]) {
      const skinGeometry = new THREE.TubeGeometry(curve, 32, radius, 16, false);
      const stockingGeometry = new THREE.TubeGeometry(curve, 32, radius * 1.035, 16, false);
      addKnitAttributes(stockingGeometry, (index, wale) => curve.getTangentAt(Math.floor(index / 17) / 32, wale));
      seatedLegs.add(new THREE.Mesh(skinGeometry, footSkinMaterial));
      const stocking = new THREE.Mesh(stockingGeometry, stockingMaterial);
      stocking.renderOrder = side < 0 ? 3 : 4;
      seatedLegs.add(stocking);
    }

    const kneeSkin = new THREE.Mesh(footGeometry, footSkinMaterial);
    kneeSkin.position.copy(knee);
    kneeSkin.scale.set(0.14, 0.15, 0.14);
    seatedLegs.add(kneeSkin);
    const kneeStocking = new THREE.Mesh(footGeometry, stockingMaterial);
    kneeStocking.position.copy(knee);
    kneeStocking.scale.set(0.145, 0.155, 0.145);
    kneeStocking.renderOrder = side < 0 ? 3 : 4;
    seatedLegs.add(kneeStocking);

    const contactShadow = new THREE.Mesh(
      new THREE.CircleGeometry(1, 32),
      new THREE.MeshBasicMaterial({ color: 0x17191b, transparent: true, opacity: 0.16, depthWrite: false })
    );
    contactShadow.position.set(side * 0.54, 0.012, 0.62);
    contactShadow.rotation.x = -Math.PI / 2;
    contactShadow.scale.set(0.19, 0.38, 1);
    seatedFeet.add(contactShadow);
  }

  const bedSurface = new THREE.Mesh(
    new THREE.PlaneGeometry(4, 5),
    new THREE.MeshStandardMaterial({ color: 0x9da7a5, roughness: 0.98 })
  );
  bedSurface.position.set(0, -0.025, 0.72);
  bedSurface.rotation.x = -Math.PI / 2;
  seatedFeet.add(bedSurface);

  for (const side of [-1, 1]) {
    const foot = new THREE.Group();
    const stagger = side < 0 ? 0 : 1;
    foot.position.set(side * 0.54, 0.85 + stagger * 0.12, 0.72 + stagger * 0.06);
    foot.rotation.set(-1.08, 0, side * 0.12);
    seatedFeet.add(foot);
    feet.push(foot);

    const toes = [
      { x: 0.092, z: 0.385, scale: [0.039, 0.034, 0.074], curl: -0.08 },
      { x: 0.052, z: 0.399, scale: [0.041, 0.035, 0.080], curl: -0.04 },
      { x: 0.008, z: 0.402, scale: [0.043, 0.036, 0.083], curl: 0 },
      { x: -0.038, z: 0.393, scale: [0.038, 0.033, 0.075], curl: 0.045 },
      { x: -0.079, z: 0.378, scale: [0.033, 0.030, 0.066], curl: 0.09 },
    ].map((toe) => ({
      position: [-side * toe.x, 0.047, toe.z],
      scale: toe.scale,
      rotation: [toe.curl, 0, -side * toe.curl * 0.45],
    }));
    const parts = [{ position: [0, 0.055, 0.16], scale: [0.145, 0.085, 0.31] }, ...toes];

    for (const part of parts) {
      addFootPart(foot, footSkinMaterial, part.position, part.scale, 1, part.rotation);
      addFootPart(foot, legs[side < 0 ? 0 : 1].cloth.material, part.position, part.scale, 1.035, part.rotation).renderOrder =
        side < 0 ? 3 : 4;
    }
    addFootPart(foot, footSoleMaterial, [0, -0.024, 0.16], [0.137, 0.018, 0.29]);
  }

  // Weld coincident pelvic vertices across left & right stocking charts
  const riseStitches = (() => {
    const byKey = new Map();
    const list = [];
    for (const leg of legs) {
      const g = leg.cloth.geometry;
      const p = g.attributes.position;
      const faces = g.index.array;
      const lookup = new Int32Array(p.count).fill(-1);
      leg.riseIds = lookup;
      function getStitch(i) {
        if (p.getY(i) < 2.0) return -1;
        if (lookup[i] >= 0) return lookup[i];
        const key = `${Math.round(p.getX(i) * 1e5)},${Math.round(p.getY(i) * 1e5)},${Math.round(p.getZ(i) * 1e5)}`;
        let id = byKey.get(key);
        if (id === undefined) {
          id = list.length;
          byKey.set(key, id);
          list.push({ copies: [], adjacent: new Set() });
        }
        list[id].copies.push({ leg, index: i });
        lookup[i] = id;
        return id;
      }
      for (let f = 0; f < faces.length; f += 3) {
        if (p.getY(faces[f]) < 1.95) continue;
        const a = getStitch(faces[f]);
        const b = getStitch(faces[f + 1]);
        const c = getStitch(faces[f + 2]);
        for (const [i, j] of [[a, b], [b, c], [c, a]]) {
          if (i >= 0 && j >= 0 && i !== j) {
            list[i].adjacent.add(j);
            list[j].adjacent.add(i);
          }
        }
      }
    }
    return list;
  })();

  const joinedStitches = riseStitches.filter((s) => s.copies.length > 1);
  for (const s of joinedStitches) s.faces = [];
  for (const leg of legs) {
    const g = leg.cloth.geometry;
    const idx = g.index.array;
    for (let f = 0; f < idx.length; f += 3) {
      for (let k = 0; k < 3; k++) {
        const st = riseStitches[leg.riseIds[idx[f + k]]];
        if (st?.faces) st.faces.push({ geometry: g, face: f });
      }
    }
  }
  joinKnitNormals(joinedStitches, legs);

  // Align rise weave chart across pelvic bridge
  for (const leg of legs) {
    const { position, normal, restWale } = leg.cloth.geometry.attributes;
    const chart = new Float32Array(position.count * 3);
    const bind = new THREE.Vector3();
    const axis = new THREE.Vector3();
    const n = new THREE.Vector3();
    for (let i = 0; i < position.count; i++) {
      const blend = smooth(2.96, 3.15, position.getY(i));
      if (!blend) continue;
      const x = position.getX(i);
      const y = position.getY(i);
      const z = position.getZ(i);
      chart[3 * i] = 0.5 + 0.43 * x;
      chart[3 * i + 1] = 0.84 + 0.13 * Math.atan2(z + 0.055, 3.65 - y);
      chart[3 * i + 2] = blend * (1 - smooth(0.13, 0.31, Math.abs(x)));
      n.fromBufferAttribute(normal, i);
      bind.fromBufferAttribute(restWale, i);
      axis.set(0, n.z, -n.y);
      if (axis.lengthSq() < 0.05) axis.set(0, 1, 0).addScaledVector(n, -n.y);
      axis.normalize();
      if (axis.dot(bind) < 0) axis.negate();
      bind.lerp(axis, blend).normalize();
      restWale.setXYZ(i, bind.x, bind.y, bind.z);
    }
    leg.cloth.geometry.setAttribute('riseWeave', new THREE.BufferAttribute(chart, 3));
  }

  // Pelvic Yoke & Saddle
  const pelvisMat = new THREE.ShaderMaterial({
    vertexShader: BASE_VERTEX_SHADER,
    fragmentShader: PELVIS_SKIN_FRAGMENT,
    uniforms: makeSkinUniforms(5, 0.51, 0.31),
  });
  const yoke = new THREE.Mesh(
    buildGrid(168, 22, (u, v) => {
      const y = TORSO_HEIGHT + (LOWER_ABDOMEN_Y - TORSO_HEIGHT) * v;
      const a = THREE.MathUtils.lerp((u - 0.5) * TAU, abdomenAzimuth(u), v);
      return pelvicSurface(y, Math.sin(a), Math.cos(a), torsoSection(y));
    }),
    pelvisMat
  );
  for (let j = 0; j <= 22; j++) {
    for (let i = 0; i <= 168; i++) {
      const a = THREE.MathUtils.lerp((i / 168 - 0.5) * TAU, abdomenAzimuth(i / 168), j / 22);
      yoke.geometry.attributes.uv.setX(j * 169 + i, 0.5 + a / TAU);
    }
  }
  body.add(yoke);

  const saddleCols = 16;
  const saddleIntervals = LEG_COLS / 4;
  const saddleSides = SADDLE_END_ROW - SADDLE_START_ROW;
  const saddleRows = saddleIntervals + 2 * saddleSides;
  const pelvicSaddle = (() => {
    const secs = [];
    for (let j = SADDLE_END_ROW; j > SADDLE_START_ROW; j--) {
      secs.push(saddleSection(SADDLE_ANGLE, courseHeight((j * TORSO_HEIGHT) / LEG_ROWS, courseOffset(SADDLE_ANGLE))));
    }
    for (let j = 0; j <= saddleIntervals; j++) {
      const f = j / saddleIntervals;
      secs.push(saddleSection(SADDLE_ANGLE + (TAU - 2 * SADDLE_ANGLE) * f, saddleFloor(f)));
    }
    for (let j = SADDLE_START_ROW + 1; j <= SADDLE_END_ROW; j++) {
      secs.push(saddleSection(-SADDLE_ANGLE, courseHeight((j * TORSO_HEIGHT) / LEG_ROWS, courseOffset(-SADDLE_ANGLE))));
    }
    const g = buildGrid(saddleCols, saddleRows, (u, v) => {
      const s = secs[Math.round(v * (secs.length - 1))];
      const p = s.a.clone().lerp(s.b, u);
      const arch = 4 * u * (1 - u);
      const h = arch * (s.bow - s.relief * arch * gauss((u - 0.5) * s.width, 0, 0.029));
      p.y += s.ny * h;
      p.z += s.nz * h;
      return p;
    });
    const idx = g.index.array;
    for (let k = 0; k < idx.length; k += 3) {
      const tmp = idx[k + 1];
      idx[k + 1] = idx[k + 2];
      idx[k + 2] = tmp;
    }
    g.computeVertexNormals();
    return new THREE.Mesh(g, pelvisMat);
  })();
  body.add(pelvicSaddle);

  // Fitted Modal Briefs
  const modalBriefs = (() => {
    const rows = 56;
    const pos = [];
    const uv = [];
    const idx = [];
    const sides = [];
    const edgeLoops = [[], []];
    const angles = [-SADDLE_ANGLE];
    const stations = LEG_OPENING.filter(([deg]) => Math.abs(deg) <= 135);
    for (let i = 1; i < stations.length; i++) {
      const [from, lo] = stations[i - 1];
      const [to, hi] = stations[i];
      const steps = Math.ceil(Math.max((to - from) / 2.0, Math.abs(hi - lo) / 0.011));
      for (let k = 1; k <= steps; k++) angles.push(THREE.MathUtils.degToRad(THREE.MathUtils.lerp(from, to, k / steps)));
    }
    const cols = angles.length - 1;
    const pushVert = (p, u, v) => {
      const id = pos.length / 3;
      pos.push(p.x, p.y, p.z);
      uv.push(u, v);
      return id;
    };
    const pushQuad = (a, b, c, d, flip) => {
      if (flip) idx.push(a, d, b, a, c, d);
      else idx.push(a, b, d, a, d, c);
    };
    function fittedTri(geom, U, V, u, v, ease, welded = false) {
      const col = Math.min(U - 1, Math.floor(u * U));
      const row = Math.min(V - 1, Math.floor(v * V));
      const du = u * U - col;
      const dv = v * V - row;
      const stride = U + 1;
      const k = row * stride + col;
      const tri = du >= dv ? [k, k + 1, k + stride + 1] : [k, k + stride, k + stride + 1];
      const w = [1 - Math.max(du, dv), Math.abs(du - dv), Math.min(du, dv)];
      const attrs = geom.attributes;
      const p = new THREE.Vector3();
      const n = new THREE.Vector3();
      const q = new THREE.Vector3();
      for (let i = 0; i < 3; i++) {
        p.addScaledVector(q.fromBufferAttribute(attrs.position, tri[i]), w[i]);
        n.addScaledVector(q.fromBufferAttribute(attrs.normal, tri[i]), w[i]);
      }
      if (welded) n.x *= smooth(0.0001, 0.026, Math.abs(p.x));
      return p.addScaledVector(n.normalize(), ease);
    }
    function briefPoint(theta, side, t) {
      const lo = cutHeight(theta);
      const hi = briefWaist(theta);
      const y = lo + (hi - lo) * t;
      const dist = Math.min(t, 1 - t) * (hi - lo);
      const arc = Math.abs(theta) / SADDLE_ANGLE;
      const underBand = hi - y;
      const stress = gauss(arc, 0.73, 0.22) * smooth(0.015, 0.065, dist);
      const course = 0.036 + 0.235 * arc * arc + 0.013 * side;
      const ribs = gauss(underBand, course, 0.029) + 0.4 * gauss(underBand, course + 0.07, 0.031);
      const edgeEase = 0.009 + 0.0012 * gauss(dist, 0, 0.011) - 0.006 * gauss(underBand, 0, 0.011);
      const ease = edgeEase + 0.0024 * (side > 0 ? 1 : 0.75) * stress * ribs;
      if (y <= TORSO_HEIGHT) {
        const u = 0.5 + Math.atan2(side * Math.cos(theta), Math.sin(theta)) / TAU;
        const signed = Math.atan2(Math.sin(theta), Math.cos(theta));
        const leg = legs[side < 0 ? 0 : 1];
        const p = fittedTri(leg.skin.geometry, leg.U, leg.V, u, courseAtHeight(y, courseOffset(signed)), ease, true);
        p.z += 0.1 * inguinalCrease(p.x, p.y) * smooth(0.02, 0.24, p.z) * smooth(0.006, 0.055, dist);
        return p;
      }
      const a = side * (Math.PI / 2 - (theta * 2) / 3);
      const sample = (az, h) => pelvicSurface(h, Math.sin(az), Math.cos(az), torsoSection(h));
      const p = sample(a, y);
      const around = sample(a + 0.001, y).sub(sample(a - 0.001, y));
      const up = sample(a, y + 0.001).sub(sample(a, y - 0.001));
      return p.addScaledVector(around.cross(up).normalize(), ease);
    }

    const readPos = (id) => new THREE.Vector3().fromArray(pos, id * 3);
    for (const side of [-1, 1]) {
      const panel = [];
      sides.push(panel);
      for (let j = 0; j <= rows; j++) {
        const row = [];
        const t = j / rows;
        panel.push(row);
        for (let i = 0; i <= cols; i++) {
          const theta = angles[i];
          const p = briefPoint(theta, side, t);
          const h = briefWaist(theta) - cutHeight(theta);
          row.push(pushVert(p, i / cols, Math.min(t, 1 - t) * h));
          if (j && i) pushQuad(panel[j - 1][i - 1], panel[j - 1][i], row[i - 1], row[i], side > 0);
        }
      }
    }

    const across = saddleCols;
    function saddleRow(l, r, theta, y, binding) {
      const a = readPos(l);
      const b = readPos(r);
      const w = a.distanceTo(b);
      const row = [l];
      let station;
      if (theta > SADDLE_ANGLE) {
        station = saddleSides + (saddleIntervals * (theta - SADDLE_ANGLE)) / (TAU - 2 * SADDLE_ANGLE);
      } else {
        const course = courseAtHeight(y, courseOffset(theta)) * LEG_ROWS;
        station = theta > 0 ? SADDLE_END_ROW - course : saddleSides + saddleIntervals + course - SADDLE_START_ROW;
      }
      const v = clamp(station / saddleRows, 0, 1);
      const active = smooth(0.0003, 0.022, w);
      const sample = (f) => fittedTri(pelvicSaddle.geometry, saddleCols, saddleRows, f, v, 0.01);
      const left = a.clone().sub(sample(0));
      const right = b.clone().sub(sample(1));
      for (let k = 1; k < across; k++) {
        const f = k / across;
        const p = a.clone().lerp(b, f);
        if (active) {
          const skin = sample(f).addScaledVector(left, 1 - smooth(0, 0.32, f)).addScaledVector(right, smooth(0.68, 1, f));
          p.lerp(skin, active);
        }
        row.push(pushVert(p, f, binding + Math.min(f, 1 - f) * w));
      }
      row.push(r);
      return row;
    }
    const sew = (prev, row, flip) => {
      for (let k = 0; k < across; k++) pushQuad(prev[k], prev[k + 1], row[k], row[k + 1], flip);
    };

    const joins = [];
    for (const col of [cols, 0]) {
      const strip = [];
      joins.push(strip);
      for (let j = 0; j <= rows; j++) {
        const l = sides[0][j][col];
        const r = sides[1][j][col];
        const theta = col ? SADDLE_ANGLE : -SADDLE_ANGLE;
        const y = THREE.MathUtils.lerp(cutHeight(theta), briefWaist(theta), j / rows);
        const row = saddleRow(l, r, theta, y, uv[2 * l + 1]);
        strip.push(row);
        if (j) sew(strip[j - 1], row, !col);
      }
    }

    let prev = joins[0][0];
    const underRows = 2 * saddleIntervals;
    for (let j = 1; j <= underRows; j++) {
      const f = j / underRows;
      const theta = SADDLE_ANGLE + (TAU - 2 * SADDLE_ANGLE) * f;
      let row = joins[1][0];
      if (j < underRows) {
        const l = pushVert(briefPoint(theta, -1, 0), 0, 0);
        const r = pushVert(briefPoint(theta, 1, 0), 1, 0);
        row = saddleRow(l, r, theta, saddleFloor(f), 0);
        edgeLoops[0].push([row[0], row[1]]);
        edgeLoops[1].push([row[across], row[across - 1]]);
      }
      sew(prev, row, true);
      prev = row;
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    g.setIndex(idx);
    g.computeVertexNormals();

    return new THREE.Mesh(
      g,
      new THREE.ShaderMaterial({
        vertexShader: BASE_VERTEX_SHADER,
        fragmentShader: BRIEFS_FRAGMENT,
        uniforms: { uEdgeTexture: { value: edgeTexture }, uInspectionLight: shared.inspectionLight },
        side: THREE.DoubleSide,
      })
    );
  })();
  body.add(modalBriefs);

  // Skirt Collision Hull (polar grid enclosing thighs + pelvis + briefs + dynamic stocking lift)
  const dressHull = (() => {
    const Y = 128;
    const A = 112;
    const minY = 2.39;
    const maxY = 4.39;
    const centerZ = DRESS_CENTER_Z;
    const radii = new Float32Array((Y + 1) * (A + 1));
    const contact = new Float32Array(radii.length);
    const sine = Array.from({ length: A }, (_, a) => Math.sin((a / A) * TAU));
    const cosine = Array.from({ length: A }, (_, a) => Math.cos((a / A) * TAU));

    const liners = new Float32Array(radii.length);
    for (const mesh of [modalBriefs, ...legs.map((l) => l.cloth)]) {
      const g = mesh.geometry;
      const p = g.attributes.position;
      const ix = g.index.array;
      for (let k = 0; k < ix.length; k += 3) {
        const ids = [ix[k], ix[k + 1], ix[k + 2]];
        const heights = ids.map((i) => p.getY(i));
        const lo = Math.max(3.45, Math.min(...heights));
        const hi = Math.max(...heights);
        for (let j = Math.ceil(((lo - minY) * Y) / (maxY - minY)); j <= Math.min(Y, ((hi - minY) * Y) / (maxY - minY)); j++) {
          const y = minY + ((maxY - minY) * j) / Y;
          const sec = [];
          for (let e = 0; e < 3; e++) {
            const f = (e + 1) % 3;
            if ((heights[e] > y) === (heights[f] > y)) continue;
            const t = (y - heights[e]) / (heights[f] - heights[e]);
            const a = ids[e];
            const b = ids[f];
            sec.push([THREE.MathUtils.lerp(p.getX(a), p.getX(b), t), THREE.MathUtils.lerp(p.getZ(a), p.getZ(b), t) - centerZ]);
          }
          if (sec.length !== 2) continue;
          const [[x, z], [qx, qz]] = sec;
          const dx = qx - x;
          const dz = qz - z;
          const cross = x * dz - z * dx;
          const angle = (Math.atan2(x, z) * A) / TAU;
          const end = angle + (Math.atan2(-cross, x * qx + z * qz) * A) / TAU;
          for (let c = Math.ceil(Math.min(angle, end)); c <= Math.floor(Math.max(angle, end)); c++) {
            const a = (c + A) % A;
            const det = sine[a] * dz - cosine[a] * dx;
            if (Math.abs(det) < 1e-9) continue;
            const id = j * (A + 1) + a;
            liners[id] = Math.max(liners[id], cross / det);
          }
        }
      }
    }

    for (let j = 0; j <= Y; j++) {
      const y = minY + ((maxY - minY) * j) / Y;
      const rings =
        y <= TORSO_HEIGHT
          ? [-1, 1].map((side) =>
              sine.map((_, i) => {
                const p = legSlicePoint(i / A, y, side, 0.006);
                return [p.x, p.z - centerZ];
              })
            )
          : [
              sine.map((sn, i) => {
                const p = pelvicSurface(y, sn, cosine[i], torsoSection(y));
                return [p.x, p.z - centerZ];
              }),
            ];
      const pts = rings.flat();
      const support = sine.map((nx, k) => pts.reduce((m, p) => Math.max(m, nx * p[0] + cosine[k] * p[1]), 0));
      for (let a = 0; a < A; a++) {
        const sx = sine[a];
        const sz = cosine[a];
        let hull = Infinity;
        let surf = 0;
        for (let k = 0; k < A; k++) {
          const dot = sx * sine[k] + sz * cosine[k];
          if (dot > 0.05) hull = Math.min(hull, support[k] / dot);
        }
        for (const ring of rings) {
          for (let k = 0; k < ring.length; k++) {
            const p = ring[k];
            const q = ring[(k + 1) % ring.length];
            const dx = q[0] - p[0];
            const dz = q[1] - p[1];
            const det = sx * dz - sz * dx;
            if (Math.abs(det) < 1e-8) continue;
            const t = (p[0] * sz - p[1] * sx) / det;
            if (t >= 0 && t <= 1) surf = Math.max(surf, (p[0] * dz - p[1] * dx) / det);
          }
        }
        const bridge = 0.046 * Math.max(-sz, 0) * smooth(3.01, 3.31, y) * (1 - smooth(3.77, 4.18, y));
        const pad = 0.012 - 0.011 * waistFit(y);
        radii[j * (A + 1) + a] = Math.max(surf, hull - bridge, liners[j * (A + 1) + a]) + pad;
      }
      radii[j * (A + 1) + A] = radii[j * (A + 1)];
    }

    const hanging = radii.slice();
    const dy = (maxY - minY) / Y;
    for (let j = Y - 1; j >= 0; j--) {
      for (let a = 0; a <= A; a++) {
        const k = j * (A + 1) + a;
        const slope = 0.052 + 0.036 * Math.abs(sine[a % A]);
        hanging[k] = Math.max(radii[k], hanging[k + A + 1] + slope * dy);
      }
    }

    function sample(x, y, z, pattern = false) {
      const fy = clamp(((y - minY) / (maxY - minY)) * Y, 0, Y - 1e-5);
      const az = Math.atan2(x, z - centerZ) / TAU;
      const fa = (az - Math.floor(az)) * A;
      const j = Math.floor(fy);
      const i = Math.floor(fa);
      const o = j * (A + 1) + i;
      const k = o + A + 1;
      const u = fa - i;
      const v = fy - j;
      if (pattern) {
        const lo = hanging[o] * (1 - u) + hanging[o + 1] * u;
        const hi = hanging[k] * (1 - u) + hanging[k + 1] * u;
        return lo + (hi - lo) * v;
      }
      const r00 = Math.max(radii[o], contact[o]);
      const r10 = Math.max(radii[o + 1], contact[o + 1]);
      const r01 = Math.max(radii[k], contact[k]);
      const r11 = Math.max(radii[k + 1], contact[k + 1]);
      return (r00 + (r10 - r00) * u) * (1 - v) + (r01 + (r11 - r01) * u) * v;
    }

    function deposit(x, y, z) {
      if (y < minY || y > maxY) return;
      const r = Math.hypot(x, z - centerZ);
      const az = Math.atan2(x, z - centerZ) / TAU;
      const ix = Math.round((az - Math.floor(az)) * A);
      const jy = Math.round(((y - minY) / (maxY - minY)) * Y);
      if (r < radii[jy * (A + 1) + (ix % A)] - 0.015) return;
      for (let j = Math.max(0, jy - 2); j <= Math.min(Y, jy + 2); j++) {
        for (let i = -2; i <= 2; i++) {
          const a = (ix + i + A) % A;
          const k = j * (A + 1) + a;
          const rad = r + 0.013 - 0.01 * Math.max(0, Math.abs(i) - 1) - 0.012 * Math.max(0, Math.abs(j - jy) - 1);
          contact[k] = Math.max(contact[k], rad);
          if (a === 0) contact[k + A] = contact[k];
        }
      }
    }

    return { centerZ, sample, deposit, clear: () => contact.fill(0) };
  })();

  function waistSupport(y, nx, nz) {
    const skin = waistRadius(y, nx, nz);
    const layers = dressHull.sample(nx, y, DRESS_CENTER_Z + nz);
    return skin + Math.max(0, layers - skin) * (1 - smooth(TIGHTS_TOP + 0.006, TIGHTS_TOP + 0.065, y));
  }

  function fittedWaistRadius(y, nx, nz) {
    const r = waistSupport(y, nx, nz);
    const span = 0.021;
    const chord = 0.5 * (waistSupport(y - span, nx, nz) + waistSupport(y + span, nx, nz));
    return r + clamp((chord - r) * 0.82, -0.001, 0.0028);
  }

  function fittedPleat(u, v) {
    const sector = Math.min(17, Math.floor(u * 18));
    const f = u * 18 - sector;
    const amount = pleatAmount(v);
    const phase = f + amount * (evalSpline(PLEAT_FOLDS, FOLD_SLOPES, f, 1) - f);
    const base = ((sector + phase) / 18) * TAU;
    const drop = 1 - v;
    const layer = foldDepth(f);
    const a = base + 0.13 + 0.05 * v + 0.03 * drop * Math.sin(3 * base + 0.62) + 0.017 * drop * Math.cos(5 * base + v);
    const sx = Math.sin(a);
    const cz = Math.cos(a);
    const arc = 0.047 * Math.sin(3 * a + 0.45) + 0.024 * Math.sin(5 * a - 1.1) + 0.013 * Math.cos(8 * a);
    const sag = -0.032 * Math.pow(Math.sin(Math.PI * clamp((f - 0.29) / 0.71, 0, 1)), 2);

    const hipCurve = Math.sin(Math.PI * v);
    const width = 1.123 - 0.353 * v - 0.077 * v * v + 0.032 * hipCurve;
    const depth = 0.7 - 0.272 * v - 0.071 * v * v + 0.053 * hipCurve;
    const radius = Math.hypot(width * sx, depth * cz);
    const nx = (width * sx) / radius;
    const nz = (depth * cz) / radius;
    const seamY = waistSeamHeight(nx, nz);
    const hemBalance = -0.054 + 0.015 * (1 - cz) + 0.008 * sx * sx;
    const y = 2.978 + (seamY - 2.978) * v + Math.pow(drop, 1.35) * (0.56 * arc + 0.68 * sag + 0.012 * (1 - layer) + hemBalance);

    const support = dressHull.sample(nx, y, DRESS_CENTER_Z + nz, true) + 0.023;
    const lip = 0.128 * amount * (0.94 + 0.06 * Math.sin(base * 3 + 0.4));
    const gutter = radius - 0.099 * amount;
    const valley = 0.5 * (gutter + support + Math.hypot(gutter - support, 0.035));
    const sep = clamp(radius + 0.023 * amount - valley, 0.034 * amount, lip);
    let r = valley + sep * layer;
    const fitted = waistFit(y);
    if (fitted > 0) r += (fittedWaistRadius(y, nx, nz) + SEAM_THICKNESS - r) * fitted;
    return new THREE.Vector3(nx * r, y, DRESS_CENTER_Z + nz * r);
  }

  const skirtUniforms = {
    uInspectionLight: shared.inspectionLight,
    uEdgeTexture: { value: edgeTexture },
    uSkirtStyle: shared.skirtStyle,
    uTartanTile: shared.tartanTile,
    uWoolTile: { value: wardrobe.brushedWool },
    uSkirtCustomMap: shared.skirtCustomMap,
    uUseSkirtCustomMap: shared.useSkirtCustomMap,
    uSkirtCustomRepeat: shared.skirtCustomRepeat,
    uSkirtTint: shared.skirtTint,
    uSkirtTintMix: shared.skirtTintMix,
  };

  const skirt = new THREE.Mesh(
    buildGrid(SKIRT_COLS, SKIRT_ROWS, fittedPleat),
    new THREE.ShaderMaterial({
      vertexShader: BASE_VERTEX_SHADER,
      fragmentShader: SKIRT_FRAGMENT,
      uniforms: skirtUniforms,
      side: THREE.FrontSide,
    })
  );
  body.add(skirt);

  const skirtPile = new THREE.Mesh(
    skirt.geometry,
    new THREE.ShaderMaterial({
      vertexShader: PILE_VERTEX_SHADER,
      fragmentShader: PILE_FRAGMENT,
      uniforms: skirtUniforms,
      transparent: true,
      depthWrite: false,
    })
  );
  skirt.add(skirtPile);

  // Turned Hem & Reverse Lining
  const hemTurn = [
    [0, 0, 0],
    [0, 0.003, 0.0055],
    [0, 0.009, 0.0095],
    [0, 0.016, 0.0105],
    [0, 0.023, 0.0078],
    [0, 0.026, 0.002],
    [0.009, 0.025, 0],
    [0.034, 0.023, 0],
    [0.057, 0.021, 0],
    [0.069, 0.012, 0],
  ];
  for (let row = Math.ceil(0.07 * SKIRT_ROWS); row <= SKIRT_ROWS; row++) {
    const v = row / SKIRT_ROWS;
    hemTurn.push([v, 0.009 - 0.0065 * smooth(0.68, 1, v), 0]);
  }
  hemTurn.push([1, 0, 0]);

  const hemGeom = buildGrid(SKIRT_COLS, hemTurn.length - 1, (u, v) => new THREE.Vector3(u, v, 0));
  const hemPos = hemGeom.attributes.position;
  const hemUvs = hemGeom.attributes.uv;
  const hemRows = hemTurn.length;
  for (let j = 0; j < hemRows; j++) {
    for (let i = 0; i <= SKIRT_COLS; i++) {
      hemUvs.setXY(j * (SKIRT_COLS + 1) + i, i / SKIRT_COLS, hemTurn[j][0]);
    }
  }
  const hemIdx = hemGeom.index.array;
  for (let i = 0; i < hemIdx.length; i += 3) {
    const tmp = hemIdx[i + 1];
    hemIdx[i + 1] = hemIdx[i + 2];
    hemIdx[i + 2] = tmp;
  }
  hemPos.setUsage(THREE.DynamicDrawUsage);

  const hemFacing = new THREE.Mesh(
    hemGeom,
    new THREE.ShaderMaterial({
      vertexShader: BASE_VERTEX_SHADER,
      fragmentShader: HEM_LINING_FRAGMENT,
      uniforms: skirtUniforms,
      side: THREE.FrontSide,
    })
  );
  body.add(hemFacing);

  function updateHemFacing(shell) {
    const stride = SKIRT_COLS + 1;
    const normal = skirt.geometry.attributes.normal;
    for (let j = 0; j < hemRows; j++) {
      const [v, inset, drop] = hemTurn[j];
      const row = v * SKIRT_ROWS;
      const lo = Math.min(SKIRT_ROWS - 1, Math.floor(row));
      const f = row - lo;
      for (let i = 0; i < stride; i++) {
        const a = lo * stride + i;
        const b = a + stride;
        const dx = shell.getX(b) - shell.getX(a);
        const dy = shell.getY(b) - shell.getY(a);
        const dz = shell.getZ(b) - shell.getZ(a);
        const x = shell.getX(a) + f * dx;
        const y = shell.getY(a) + f * dy;
        const z = shell.getZ(a) + f * dz;
        let nx = THREE.MathUtils.lerp(normal.getX(a), normal.getX(b), f);
        let ny = THREE.MathUtils.lerp(normal.getY(a), normal.getY(b), f);
        let nz = THREE.MathUtils.lerp(normal.getZ(a), normal.getZ(b), f);
        const rz = z - DRESS_CENTER_Z;
        const r = Math.hypot(x, rz) || 1;
        const rx = x / r;
        const radialZ = rz / r;
        const turn = 0.72 * (1 - smooth(0.08, 0.68, nx * rx + nz * radialZ));
        nx += (rx - nx) * turn;
        ny *= 1 - turn;
        nz += (radialZ - nz) * turn;
        const depth = inset / (Math.hypot(nx, ny, nz) || 1);
        const down = drop / (Math.hypot(dx, dy, dz) || 1);
        hemPos.setXYZ(j * stride + i, x - depth * nx - down * dx, y - depth * ny - down * dy, z - depth * nz - down * dz);
      }
    }
    hemPos.needsUpdate = true;
    hemGeom.computeVertexNormals();
    closeNormalSeam(hemGeom, SKIRT_COLS, hemRows - 1);
    hemGeom.computeBoundingSphere();
  }

  function hemAttachment(hit) {
    const u = clamp(hit.uv.x, 0, 1) * SKIRT_COLS;
    const v = clamp(hit.uv.y, 0, 1) * SKIRT_ROWS;
    const col = Math.min(SKIRT_COLS - 1, Math.floor(u));
    const row = Math.min(SKIRT_ROWS - 1, Math.floor(v));
    const fx = u - col;
    const fy = v - row;
    const stride = SKIRT_COLS + 1;
    const a = row * stride + col;
    const b = a + stride;
    const ids = fx >= fy ? [a, a + 1, b + 1] : [a, b + 1, b];
    const w = fx >= fy ? [1 - fx, fx - fy, fy] : [1 - fy, fx, fy - fx];
    const pt = new THREE.Vector3();
    const tmp = new THREE.Vector3();
    const pAttr = skirt.geometry.attributes.position;
    for (let k = 0; k < 3; k++) pt.addScaledVector(tmp.fromBufferAttribute(pAttr, ids[k]), w[k]);
    return { ...hit, object: skirt, point: skirt.localToWorld(pt), face: { a: ids[0], b: ids[1], c: ids[2] } };
  }

  // Waistband
  const waistband = new THREE.Mesh(
    buildGrid(SKIRT_COLS, 16, (u, row) => {
      const panel = skirt.geometry.attributes.position;
      const idx = panel.count - 1 - SKIRT_COLS + Math.round(u * SKIRT_COLS);
      const p = new THREE.Vector3().fromBufferAttribute(panel, idx);
      if (row === 0) return p;
      const t = row * 16;
      const v = Math.min(1, t / 13);
      const turn = Math.min(1, Math.max(0, t - 13));
      const inside = Math.max(0, (t - 14) / 2);
      const z = p.z - DRESS_CENTER_Z;
      const r = Math.hypot(p.x, z);
      const nx = p.x / r;
      const nz = z / r;
      const y = THREE.MathUtils.lerp(p.y, waistbandTop(nx, nz), v) + 0.0025 * turn;
      const cut = r - SEAM_THICKNESS;
      const below = fittedWaistRadius(p.y - 0.026, nx, nz);
      const cont = cut + ((cut - below) * (y - p.y)) / 0.026;
      const sup = fittedWaistRadius(y, nx, nz);
      const along = THREE.MathUtils.lerp(Math.max(waistSupport(y, nx, nz) - 0.003, cont), sup, smooth(0.01, 0.051, y - p.y));
      const ease = waistbandEase(nx, nz) * smooth(0, 1, v);
      const thick = SEAM_THICKNESS + 0.005 * Math.sin(Math.PI * v) ** 2;
      const outer = along + ease + thick - 0.006 * turn;
      return new THREE.Vector3(nx * outer, y - 0.032 * inside, DRESS_CENTER_Z + nz * outer);
    }),
    new THREE.ShaderMaterial({
      vertexShader: BASE_VERTEX_SHADER,
      fragmentShader: WAISTBAND_FRAGMENT,
      uniforms: skirtUniforms,
      side: THREE.DoubleSide,
    })
  );
  body.add(waistband);

  // Upper Abdomen & Navel
  function abdomenChart(u, v) {
    const az = abdomenAzimuth(u);
    const below = NAVEL_HEIGHT - 0.095;
    const above = NAVEL_HEIGHT + 0.115;
    let y;
    if (v < 0.23) y = THREE.MathUtils.lerp(LOWER_ABDOMEN_Y, below, v / 0.23);
    else if (v < 0.64) y = THREE.MathUtils.lerp(below, above, (v - 0.23) / 0.41);
    else y = THREE.MathUtils.lerp(above, TORSO_MESH_TOP, (v - 0.64) / 0.36);
    return [az, y];
  }
  const abCols = 144;
  const abRows = 88;
  const abGeom = buildGrid(abCols, abRows, (u, v) => {
    const [a, y] = abdomenChart(u, v);
    const sn = Math.sin(a);
    const cs = Math.cos(a);
    const { width, front: ant, back } = torsoSection(y);
    const x = width * sn;
    const pz = 0.5 * (ant + back + (ant - back) * cs);
    const dy = y - NAVEL_HEIGHT;
    const dx = x - 0.085 * dy;
    const front = smooth(0.06, 0.89, cs);
    const relief = smooth(LOWER_ABDOMEN_Y, NAVEL_HEIGHT + 0.06, y);
    const ax = Math.abs(x);
    const rise = smooth(-0.115, 0.755, dy);
    const belly = gauss(dy, 0.315, 0.48);
    const rectus = 0.025 * gauss(ax, 0.12 + 0.052 * rise, 0.125 + 0.03 * rise) * belly;
    const midline = 0.0065 * gauss(x, 0.004 * Math.sin(5 * y), 0.043) * gauss(dy, 0.365, 0.37);
    const oblique = 0.021 * gauss(ax, 0.34 + 0.12 * rise, 0.128) * gauss(dy, 0.275, 0.39);
    const furrow = 0.009 * gauss(ax, 0.265 + 0.074 * rise, 0.06) * gauss(dy, 0.325, 0.35);
    const plane = 0.016 * gauss(dy, 0.025, 0.29) * gauss(x, 0, 0.28) + rectus - midline + oblique - furrow;
    const pocketW = 0.015 + 0.008 * smooth(-0.026, 0.021, dy);
    const hollow = 0.026 * gauss(dx, 0, 0.032) * gauss(dy, 0, 0.049) + 0.023 * gauss(dx, 0, pocketW) * Math.exp(-Math.pow((dy - 0.005) / 0.029, 4));
    const lidY = 0.026 - 0.009 * (dx / 0.03) ** 2 + 0.07 * dx;
    const hood = 0.01 * gauss(dx, 0.001, 0.031) * gauss(dy, lidY, 0.0085);
    const lowerFold = 0.01 * gauss(dx, -0.002, 0.012) * gauss(dy, -0.014, 0.014);
    return new THREE.Vector3(x, y, pz + front * (relief * plane - hollow + hood + lowerFold));
  });

  const abUv = abGeom.attributes.uv;
  const abPos = abGeom.attributes.position;
  const contactDist = new Float32Array(abUv.count);
  for (let j = 0; j <= abRows; j++) {
    for (let i = 0; i <= abCols; i++) {
      const [az, y] = abdomenChart(i / abCols, j / abRows);
      const id = j * (abCols + 1) + i;
      const x = abPos.getX(id);
      const z = abPos.getZ(id) - DRESS_CENTER_Z;
      const r = Math.hypot(x, z);
      contactDist[id] = abPos.getY(id) - waistbandTop(x / r, z / r);
      abUv.setXY(id, 0.5 + az / TAU, (y - LOWER_ABDOMEN_Y) / 1.72);
    }
  }
  abGeom.setAttribute('heightAboveBand', new THREE.BufferAttribute(contactDist, 1));
  const upperBody = new THREE.Mesh(
    abGeom,
    new THREE.ShaderMaterial({
      vertexShader: ABDOMEN_VERTEX_SHADER,
      fragmentShader: ABDOMEN_SKIN_FRAGMENT,
      uniforms: { ...makeSkinUniforms(5, 0.51, 0.31), uNavelY: { value: NAVEL_HEIGHT } },
    })
  );
  body.add(upperBody);

  // Polar leg collision lookup slices (200 height slices x 96 angles)
  for (const leg of legs) {
    leg.colliders = Array.from({ length: 201 }, (_, i) => {
      const v = i / 200;
      const c = legCenter(v * TORSO_HEIGHT, leg.side);
      const skinY = v * TORSO_HEIGHT + stanceOffset(v * TORSO_HEIGHT, leg.side);
      const angles = [];
      const radius = [];
      for (let k = 0; k <= 96; k++) {
        const p = legSlicePoint(k / 96, skinY, leg.side);
        const dx = p.x - c.x;
        const dz = p.z - c.z;
        let ang = Math.atan2(dx, dz) / TAU + 0.5;
        if (k) while (ang < angles[k - 1] - 1e-7) ang += 1;
        angles.push(ang);
        radius.push(Math.hypot(dx, dz));
      }
      const radial = new Float32Array(97);
      const uMap = new Float32Array(97);
      for (let j = 0; j <= 96; j++) {
        let target = j / 96;
        target += Math.ceil(angles[0] - target - 1e-8);
        let k = 0;
        while (k < 95 && angles[k + 1] < target) k++;
        const t = clamp((target - angles[k]) / Math.max(1e-7, angles[k + 1] - angles[k]), 0, 1);
        radial[j] = radius[k] + (radius[k + 1] - radius[k]) * t;
        uMap[j] = (k + t) / 96;
      }
      return { cx: c.x, cz: c.z, radial, u: uMap, bound: Math.max(...radial) + 0.032, base: radial.slice() };
    });

    function poseTravel(y) {
      const w = Math.pow(smooth(0.38, 1.61, y), 1.18) * (1 - smooth(1.66, 3.0, y));
      const avail = Math.max(0, Math.abs(legCenter(y, leg.side).x) - sampleLegProfile(y, 1) - 0.023);
      return [Math.min(w * 0.162, avail) * -leg.side, w * 0.055];
    }
    leg.calmRest = leg.rest.slice();
    leg.calmSkin = leg.baseSkin.slice();
    leg.poseRows = Array.from({ length: leg.V + 1 }, (_, j) => poseTravel((j * TORSO_HEIGHT) / leg.V));
    leg.poseAmount = 0;
    for (let j = 0; j < leg.colliders.length; j++) {
      const row = leg.colliders[j];
      row.bindX = row.cx;
      row.bindZ = row.cz;
      [row.travelX, row.travelZ] = poseTravel((j * TORSO_HEIGHT) / (leg.colliders.length - 1));
    }
  }

  // Lighting for 3D knit glove
  scene.add(new THREE.HemisphereLight(0xfff5e6, 0x617075, 1.3));
  const keyLight = new THREE.DirectionalLight(0xfff4e6, 1.9);
  keyLight.position.set(-3, 4, 4);
  scene.add(keyLight);

  const glove = buildPinchGlove(scene, wardrobe.knitBump);

  return {
    body,
    legs,
    feet,
    seatedPose,
    seatedLegs,
    seatedFeet,
    yoke,
    pelvicSaddle,
    modalBriefs,
    upperBody,
    skirt,
    skirtPile,
    hemFacing,
    waistband,
    edgeShadow: { texture: edgeTexture, update: updateEdgeShadow },
    riseStitches,
    joinedStitches,
    dressHull,
    fittedPleat,
    updateHemFacing,
    hemAttachment,
    glove,
  };
}
