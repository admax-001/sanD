import * as THREE from 'three';
import {
  TAU,
  TORSO_HEIGHT,
  TIGHTS_TOP,
  SADDLE_START_ROW,
  SADDLE_ANGLE,
  PLEAT_FOLDS,
  SKIRT_COLS,
  SKIRT_ROWS,
  SEAM_THICKNESS,
  smooth,
  sampleLegProfile,
  stanceOffset,
  legAzimuth,
  courseOffset,
  courseHeight,
  legSurfacePoint,
  foldDepth,
  pleatAmount,
  waistFit,
  closeNormalSeam,
  joinKnitNormals,
} from './anatomy.js';
import { SHADOW_CASTER_VERTEX, SHADOW_CASTER_FRAGMENT } from './shaders.js';

const clamp = THREE.MathUtils.clamp;

/**
 * Position-Based Dynamics pleated skirt with periodic traveling gusts,
 * pinch interaction, stocking-lift coupling, and panel anti-inversion.
 */
export function createSkirtDrape(figure) {
  const { body, skirt, dressHull, fittedPleat, updateHemFacing, edgeShadow } = figure;
  const phases = PLEAT_FOLDS.slice(0, -1).map((r) => r[0]);
  const N = phases.length * 18;
  const M = 18;
  const count = N * (M + 1);

  const rest = new Float32Array(count * 3);
  const pos = new Float32Array(rest.length);
  const prev = new Float32Array(rest.length);
  const mobility = new Float32Array(count);
  const hemWeight = new Float32Array(count);
  const clearance = new Float32Array(count);
  const airSpeed = new Float32Array(N);
  const flowDelay = new Float32Array(N);
  const exposure = new Float32Array(N);

  const leftNode = new Uint16Array(count);
  const rightNode = new Uint16Array(count);
  const upNode = new Uint16Array(count);
  const downNode = new Uint16Array(count);
  const nodeId = (i, j) => j * N + ((i + N) % N);

  for (let j = 0; j <= M; j++) {
    for (let i = 0; i < N; i++) {
      const id = nodeId(i, j);
      const u = (Math.floor(i / phases.length) + phases[i % phases.length]) / 18;
      const v = j / M;
      fittedPleat(u, v).toArray(rest, 3 * id);
      mobility[id] = clamp((0.97 - v) * 7, 0, 1);
      hemWeight[id] = Math.pow(1 - v, 1.27);
      clearance[id] = 0.016 * foldDepth(phases[i % phases.length]) * pleatAmount(v);
      leftNode[id] = 3 * nodeId(i - 1, j);
      rightNode[id] = 3 * nodeId(i + 1, j);
      upNode[id] = 3 * nodeId(i, Math.min(M, j + 1));
      downNode[id] = 3 * nodeId(i, Math.max(0, j - 1));
    }
  }

  const area = new Float32Array(count);
  const airResp = new Float32Array(count);
  let totalArea = 0;
  for (let a = 0; a < count; a++) {
    const l = leftNode[a];
    const r = rightNode[a];
    const u = upNode[a];
    const d = downNode[a];
    const tx = rest[r] - rest[l];
    const ty = rest[r + 1] - rest[l + 1];
    const tz = rest[r + 2] - rest[l + 2];
    const sx = rest[u] - rest[d];
    const sy = rest[u + 1] - rest[d + 1];
    const sz = rest[u + 2] - rest[d + 2];
    area[a] = 0.25 * Math.hypot(ty * sz - tz * sy, tz * sx - tx * sz, tx * sy - ty * sx);
    totalArea += area[a];
  }
  const meanArea = totalArea / count;
  for (let a = 0; a < count; a++) {
    const row = Math.floor(a / N);
    airResp[a] = 1 / (1.22 + 0.93 * Math.exp(-row / 1.35));
    mobility[a] *= clamp(meanArea / Math.max(1e-5, area[a]), 0.55, 1.32) * airResp[a];
  }
  pos.set(rest);
  prev.set(rest);

  const pairs = [];
  const lengths = [];
  const stiffs = [];
  function addEdge(a, b, s) {
    pairs.push(a, b);
    stiffs.push(s);
    const i = 3 * a;
    const j = 3 * b;
    lengths.push(Math.hypot(rest[i] - rest[j], rest[i + 1] - rest[j + 1], rest[i + 2] - rest[j + 2]));
  }
  for (let j = 0; j <= M; j++) {
    for (let i = 0; i < N; i++) {
      const a = nodeId(i, j);
      addEdge(a, nodeId(i + 1, j), 0.86);
      addEdge(a, nodeId(i + 2, j), 0.21);
      addEdge(a, nodeId(i + phases.length, j), 0.042);
      if (j < M) {
        addEdge(a, nodeId(i, j + 1), 0.95);
        addEdge(a, nodeId(i + 1, j + 1), 0.38);
        addEdge(a, nodeId(i - 1, j + 1), 0.38);
      }
      if (j < M - 1) addEdge(a, nodeId(i, j + 2), 0.35);
    }
  }
  const edges = new Uint16Array(pairs);
  const restLen = new Float32Array(lengths);
  const stiffness = new Float32Array(stiffs);

  const geom = skirt.geometry;
  const attr = geom.attributes.position;
  const renderRest = attr.array.slice();
  const uv = geom.attributes.uv;
  const bindIds = new Uint16Array(attr.count * 4);
  const bindW = new Float32Array(bindIds.length);
  const renderClear = new Float32Array(attr.count);

  for (let id = 0; id < attr.count; id++) {
    const across = uv.getX(id) * 18;
    const sec = Math.min(17, Math.floor(across));
    const phase = across - sec;
    renderClear[id] = 0.016 * foldDepth(phase) * pleatAmount(uv.getY(id));
    let k = 0;
    while (k + 1 < phases.length && phases[k + 1] < phase) k++;
    const fx = (phase - phases[k]) / ((phases[k + 1] ?? 1) - phases[k]);
    const fy = uv.getY(id) * M;
    const j = Math.min(M - 1, Math.floor(fy));
    const t = fy - j;
    const col = sec * phases.length + k;
    bindIds.set([nodeId(col, j), nodeId(col + 1, j), nodeId(col, j + 1), nodeId(col + 1, j + 1)], id * 4);
    bindW.set([(1 - fx) * (1 - t), fx * (1 - t), (1 - fx) * t, fx * t], id * 4);
  }
  attr.setUsage(THREE.DynamicDrawUsage);

  let pinch = null;
  let awake = 3.1;
  let dirty = true;
  let calmPose = null;
  const gustPeriod = 2.0;
  let windX = 0.91;
  let windZ = 0.414;
  let lastGust = -1;

  function updateWind(time, strength) {
    const phase = time % gustPeriod;
    if (!strength || phase > 1.24) return false;
    const cycle = Math.floor(time / gustPeriod);
    if (cycle !== lastGust) {
      lastGust = cycle;
      const heading = 0.43 + 0.49 * Math.sin(cycle * 2.39) + 0.14 * Math.sin(cycle * 0.81);
      windX = Math.cos(heading);
      windZ = Math.sin(heading);
      for (let i = 0; i < N; i++) {
        const x = rest[i * 3];
        const z = rest[i * 3 + 2] - dressHull.centerZ;
        const along = windX * x + windZ * z;
        flowDelay[i] = 0.09 * (along + 1.25);
        exposure[i] = 0.81 - (0.19 * along) / Math.hypot(x, z);
      }
    }
    let peak = 0;
    for (let i = 0; i < N; i++) {
      const t = phase - flowDelay[i];
      const env = smooth(0, 0.2, t) * (1 - smooth(0.51, 0.94, t));
      const varMod = 1 + 0.115 * Math.sin(4.9 * t + 0.65 * Math.cos((i / N) * TAU)) + 0.055 * Math.sin(8.3 * t + (i / N) * TAU * 2);
      airSpeed[i] = (4.55 + 0.12 * Math.sin(cycle * 1.37)) * strength * env * varMod * exposure[i];
      peak = Math.max(peak, airSpeed[i]);
    }
    return peak > 1e-5;
  }

  function collide(buf, i, pad) {
    const x = buf[i];
    const z = buf[i + 2] - dressHull.centerZ;
    const r = Math.sqrt(x * x + z * z);
    const y = buf[i + 1];
    const p = pad + (SEAM_THICKNESS - pad) * waistFit(y);
    const radius = dressHull.sample(x, y, buf[i + 2]) + p;
    if (r < radius && r > 1e-6) {
      const s = radius / r;
      buf[i] = x * s;
      buf[i + 2] = dressHull.centerZ + z * s;
    }
  }

  function begin(hit) {
    const pt = body.worldToLocal(hit.point.clone());
    const tri = [hit.face.a, hit.face.b, hit.face.c];
    const corners = tri.map((id) => new THREE.Vector3().fromBufferAttribute(attr, id));
    const bary = new THREE.Vector3();
    THREE.Triangle.getBarycoord(pt, corners[0], corners[1], corners[2], bary);

    const attach = new Map();
    tri.forEach((id, k) => {
      for (let q = 0; q < 4; q++) {
        const n = bindIds[4 * id + q];
        const w = bary.getComponent(k) * bindW[4 * id + q];
        attach.set(n, (attach.get(n) || 0) + w);
      }
    });
    const anchor = new THREE.Vector3();
    for (const [a, w] of attach) anchor.addScaledVector(new THREE.Vector3().fromArray(pos, 3 * a), w);

    const pins = [];
    let nearest = 0;
    let best = Infinity;
    for (let a = 0; a < count; a++) {
      const k = a * 3;
      const dx = pos[k] - anchor.x;
      const dy = pos[k + 1] - anchor.y;
      const dz = pos[k + 2] - anchor.z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best) {
        best = d2;
        nearest = a;
      }
      if (d2 < 0.11 * 0.11 && mobility[a] > 0) {
        pins.push({ a, x: pos[k], y: pos[k + 1], z: pos[k + 2], w: 0.62 * Math.exp(-d2 / 0.0048) });
      }
    }
    if (!pins.length) {
      const k = nearest * 3;
      pins.push({ a: nearest, x: pos[k], y: pos[k + 1], z: pos[k + 2], w: 0.7 });
    }
    pinch = { tri, bary, point: pt, pins, delta: new THREE.Vector3(), world: hit.point.clone() };
    awake = 2.5;
    return pinch;
  }

  function pinPosition(out) {
    out.set(0, 0, 0);
    for (let k = 0; k < 3; k++) {
      const i = pinch.tri[k];
      const w = pinch.bary.getComponent(k);
      out.x += attr.getX(i) * w;
      out.y += attr.getY(i) * w;
      out.z += attr.getZ(i) * w;
    }
    return body.localToWorld(out);
  }

  function step(dt, stockingGrab, windTime, windStrength) {
    const windy = updateWind(windTime, windStrength);
    const forced = windy || pinch || stockingGrab;
    if (pinch || stockingGrab) awake = 3.1;
    else if (windy) awake = Math.max(awake, 0.8);
    if (awake <= 0) return;
    awake -= dt;
    dirty = true;

    const damp = Math.exp(-dt * (pinch ? 4.3 : 3.85));
    for (let a = 0; a < count; a++) {
      if (!mobility[a]) continue;
      const i = a * 3;
      const h = hemWeight[a];
      const mem = 3.8 + 12.2 * (1 - h) * (1 - h);
      let fx = 0;
      let fy = -7.15;
      let fz = 0;

      const speed = windy ? airSpeed[a % N] : 0;
      if (speed > 0.005) {
        const l = leftNode[a];
        const r = rightNode[a];
        const u = upNode[a];
        const d = downNode[a];
        const tx = pos[r] - pos[l];
        const ty = pos[r + 1] - pos[l + 1];
        const tz = pos[r + 2] - pos[l + 2];
        const sx = pos[u] - pos[d];
        const sy = pos[u + 1] - pos[d + 1];
        const sz = pos[u + 2] - pos[d + 2];
        let nx = ty * sz - tz * sy;
        let ny = tz * sx - tx * sz;
        let nz = tx * sy - ty * sx;
        const inv = 1 / Math.max(1e-5, Math.hypot(nx, ny, nz));
        nx *= inv;
        ny *= inv;
        nz *= inv;
        const ax = windX * speed - (pos[i] - prev[i]) / dt;
        const ay = (0.2 + 0.56 * h) * speed - (pos[i + 1] - prev[i + 1]) / dt;
        const az = windZ * speed - (pos[i + 2] - prev[i + 2]) / dt;
        const nSpd = ax * nx + ay * ny + az * nz;
        const pressure = clamp(1.85 * nSpd * Math.abs(nSpd), -60, 60);
        const drag = 0.49 * speed;
        const invDens = airResp[a];
        const lift = 0.73 * h * h * speed * speed;
        const rx = pos[i];
        const rz = pos[i + 2] - dressHull.centerZ;
        const outward = (0.5 * lift) / Math.max(0.01, Math.hypot(rx, rz));
        fx = invDens * (pressure * nx + drag * ax + outward * rx);
        fy += invDens * (pressure * ny + drag * ay + lift);
        fz = invDens * (pressure * nz + drag * az + outward * rz);
      }

      if (stockingGrab?.held) {
        const d = stockingGrab.target;
        const o = stockingGrab.origin;
        const dx = rest[i] - o.x;
        const dz = rest[i + 2] - o.z;
        const reach = smooth(2.08, Math.max(2.45, rest[i + 1] - 0.12), o.y);
        const inf = reach * h * Math.exp(-(dx * dx + dz * dz) / 0.52);
        fx += 40 * inf * d.x;
        fz += 40 * inf * d.z;
        fy += inf * (24 * d.y + 9 * Math.hypot(d.x, d.z));
      }

      for (let k = 0; k < 3; k++) {
        const idx = i + k;
        const cur = pos[idx];
        const vel = (cur - prev[idx]) * damp;
        const crease = calmPose ? (calmPose[idx] - cur) * (4.5 + 2.5 * (1 - h)) : 0;
        const acc = (rest[idx] - cur) * mem + crease + (k === 0 ? fx : k === 1 ? fy : fz);
        pos[idx] = cur + vel + acc * dt * dt;
        prev[idx] = cur;
      }
    }

    // 3 PBD constraint passes
    for (let iter = 0; iter < 3; iter++) {
      const rev = iter % 2 === 1;
      for (let q = 0; q < restLen.length; q++) {
        const e = rev ? restLen.length - 1 - q : q;
        const a = edges[2 * e];
        const b = edges[2 * e + 1];
        const w = mobility[a] + mobility[b];
        if (w === 0) continue;
        const i = 3 * a;
        const k = 3 * b;
        const dx = pos[k] - pos[i];
        const dy = pos[k + 1] - pos[i + 1];
        const dz = pos[k + 2] - pos[i + 2];
        const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (len < 1e-6) continue;
        const corr = ((len - restLen[e]) / len) * (stiffness[e] / w);
        const wa = corr * mobility[a];
        const wb = corr * mobility[b];
        pos[i] += wa * dx;
        pos[i + 1] += wa * dy;
        pos[i + 2] += wa * dz;
        pos[k] -= wb * dx;
        pos[k + 1] -= wb * dy;
        pos[k + 2] -= wb * dz;
      }
      if (pinch) {
        const d = pinch.delta;
        for (const p of pinch.pins) {
          const i = 3 * p.a;
          const w = p.w * mobility[p.a];
          pos[i] += (p.x + d.x - pos[i]) * w;
          pos[i + 1] += (p.y + d.y - pos[i + 1]) * w;
          pos[i + 2] += (p.z + d.z - pos[i + 2]) * w;
        }
      }
      for (let a = 0; a < count; a++) {
        if (mobility[a]) collide(pos, a * 3, 0.021 + clearance[a]);
      }
    }

    if (calmPose && !forced && awake < 0.24) {
      const rem = smooth(0, 0.24, awake);
      const prevRem = smooth(0, 0.24, awake + dt);
      const mix = 1 - rem / Math.max(1e-9, prevRem);
      for (let i = 0; i < pos.length; i++) {
        pos[i] += (calmPose[i] - pos[i]) * mix;
        prev[i] += (calmPose[i] - prev[i]) * mix;
      }
    }
  }

  const rowW = SKIRT_COLS + 1;
  const hemAngles = new Float64Array(rowW);
  const waistAngles = new Float64Array(rowW);
  const azimuth = (x, z) => Math.atan2(x, z - dressHull.centerZ);
  const unwrap = (v, near) => v + TAU * Math.round((near - v) / TAU);
  for (let col = 0; col <= SKIRT_COLS; col++) {
    const k = (attr.count - rowW + col) * 3;
    waistAngles[col] = unwrap(azimuth(renderRest[k], renderRest[k + 2]), (col / SKIRT_COLS) * TAU);
  }

  function separatePanels(arr) {
    for (let col = 0; col < SKIRT_COLS; col++) {
      const k = 3 * col;
      hemAngles[col] = unwrap(azimuth(arr[k], arr[k + 2]), waistAngles[col]);
    }
    for (let pass = 0; pass < 6; pass++) {
      for (let col = 0; col < SKIRT_COLS; col++) {
        const next = (col + 1) % SKIRT_COLS;
        const turn = next === 0 ? TAU : 0;
        const space = 0.24 * (waistAngles[col + 1] - waistAngles[col]);
        const overlap = space - (hemAngles[next] + turn - hemAngles[col]);
        if (overlap > 0) {
          hemAngles[col] -= overlap * 0.5;
          hemAngles[next] += overlap * 0.5;
        }
      }
    }
    const end = hemAngles[0] + TAU;
    for (let col = 1; col < SKIRT_COLS; col++) {
      hemAngles[col] = clamp(hemAngles[col], hemAngles[col - 1] + 0.0007, end - (SKIRT_COLS - col) * 0.0007);
    }
    hemAngles[SKIRT_COLS] = end;

    for (let col = 0; col <= SKIRT_COLS; col++) {
      const seam = 3 * (attr.count - rowW + col);
      arr[seam] = renderRest[seam];
      arr[seam + 1] = renderRest[seam + 1];
      arr[seam + 2] = renderRest[seam + 2];
      const seamY = arr[seam + 1];
      let ceiling = seamY - 0.003;
      for (let k = seam - rowW * 3; k >= 0; k -= rowW * 3) {
        const y = Math.min(arr[k + 1], ceiling);
        const w = smooth(2.96, seamY, y);
        const ang = hemAngles[col] + (waistAngles[col] - hemAngles[col]) * w;
        const rad = Math.hypot(arr[k], arr[k + 2] - dressHull.centerZ);
        arr[k] = Math.sin(ang) * rad;
        arr[k + 1] = y;
        arr[k + 2] = dressHull.centerZ + Math.cos(ang) * rad;
        collide(arr, k, 0.016 + renderClear[k / 3]);
        ceiling = y - 0.003;
      }
    }
  }

  function flush() {
    if (!dirty) return;
    dirty = false;
    const arr = attr.array;
    for (let a = 0; a < attr.count; a++) {
      const i = 3 * a;
      let x = renderRest[i];
      let y = renderRest[i + 1];
      let z = renderRest[i + 2];
      for (let q = 0; q < 4; q++) {
        const j = bindIds[4 * a + q] * 3;
        const w = bindW[4 * a + q];
        x += (pos[j] - rest[j]) * w;
        y += (pos[j + 1] - rest[j + 1]) * w;
        z += (pos[j + 2] - rest[j + 2]) * w;
      }
      arr[i] = x;
      arr[i + 1] = y;
      arr[i + 2] = z;
    }
    separatePanels(arr);
    attr.needsUpdate = true;
    geom.computeVertexNormals();
    closeNormalSeam(geom, SKIRT_COLS, SKIRT_ROWS);
    geom.computeBoundingSphere();
    updateHemFacing(attr);
    edgeShadow.update(attr, SKIRT_COLS);
  }

  // Pre-settle drape under gravity
  for (let i = 0; i < 180; i++) step(1 / 90, null, 0, 0);
  calmPose = pos.slice();
  awake = 0;
  dirty = true;
  flush();

  return {
    begin,
    step,
    flush,
    pinPosition,
    reset() {
      pinch = null;
      pos.set(calmPose);
      prev.set(calmPose);
      awake = 0;
      dirty = true;
    },
    release() {
      if (pinch) awake = 3.1;
      pinch = null;
    },
    get pinch() {
      return pinch;
    },
    get active() {
      return awake > 0;
    },
  };
}

/**
 * Dynamic stocking tear, bidirectional ladder runs, 3D cross-seam projection, and parallax tear relief.
 */
export function createTearSystem(figure, fabricState) {
  const { body, legs, joinedStitches } = figure;
  const relW = 256;
  const relH = 384;
  const relCanvas = document.createElement('canvas');
  relCanvas.width = relW;
  relCanvas.height = relH;
  const relCtx = relCanvas.getContext('2d', { willReadFrequently: true });

  const stampCanvas = document.createElement('canvas');
  stampCanvas.width = 1024;
  stampCanvas.height = 1536;
  const stampCtx = stampCanvas.getContext('2d', { willReadFrequently: true });

  let lastTearSnapshot = null;

  function computeOpeningField(mask) {
    relCtx.drawImage(mask, 0, 0, relW, relH);
    const data = relCtx.getImageData(0, 0, relW, relH).data;
    const field = new Float32Array(relW * relH);
    for (let i = 0; i < field.length; i++) {
      const lost = 1 - data[4 * i + 1] / 255;
      field[i] = lost * lost;
    }
    const tmp = new Float32Array(field.length);
    for (const rad of [2, 3, 3]) {
      const n = 2 * rad + 1;
      for (let y = 0; y < relH; y++) {
        const row = y * relW;
        let sum = 0;
        for (let j = -rad; j <= rad; j++) sum += field[row + ((j + relW) % relW)];
        for (let x = 0; x < relW; x++) {
          tmp[row + x] = sum / n;
          sum += field[row + ((x + rad + 1) % relW)] - field[row + ((x - rad + relW) % relW)];
        }
      }
      for (let x = 0; x < relW; x++) {
        let sum = 0;
        for (let j = -rad; j <= rad; j++) sum += tmp[Math.max(0, j) * relW + x];
        for (let y = 0; y < relH; y++) {
          field[y * relW + x] = sum / n;
          sum += tmp[Math.min(relH - 1, y + rad + 1) * relW + x] - tmp[Math.max(0, y - rad) * relW + x];
        }
      }
    }
    return field;
  }

  function sampleField(field, u, v) {
    if (!field) return 0;
    const x = (u - Math.floor(u)) * relW - 0.5;
    const y = clamp((1 - v) * relH - 0.5, 0, relH - 1);
    const col = Math.floor(x);
    const row = Math.floor(y);
    const i = (col + relW) % relW;
    const k = (i + 1) % relW;
    const fx = x - col;
    const fy = y - row;
    const a = row * relW;
    const b = Math.min(row + 1, relH - 1) * relW;
    const top = field[a + i] + (field[a + k] - field[a + i]) * fx;
    return clamp(top + (field[b + i] + (field[b + k] - field[b + i]) * fx - top) * fy, 0, 1);
  }

  function updateTearRelief(leg) {
    const field = leg.holes.length ? computeOpeningField(leg.mask) : null;
    const skin = leg.skin.geometry;
    const cloth = leg.cloth.geometry;
    const vis = cloth.attributes.position.array;
    const p = skin.attributes.position.array;
    const uv = cloth.attributes.uv;

    for (let row = 0; row <= leg.V; row++) {
      const v = row / leg.V;
      for (let col = 0; col <= leg.U; col++) {
        const id = row * (leg.U + 1) + col;
        const k = 3 * id;
        const contact = 1 - smooth(2.94, 3.1, v * TORSO_HEIGHT);
        const open = contact * sampleField(field, uv.getX(id), uv.getY(id));
        const rx = leg.baseCloth[k] - leg.baseSkin[k];
        const rz = leg.baseCloth[k + 2] - leg.baseSkin[k + 2];
        const rad = Math.hypot(rx, rz) || 1;
        const skinRise = 0.01 * open;
        const looseEdge = 0.012 * 4 * open * (1 - open);
        leg.calmSkin[k] = leg.baseSkin[k] + (skinRise * rx) / rad;
        leg.calmSkin[k + 2] = leg.baseSkin[k + 2] + (skinRise * rz) / rad;
        const travel = leg.poseRows[row];
        const dx = travel[0] * leg.poseAmount;
        const dz = travel[1] * leg.poseAmount;
        p[k] = leg.calmSkin[k] + dx;
        p[k + 2] = leg.calmSkin[k + 2] + dz;
        for (const off of [0, 2]) {
          const d = (off === 0 ? rx : rz) / rad;
          leg.calmRest[k + off] = leg.baseCloth[k + off] + d * (skinRise + looseEdge);
          const restVal = leg.calmRest[k + off] + (off === 0 ? dx : dz);
          vis[k + off] += restVal - leg.rest[k + off];
          leg.rest[k + off] = restVal;
        }
      }
    }
    for (const g of [skin, cloth]) {
      g.attributes.position.needsUpdate = true;
      g.computeVertexNormals();
      closeNormalSeam(g, leg.U, leg.V);
      g.computeBoundingSphere();
    }
    for (let j = 0; j < leg.colliders.length; j++) {
      const row = leg.colliders[j];
      const v = j / (leg.colliders.length - 1);
      const contact = 1 - smooth(2.94, 3.1, v * TORSO_HEIGHT);
      for (let k = 0; k < row.radial.length; k++) {
        row.radial[k] = row.base[k] + 0.01 * contact * sampleField(field, row.u[k], v);
      }
    }
    joinKnitNormals(joinedStitches, legs);
  }

  function drawLadders(pen, rx, ry, rand, vertPull) {
    const lanes = clamp(Math.round(rx * 0.36), 12, 22);
    const span = rx * (0.76 + 0.12 * rand(40));
    const lean = (rand(61) - 0.5) * 0.19;
    const tSide = (rand(43) - 0.5) * 0.86;
    const lowerLong = vertPull < 0.23;

    for (const sign of [-1, 1]) {
      const long = (sign > 0) === lowerLong;
      const offset = sign > 0 ? tSide : -tSide;
      const course = clamp(ry * 0.12, 3.2, 6.2);
      const track = (x, y) => {
        const t = Math.min(1, Math.abs(y) / (ry * 6));
        return x * (1 - 0.24 * t) + rx * (((lean * y) / ry) * 0.36 + 0.034 * Math.sin((y / ry) * 2.4) * t);
      };
      for (let lane = 0; lane < lanes; lane++) {
        const left = span * (((lane + 0.2 * Math.sin(2.43 * lane)) * 2) / lanes - 1);
        const right = span * (((lane + 1 + 0.2 * Math.sin(2.43 * (lane + 1))) * 2) / lanes - 1);
        const mid = (left + right) / 2;
        const u = mid / span;
        const env = Math.exp(-((u - offset) ** 2) / 0.51);
        const root = ry * 0.78 * Math.sqrt(Math.max(0.04, 1 - (mid / rx) ** 2));
        const len = ry * (0.68 + (long ? 4.75 : 2.85) * env) * (0.73 + 0.23 * rand(lane + sign * 20) + 0.26 * Math.sin(lane * 1.43 + offset) ** 2);
        const skew = (rand(92 + lane) - 0.5) * 3;
        for (let j = 0, d = 0; d < len; j++) {
          const t = d / len;
          const step = course * (0.75 + 0.65 * rand(150 + j + lane * 35));
          const y = sign * (root + d);
          const end = sign * (root + Math.min(len, d + step));
          const bar = (j % 5 === 1 ? 0.96 : 0.18) + 0.35 * rand(309 + j + lane);
          const inset = (right - left) * (0.085 + 0.11 * rand(lane + 200) + 0.26 * smooth(0.54, 1, t));
          const x0 = left + inset;
          const x1 = right - inset;
          const tone = Math.round(26 + 75 * rand(241 + lane) + (143 + 12 * Math.sin(lane * 1.43)) * smooth(0.39, 1, t));
          pen.fillStyle = `rgb(${tone},255,255)`;
          pen.beginPath();
          pen.moveTo(track(x0, y), y);
          pen.lineTo(track(x1, y), y + skew);
          pen.lineTo(track(x1, end), end + skew);
          pen.lineTo(track(x0, end), end);
          pen.closePath();
          pen.fill();

          pen.strokeStyle = `rgb(239,255,${Math.round(77 + 174 * t)})`;
          pen.lineWidth = 0.62;
          pen.beginPath();
          pen.moveTo(track(left, y), y);
          pen.lineTo(track(left, end), end);
          pen.stroke();
          d += step + bar;
        }
      }

      pen.save();
      pen.globalCompositeOperation = 'source-over';
      for (let k = 0; k < (long ? 11 : 6); k++) {
        const dist = sign * ry * (1.04 + k * 0.15 + 0.09 * rand(604 + k));
        const mid = span * (offset + 0.42 * (rand(630 + k) - 0.5));
        const half = span * (0.12 + 0.21 * rand(652 + k));
        const left = track(mid - half, dist);
        const right = track(mid + half, dist);
        pen.strokeStyle = 'rgba(183,255,84,0.67)';
        pen.lineWidth = 0.75 + 0.65 * rand(672 + k);
        pen.beginPath();
        pen.moveTo(left, dist);
        pen.quadraticCurveTo((left + right) / 2, dist + 2.4, right, dist - 0.9);
        pen.stroke();
      }
      pen.restore();
    }
  }

  function projectRiseTear(patch, scaleX, scaleY) {
    const { leg, triangle, bary } = patch;
    const corners = triangle.map((i) => new THREE.Vector3().fromArray(leg.rest, 3 * i));
    const origin = new THREE.Vector3();
    corners.forEach((p, k) => origin.addScaledVector(p, bary.getComponent(k)));
    const normal = THREE.Triangle.getNormal(corners[0], corners[1], corners[2], new THREE.Vector3());
    const across = new THREE.Vector3(0, 1, 0).cross(normal);
    if (across.lengthSq() < 0.012) across.set(1, 0, 0).addScaledVector(normal, -normal.x);
    across.normalize();
    const along = normal.clone().cross(across).normalize();
    const ids = new Set(patch.nodes.map((n) => n.id));
    const w = stampCanvas.width;
    const h = stampCanvas.height;
    const hw = Math.min(w / 2, Math.ceil(0.18 * scaleX));
    const hh = Math.min(h / 2, Math.ceil(0.84 * scaleY));
    const ink = stampCtx.getImageData(w / 2 - hw, h / 2 - hh, 2 * hw, 2 * hh);

    for (const owner of patch.meshLegs) {
      const g = owner.cloth.geometry;
      const idx = g.index.array;
      const uv = g.attributes.uv;
      const cache = new Map();
      const pixels = owner.pen.getImageData(0, 0, w, h);
      const getV = (i) => {
        let v = cache.get(i);
        if (!v) {
          const p = new THREE.Vector3().fromArray(owner.rest, i * 3).sub(origin);
          v = { u: uv.getX(i) * w, v: (1 - uv.getY(i)) * h, x: hw + p.dot(across) * scaleX, y: hh - p.dot(along) * scaleY, depth: p.dot(normal) };
          cache.set(i, v);
        }
        return v;
      };
      for (let f = 0; f < idx.length; f += 3) {
        const ia = idx[f];
        const ib = idx[f + 1];
        const ic = idx[f + 2];
        if (!ids.has(owner.riseIds[ia]) || !ids.has(owner.riseIds[ib]) || !ids.has(owner.riseIds[ic])) continue;
        const a = getV(ia);
        const b = getV(ib);
        const c = getV(ic);
        if (Math.max(a.x, b.x, c.x) < 0 || Math.min(a.x, b.x, c.x) >= ink.width || Math.max(a.y, b.y, c.y) < 0 || Math.min(a.y, b.y, c.y) >= ink.height) continue;
        if ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y) >= 0) continue;
        const bu = b.u - a.u;
        const bv = b.v - a.v;
        const cu = c.u - a.u;
        const cv = c.v - a.v;
        const det = bu * cv - bv * cu;
        if (Math.abs(det) < 1e-7) continue;
        const l = Math.max(0, Math.floor(Math.min(a.u, b.u, c.u)));
        const r = Math.min(w - 1, Math.ceil(Math.max(a.u, b.u, c.u)));
        const t = Math.max(0, Math.floor(Math.min(a.v, b.v, c.v)));
        const bot = Math.min(h - 1, Math.ceil(Math.max(a.v, b.v, c.v)));
        for (let y = t; y <= bot; y++) {
          for (let x = l; x <= r; x++) {
            const u = x + 0.5 - a.u;
            const v = y + 0.5 - a.v;
            const s = (u * cv - v * cu) / det;
            const q = (bu * v - bv * u) / det;
            if (s < 0 || q < 0 || s + q > 1 || Math.abs(a.depth + s * (b.depth - a.depth) + q * (c.depth - a.depth)) > 0.22) continue;
            const sx = Math.floor(a.x + s * (b.x - a.x) + q * (c.x - a.x));
            const sy = Math.floor(a.y + s * (b.y - a.y) + q * (c.y - a.y));
            if (sx < 0 || sy < 0 || sx >= ink.width || sy >= ink.height) continue;
            const from = (sy * ink.width + sx) * 4;
            const to = (y * w + x) * 4;
            for (let k = 0; k < 3; k++) pixels.data[to + k] = Math.min(pixels.data[to + k], ink.data[from + k]);
          }
        }
      }
      owner.pen.putImageData(pixels, 0, 0);
      owner.texture.needsUpdate = true;
    }
  }

  function stampTear(leg, uv, delta, patch) {
    lastTearSnapshot = (patch?.rise ? legs : [leg]).map((owner) => ({
      owner,
      holes: owner.holes.slice(),
      pixels: owner.pen.getImageData(0, 0, owner.mask.width, owner.mask.height),
    }));

    const pen = stampCtx;
    const w = stampCanvas.width;
    const h = stampCanvas.height;
    pen.fillStyle = '#ffffff';
    pen.fillRect(0, 0, w, h);

    const projected = !!patch?.rise;
    const cx = w / 2;
    const cy = projected ? h / 2 : (1 - uv.y) * h;
    const seed = uv.x * 198 + uv.y * 353 + leg.holes.length * 42;
    const rand = (n) => {
      const x = Math.sin(n * 78.23 + seed * 41.5) * 43758.5;
      return x - Math.floor(x);
    };

    const scaleX = w / (TAU * sampleLegProfile(uv.y * TORSO_HEIGHT, 1));
    const rx = (0.064 + 0.016 * (1 - Math.min(1, Math.abs(delta.y)))) * (0.79 + 0.35 * rand(390)) * clamp(1.08 - fabricState.denier * 0.003, 0.8, 1.06) * scaleX;
    const ry = ((0.109 + Math.min(0.06, Math.abs(delta.y) * 0.12)) * (0.84 + 0.3 * rand(493)) * h) / TORSO_HEIGHT;

    const onCourse = (u) => legSurfacePoint(u, courseHeight(uv.y * TORSO_HEIGHT, courseOffset(legAzimuth(u, leg.side))) / TORSO_HEIGHT, leg.side);
    const courseAxis = onCourse(uv.x + 0.002).sub(onCourse(uv.x - 0.002)).transformDirection(body.matrixWorld);

    pen.save();
    pen.translate(cx, cy);
    pen.rotate(clamp(-delta.dot(courseAxis) * 0.06, -0.075, 0.075));
    pen.globalCompositeOperation = 'darken';
    drawLadders(pen, rx, ry, rand, delta.y);

    // Central jagged tear opening
    pen.beginPath();
    for (let k = 0; k <= 110; k++) {
      const a = (k / 110) * TAU;
      const ruffle = 1 + 0.072 * Math.sin(3 * a + seed) + 0.036 * Math.cos(5 * a - seed * 0.2) + 0.022 * Math.cos(9 * a + seed * 0.3) + 0.014 * Math.sin(19 * a + seed);
      const x = (Math.cos(a) * ruffle + 0.12 * Math.sin(a) * Math.sin(seed)) * rx;
      const y = Math.sin(a) * ry * ruffle + x * 0.065;
      if (k === 0) pen.moveTo(x, y);
      else pen.lineTo(x, y);
    }
    pen.closePath();
    pen.fillStyle = '#000000';
    pen.fill();

    // Surviving tensile bridges across the hole
    pen.globalCompositeOperation = 'source-over';
    const end = rand(42) > 0.5 ? 1 : -1;
    const bridges = 2 + Math.floor(rand(52) * 4);
    for (let k = 0; k < bridges; k++) {
      const frac = (k === bridges - 1 ? -end : end) * (0.45 + 0.48 * rand(k + 425));
      const bw = rx * Math.sqrt(1 - frac * frac);
      const by = ry * frac;
      const slant = (rand(k + 73) - 0.5) * 6;
      pen.strokeStyle = 'rgba(177,0,63,0.96)';
      pen.lineWidth = 1.15 + 1.05 * rand(k + 63);
      pen.beginPath();
      pen.moveTo(-1.02 * bw, by);
      pen.bezierCurveTo(-0.43 * bw, by + slant, 0.26 * bw, by + 1.8 + slant, bw * 1.02, by + slant * 0.72);
      pen.stroke();
    }
    pen.restore();

    if (projected) {
      projectRiseTear(patch, scaleX, h / TORSO_HEIGHT);
      leg.holes.push(uv.clone());
      updateTearRelief(leg);
      return;
    }

    // Link nearby failures along the same wale
    for (const old of leg.holes) {
      const du = uv.x - old.x - Math.round(uv.x - old.x);
      const dv = uv.y - old.y;
      if (Math.abs(du) > 0.022 || Math.abs(dv) > 0.15 || Math.abs(dv) < 0.018) continue;
      const ox = cx - du * w;
      const oy = (1 - old.y) * h;
      pen.save();
      pen.globalCompositeOperation = 'darken';
      for (let i = 0; i < 64; i++) {
        const s = ((i / 63) * 2 - 1) * rx * 0.8;
        const center = 1 - Math.abs(i / 32 - 1);
        pen.lineWidth = 0.7 + rand(i + 53) * 1.6;
        const tone = Math.round(195 - center * 120 + rand(i + 82) * 37);
        pen.strokeStyle = `rgb(${tone},255,229)`;
        pen.beginPath();
        pen.moveTo(ox + s, oy);
        pen.bezierCurveTo(ox + s * 0.77, oy + (cy - oy) * 0.35, cx + s * 0.7, oy + (cy - oy) * 0.65, cx + s, cy);
        pen.stroke();
      }
      pen.restore();
    }

    const dx = uv.x * w - cx;
    leg.pen.save();
    leg.pen.globalCompositeOperation = 'darken';
    leg.pen.drawImage(stampCanvas, dx, 0);
    if (dx !== 0) leg.pen.drawImage(stampCanvas, dx - Math.sign(dx) * w, 0);
    leg.pen.restore();
    leg.texture.needsUpdate = true;
    leg.holes.push(uv.clone());
    updateTearRelief(leg);
  }

  function undoLastTear() {
    if (!lastTearSnapshot) return false;
    for (const { owner, holes, pixels } of lastTearSnapshot) {
      owner.pen.putImageData(pixels, 0, 0);
      owner.holes = holes;
      owner.texture.needsUpdate = true;
      updateTearRelief(owner);
    }
    lastTearSnapshot = null;
    return true;
  }

  function repairAll() {
    lastTearSnapshot = null;
    for (const leg of legs) {
      leg.pen.fillStyle = '#ffffff';
      leg.pen.fillRect(0, 0, leg.mask.width, leg.mask.height);
      leg.texture.needsUpdate = true;
      leg.holes = [];
      updateTearRelief(leg);
    }
  }

  return {
    stampTear,
    updateTearRelief,
    undoLastTear,
    repairAll,
    hasUndo: () => !!lastTearSnapshot,
  };
}

/**
 * Renders live stocking + tear shadow maps (1024x1024 depth + coverage) from the studio key light.
 */
export function createYarnShadowPass(renderer, figure, fabricState) {
  const { body, legs } = figure;
  const size = 1024;
  const maps = [];
  const eye = new THREE.OrthographicCamera(-2.2, 2.2, 2.2, -2.2, 0.25, 9);
  const matrix = new THREE.Matrix4();
  const dir = new THREE.Vector3();
  const lastDir = new THREE.Vector3();
  const invQuat = new THREE.Quaternion();
  const focus = new THREE.Vector3(0, 2.05, 0);
  const versions = legs.map(() => [-1, -1, -1, -1]);

  for (const leg of legs) {
    const target = new THREE.WebGLRenderTarget(size, size, {
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthTexture: new THREE.DepthTexture(size, size, THREE.UnsignedIntType),
      generateMipmaps: false,
    });
    const casters = new THREE.Scene();
    const { uPatterned, uDenier, uYarnTile, uYarnRepeat } = leg.uniforms;
    const mat = new THREE.ShaderMaterial({
      uniforms: { uCoverage: { value: leg.texture }, uPatterned, uDenier, uYarnTile, uYarnRepeat },
      side: THREE.DoubleSide,
      vertexShader: SHADOW_CASTER_VERTEX,
      fragmentShader: SHADOW_CASTER_FRAGMENT,
    });
    const mesh = new THREE.Mesh(leg.cloth.geometry, mat);
    mesh.frustumCulled = false;
    casters.add(mesh);
    maps.push({ target, casters });

    leg.skin.material.uniforms.uYarnLightMatrix.value = matrix;
    leg.skin.material.uniforms.uYarnDepth.value = target.depthTexture;
    leg.skin.material.uniforms.uYarnCoverage.value = target.texture;
  }

  return function renderYarnShadows() {
    dir.set(-0.73, 0.52, 0.87).normalize().applyQuaternion(invQuat.copy(body.quaternion).invert());
    let changed = dir.distanceToSquared(lastDir) > 1.8e-5;
    for (let i = 0; i < legs.length; i++) {
      const leg = legs[i];
      const pVer = leg.cloth.geometry.attributes.position.version;
      const tVer = leg.texture.version;
      const v = versions[i];
      if (v[0] !== pVer || v[1] !== tVer || v[2] !== fabricState.color || v[3] !== fabricState.denier) {
        changed = true;
        versions[i] = [pVer, tVer, fabricState.color, fabricState.denier];
      }
    }
    if (!changed) return;
    lastDir.copy(dir);
    eye.position.copy(focus).addScaledVector(dir, 5);
    eye.lookAt(focus);
    eye.updateMatrixWorld();
    matrix.multiplyMatrices(eye.projectionMatrix, eye.matrixWorldInverse);
    for (const { target, casters } of maps) {
      renderer.setRenderTarget(target);
      renderer.render(casters, eye);
    }
    renderer.setRenderTarget(null);
  };
}

/**
 * Local 90Hz spring-patch stocking physics, leg collision, reflex rig, strain calculation, and 3D glove posing.
 */
export function createStockingSim(figure, fabricState, drape, audio, tearSys) {
  const { body, legs, riseStitches, joinedStitches, dressHull, glove } = figure;
  let grab = null;
  let tension = 0;
  const swing = { x: 0, y: 0, vx: 0, vy: 0 };
  const reflex = { value: 0, velocity: 0, onset: 0, pulse: 0, excitation: 0, lastLoad: 0, side: 1, following: 0, balance: 0 };

  const contactSample = new Float64Array(3);
  const handAxis = new THREE.Vector3();
  const handUp = new THREE.Vector3();
  const handDepth = new THREE.Vector3();
  const handFrame = new THREE.Matrix4();
  const handRot = new THREE.Quaternion();
  const handNorm = new THREE.Vector3();
  const handPull = new THREE.Vector3();
  let handOpen = 1;
  let handRel = 1;
  let handWasHeld = false;
  let handSign = 1;

  function clearLegSurface(pos, i, leg, fromX, fromZ, peer) {
    const x = pos[i];
    const y = pos[i + 1];
    const z = pos[i + 2];
    const h = clamp(((y - stanceOffset(y, leg.side)) / TORSO_HEIGHT) * 200, 0, 199.99999);
    const j = Math.floor(h);
    const v = h - j;
    const lo = leg.colliders[j];
    const hi = leg.colliders[j + 1];
    const cx = lo.cx + (hi.cx - lo.cx) * v;
    const cz = lo.cz + (hi.cz - lo.cz) * v;
    let dx = x - cx;
    let dz = z - cz;
    let d = Math.hypot(dx, dz);
    if (d > Math.max(lo.bound, hi.bound)) return false;

    const surfR = (ax, az) => {
      const ang = (Math.atan2(ax, az) / TAU + 0.5) * 96;
      const k = Math.min(95, Math.floor(ang));
      const t = ang - k;
      const r = lo.radial[k] + (lo.radial[k + 1] - lo.radial[k]) * t;
      const s = hi.radial[k] + (hi.radial[k + 1] - hi.radial[k]) * t;
      return r + (s - r) * v + (peer ? 0.01 : 0.005);
    };

    let surf = surfR(dx, dz);
    if (d >= surf) return false;
    if (peer && (d < 0.0001 || (fromX - cx) * dx + (fromZ - cz) * dz <= 0)) {
      dx = fromX - cx;
      dz = fromZ - cz;
      d = Math.hypot(dx, dz);
      surf = surfR(dx, dz);
    }
    if (d < 1e-7) {
      dx = -leg.side;
      dz = 0;
      d = 1;
    }
    pos[i] = cx + (dx * surf) / d;
    pos[i + 2] = cz + (dz * surf) / d;
    return true;
  }

  function clearPatchFaces(patch, peer, positions) {
    const faces = patch.contactFaces;
    function sep(a, b, c) {
      const edge = c < 0;
      const n = edge ? 2 : 3;
      const x = (positions[a] + positions[b] + (edge ? 0 : positions[c])) / n;
      const y = (positions[a + 1] + positions[b + 1] + (edge ? 0 : positions[c + 1])) / n;
      const z = (positions[a + 2] + positions[b + 2] + (edge ? 0 : positions[c + 2])) / n;
      contactSample[0] = x;
      contactSample[1] = y;
      contactSample[2] = z;
      if (!clearLegSurface(contactSample, 0, peer, x, z, true)) return false;
      const dx = contactSample[0] - x;
      const dz = contactSample[2] - z;
      positions[a] += dx;
      positions[a + 2] += dz;
      positions[b] += dx;
      positions[b + 2] += dz;
      if (!edge) {
        positions[c] += dx;
        positions[c + 2] += dz;
      }
      return true;
    }

    for (let pass = 0; pass < 3; pass++) {
      let touched = false;
      for (let q = 0; q < faces.length; q += 4) {
        const a = faces[q];
        const b = faces[q + 1];
        const c = faces[q + 2];
        const d = faces[q + 3];
        const y = positions[a + 1];
        if (y > 3.23) continue;
        const row = peer.colliders[clamp(Math.round((y / TORSO_HEIGHT) * 200), 0, 200)];
        const m = row.bound + 0.13;
        if (Math.abs(positions[a] - row.cx) > m || Math.abs(positions[a + 2] - row.cz) > m) continue;
        if (sep(a, b, -1)) touched = true;
        if (sep(a, c, -1)) touched = true;
        if (sep(a, d, -1)) touched = true;
        if (sep(a, b, d)) touched = true;
        if (sep(a, c, d)) touched = true;
      }
      if (!touched) break;
      for (const node of patch.nodes) {
        const i = node.index * 3;
        clearLegSurface(positions, i, patch.leg, positions[i], positions[i + 2], false);
        if (positions[i + 1] < 3.23) clearLegSurface(positions, i, peer, positions[i], positions[i + 2], true);
      }
    }
  }

  function parkPatch() {
    if (!grab) return;
    for (const leg of grab.meshLegs) {
      const g = leg.cloth.geometry;
      g.attributes.stretch.array.fill(0);
      g.attributes.stretch.needsUpdate = true;
      g.attributes.position.array.set(leg.rest);
      g.attributes.position.needsUpdate = true;
      g.computeVertexNormals();
      closeNormalSeam(g, leg.U, leg.V);
    }
    joinKnitNormals(joinedStitches, legs);
    if (!grab.rise && grab.leg.holes.length) {
      const leg = grab.leg;
      const skin = leg.skin.geometry;
      const p = skin.attributes.position.array;
      for (const n of grab.nodes) {
        const i = n.index * 3;
        const d = leg.poseRows[n.row];
        p[i] = leg.calmSkin[i] + d[0] * leg.poseAmount;
        p[i + 2] = leg.calmSkin[i + 2] + d[1] * leg.poseAmount;
        if (n.index % (leg.U + 1) === 0) {
          p[i + leg.U * 3] = p[i];
          p[i + leg.U * 3 + 2] = p[i + 2];
        }
      }
      skin.attributes.position.needsUpdate = true;
      skin.computeVertexNormals();
      closeNormalSeam(skin, leg.U, leg.V);
    }
    grab = null;
    glove.group.visible = false;
  }

  function buildRisePatch(leg, triangle, bary, contact) {
    const anchor = triangle[bary.x >= bary.y && bary.x >= bary.z ? 0 : bary.y >= bary.z ? 1 : 2];
    const queue = [leg.riseIds[anchor]];
    const seen = new Set(queue);
    const local = new Map();
    const nodes = [];
    const meshLegs = new Set();

    for (let q = 0; q < queue.length; q++) {
      const id = queue[q];
      const st = riseStitches[id];
      const sample = st.copies[0];
      const p = sample.leg.rest;
      const i = 3 * sample.index;
      const d = Math.hypot((p[i] - contact.x) / 0.68, (p[i + 1] - contact.y) / 0.73, (p[i + 2] - contact.z) / 0.68);
      if (d >= 1) continue;
      for (const other of st.adjacent) {
        if (!seen.has(other)) {
          seen.add(other);
          queue.push(other);
        }
      }
      if (p[i + 1] >= TIGHTS_TOP - 0.012) continue;
      const n = sample.leg.cloth.geometry.attributes.normal;
      local.set(id, nodes.length);
      nodes.push({
        id,
        index: sample.index,
        leg: sample.leg,
        copies: st.copies,
        row: Math.floor(sample.index / (leg.U + 1)),
        weight: (1 - d) ** 2.35,
        loadWeight: (1 - d) ** 1.35,
        nx: n.getX(sample.index),
        ny: n.getY(sample.index),
        nz: n.getZ(sample.index),
        dx: 0,
        dy: 0,
        dz: 0,
        vx: 0,
        vy: 0,
        vz: 0,
      });
      for (const copy of st.copies) meshLegs.add(copy.leg);
    }
    for (const n of nodes) {
      n.nb = Array.from(riseStitches[n.id].adjacent, (id) => local.get(id)).filter((k) => k !== undefined);
    }
    return { nodes, meshLegs: [...meshLegs], anchorIndex: anchor * 3, rise: true, contactFaces: new Uint32Array(0) };
  }

  function buildLegPatch(leg, uv) {
    const { U, V } = leg;
    const cx = Math.round(uv.x * U);
    const cy = Math.round(uv.y * V);
    const normal = leg.cloth.geometry.attributes.normal;
    const rad = sampleLegProfile(uv.y * TORSO_HEIGHT, 1);
    const reach = Math.min(0.68, 2.6 * rad);
    const cols = Math.ceil((U * reach) / (TAU * rad));
    const rows = Math.ceil((V * 0.73) / TORSO_HEIGHT);
    const nodes = [];
    const indexMap = new Map();

    for (let j = Math.max(1, cy - rows); j <= Math.min(V - 1, cy + rows); j++) {
      for (let col = cx - cols; col <= cx + cols; col++) {
        const i = (col + U) % U;
        const index = j * (U + 1) + i;
        if (j > SADDLE_START_ROW && Math.abs(legAzimuth(i / U, leg.side)) > SADDLE_ANGLE + 1e-5) continue;
        const dx = (col / U - uv.x) * TAU * rad;
        const dy = (j / V - uv.y) * TORSO_HEIGHT;
        const d = Math.hypot(dx / reach, dy / 0.73);
        if (d >= 1) continue;
        indexMap.set(index, nodes.length);
        nodes.push({
          index,
          weight: Math.pow(Math.max(0, 1 - d), 2.35),
          loadWeight: (1 - d) ** 1.35,
          nx: normal.getX(index),
          ny: normal.getY(index),
          nz: normal.getZ(index),
          dx: 0,
          dy: 0,
          dz: 0,
          vx: 0,
          vy: 0,
          vz: 0,
          nb: [],
          row: j,
        });
      }
    }
    for (const n of nodes) {
      const i = n.index % (U + 1);
      const start = n.index - i;
      n.nb = [start + ((i + U - 1) % U), start + ((i + 1) % U), n.index - U - 1, n.index + U + 1]
        .map((k) => indexMap.get(k))
        .filter((k) => k !== undefined);
    }
    const cFaces = [];
    for (const n of nodes) {
      const col = n.index % (U + 1);
      const row = n.index - col;
      const right = row + ((col + 1) % U);
      const top = n.index + U + 1;
      const diag = right + U + 1;
      if (indexMap.has(right) && indexMap.has(top) && indexMap.has(diag)) {
        cFaces.push(n.index * 3, right * 3, top * 3, diag * 3);
      }
    }
    return { nodes, meshLegs: [leg], contactFaces: new Uint32Array(cFaces), anchorIndex: 3 * (cy * (U + 1) + cx), rise: false };
  }

  function beginGrab(leg, uv, worldPoint, face) {
    const contact = body.worldToLocal(worldPoint.clone());
    const triangle = [face.a, face.b, face.c];
    const corners = triangle.map((id) => new THREE.Vector3().fromBufferAttribute(leg.cloth.geometry.attributes.position, id));
    const bary = new THREE.Vector3();
    THREE.Triangle.getBarycoord(contact, corners[0], corners[1], corners[2], bary);

    parkPatch();
    audio.begin();
    const patch = contact.y > 2.72 ? buildRisePatch(leg, triangle, bary, contact) : buildLegPatch(leg, uv);
    grab = {
      ...patch,
      leg,
      triangle,
      bary,
      uv: uv.clone(),
      worldAnchor: worldPoint.clone(),
      origin: contact,
      target: new THREE.Vector3(),
      held: true,
      pinned: false,
      age: 0,
    };
    grab.contactNode = grab.nodes.reduce((best, n) => (n.weight > best.weight ? n : best), grab.nodes[0]);
    grab.anchorRest = new THREE.Vector3().fromArray(leg.rest, grab.anchorIndex);
    glove.group.visible = true;
    return grab;
  }

  function updateTarget(delta, planeNormal, onTearCallback) {
    if (!grab?.held) return;
    const len = delta.length();
    const limit = 0.29 + 0.56 * (fabricState.elastic / 100) + fabricState.denier * 0.0022;
    const depth = 0.016 + Math.min(0.4, len * 0.57);
    grab.target
      .copy(delta)
      .addScaledVector(planeNormal, -depth)
      .applyQuaternion(body.quaternion.clone().invert())
      .divide(body.scale);
    tension = len / limit;
    audio.drag(grab.target, tension, false);
    if (tension >= 1) {
      audio.tear();
      reflex.side = grab.leg.side;
      reflex.pulse = 0.19;
      tearSys.stampTear(grab.leg, grab.uv, delta, grab);
      releaseGrab(true);
      onTearCallback?.();
    }
  }

  function releaseGrab(broken = false) {
    if (grab?.held) {
      const n = grab.contactNode;
      grab.releaseLift = n ? Math.max(0, n.dx * n.nx + n.dy * n.ny + n.dz * n.nz) : 0;
      grab.pinned = false;
      grab.held = false;
      grab.age = 0;
      grab.target.set(0, 0, 0);
      if (broken) swing.vx += 0.11;
    }
    glove.group.visible = false;
  }

  function setLegPose(leg, val) {
    if (Math.abs(leg.poseAmount - val) < 1e-6) return false;
    const cloth = leg.cloth.geometry;
    const skin = leg.skin.geometry;
    const vis = cloth.attributes.position.array;
    const p = skin.attributes.position.array;
    const live = grab?.meshLegs.includes(leg);
    for (let j = 0; j <= leg.V; j++) {
      const d = leg.poseRows[j];
      const dx = d[0] * val;
      const dz = d[1] * val;
      for (let i = j * (leg.U + 1) * 3, end = i + (leg.U + 1) * 3; i < end; i += 3) {
        const rx = leg.calmRest[i] + dx;
        const rz = leg.calmRest[i + 2] + dz;
        if (live) {
          vis[i] = rx + (vis[i] - leg.rest[i]);
          vis[i + 2] = rz + (vis[i + 2] - leg.rest[i + 2]);
        } else {
          vis[i] = rx;
          vis[i + 2] = rz;
        }
        leg.rest[i] = rx;
        leg.rest[i + 2] = rz;
        p[i] = leg.calmSkin[i] + dx;
        p[i + 2] = leg.calmSkin[i + 2] + dz;
      }
    }
    for (const row of leg.colliders) {
      row.cx = row.bindX + row.travelX * val;
      row.cz = row.bindZ + row.travelZ * val;
    }
    leg.poseAmount = val;
    for (const g of [cloth, skin]) {
      g.attributes.position.needsUpdate = true;
      g.computeVertexNormals();
      closeNormalSeam(g, leg.U, leg.V);
      g.computeBoundingSphere();
    }
    return true;
  }

  function tickReflex(dt) {
    const loaded = !!grab?.held && tension > 0.065;
    const before = reflex.onset;
    reflex.onset = loaded ? reflex.onset + dt : 0;
    const loadRate = loaded ? Math.max(0, (tension - reflex.lastLoad) / dt) : 0;
    reflex.lastLoad = loaded ? tension : 0;
    reflex.excitation = Math.max(reflex.excitation * Math.exp(-dt / 0.68), smooth(0.25, 1.6, loadRate));
    if (reflex.onset > 0.055 && before <= 0.055) reflex.excitation = 1;
    if (loaded) reflex.side = grab.leg.side;
    reflex.pulse = Math.max(0, reflex.pulse - dt);

    const load = loaded && reflex.onset > 0.055 ? smooth(0.065, 0.66, tension) : 0;
    const target = Math.max(load * (0.49 + 0.51 * reflex.excitation), reflex.pulse > 0 ? 0.98 : 0);
    const omega = target > reflex.value ? 18 : 8.7;
    const err = reflex.value - target;
    const b = reflex.velocity + omega * err;
    const e = Math.exp(-omega * dt);
    reflex.value = clamp(target + (err + b * dt) * e, 0, 1);
    reflex.velocity = (reflex.velocity - omega * b * dt) * e;
    if (!target && reflex.value < 0.0003 && Math.abs(reflex.velocity) < 0.005) {
      reflex.value = 0;
      reflex.velocity = 0;
    }
    reflex.following += (reflex.value * 0.88 - reflex.following) * (1 - Math.exp(-dt * 8.2));
    reflex.balance += (reflex.side * reflex.following - reflex.balance) * (1 - Math.exp(-dt * 6.5));
    if (!reflex.value && reflex.following < 0.0006) {
      reflex.following = 0;
      reflex.balance = 0;
    }
    let changed = false;
    for (const leg of legs) {
      if (setLegPose(leg, leg.side === reflex.side ? reflex.value : reflex.following)) changed = true;
    }
    if (changed) joinKnitNormals(joinedStitches, legs);
  }

  function settleReflex() {
    Object.assign(reflex, { balance: 0, following: 0, value: 0, velocity: 0, onset: 0, pulse: 0, excitation: 0, lastLoad: 0 });
    for (const leg of legs) setLegPose(leg, 0);
    joinKnitNormals(joinedStitches, legs);
  }

  function stepPhysics(dt) {
    const held = grab?.held;
    if (!held && !drape.pinch) tension *= Math.exp(-dt * 9);
    const elastic = fabricState.elastic / 100;
    const forcing = held ? grab.target : drape.pinch?.delta;
    const swayX = forcing ? forcing.x * 0.065 : 0;
    const swayY = forcing ? forcing.y * 0.05 : 0;
    swing.vx += ((swayX - swing.x) * 62 - 6 * swing.vx) * dt;
    swing.vy += ((swayY - swing.y) * 62 - 6 * swing.vy) * dt;
    swing.x += swing.vx * dt;
    swing.y += swing.vy * dt;
    if (!grab) return;

    const { nodes, target, leg } = grab;
    const anc = grab.anchorIndex;
    const tx = held ? target.x - (leg.rest[anc] - grab.anchorRest.x) : 0;
    const tz = held ? target.z - (leg.rest[anc + 2] - grab.anchorRest.z) : 0;
    const spring = held ? 760 : 180 + 100 * elastic;
    const coupling = held ? 70 : 110;
    const damping = held ? 34 : grab.rise ? 2 * Math.sqrt(spring) : 11.5 + 3 * (1 - elastic);
    const drag = Math.exp(-damping * dt);

    for (const n of nodes) {
      let ax = 0;
      let ay = 0;
      let az = 0;
      for (const id of n.nb) {
        const q = nodes[id];
        ax += q.dx - n.dx;
        ay += q.dy - n.dy;
        az += q.dz - n.dz;
      }
      let fx = tx;
      let fy = target.y;
      let fz = tz;
      if (grab.rise) {
        const nLoad = fx * n.nx + fy * n.ny + fz * n.nz;
        const lift = Math.max(0, nLoad);
        const slide = 0.08 + 0.6 * smooth(0.09, 0.44, lift);
        const shear = Math.hypot(fx - nLoad * n.nx, fy - nLoad * n.ny, fz - nLoad * n.nz);
        const out = (1 - slide) * lift + 0.25 * shear;
        fx = slide * fx + out * n.nx;
        fy = slide * fy + out * n.ny;
        fz = slide * fz + out * n.nz;
      }
      n.vx = (n.vx + ((fx * n.weight - n.dx) * spring + ax * coupling) * dt) * drag;
      n.vy = (n.vy + ((fy * n.weight - n.dy) * spring + ay * coupling) * dt) * drag;
      n.vz = (n.vz + ((fz * n.weight - n.dz) * spring + az * coupling) * dt) * drag;
    }

    const active = leg.cloth.geometry.attributes.position.array;
    const peer = legs[leg.side < 0 ? 1 : 0];
    for (const n of nodes) {
      n.dx += n.vx * dt;
      n.dy += n.vy * dt;
      n.dz += n.vz * dt;
      const owner = n.leg || leg;
      const pos = owner.cloth.geometry.attributes.position.array;
      const idx = n.index * 3;
      const inside = Math.min(0, n.dx * n.nx + n.dy * n.ny + n.dz * n.nz);
      n.dx -= inside * n.nx;
      n.dy -= inside * n.ny;
      n.dz -= inside * n.nz;
      const x = owner.rest[idx] + n.dx;
      const y = owner.rest[idx + 1] + n.dy;
      const z = owner.rest[idx + 2] + n.dz;
      const px = pos[idx];
      const pz = pos[idx + 2];
      n.previousX = px;
      n.previousZ = pz;
      pos[idx] = x;
      pos[idx + 1] = y;
      pos[idx + 2] = z;
      if (!grab.rise || owner.rest[idx + 1] <= 3.0) {
        clearLegSurface(pos, idx, owner, px, pz, false);
        if (y < 3.23) clearLegSurface(pos, idx, owner === leg ? peer : leg, px, pz, true);
      }
    }
    if (!grab.rise) clearPatchFaces(grab, peer, active);

    for (const n of nodes) {
      const owner = n.leg || leg;
      const pos = owner.cloth.geometry.attributes.position.array;
      const i = n.index * 3;
      if (Math.abs(owner.rest[i] + n.dx - pos[i]) + Math.abs(owner.rest[i + 2] + n.dz - pos[i + 2]) > 1e-5) {
        n.dx = pos[i] - owner.rest[i];
        n.dz = pos[i + 2] - owner.rest[i + 2];
        n.vx = clamp((pos[i] - n.previousX) / dt, -4, 4);
        n.vz = clamp((pos[i + 2] - n.previousZ) / dt, -4, 4);
      }
      if (grab.rise) {
        for (let k = 1; k < n.copies.length; k++) {
          const copy = n.copies[k];
          const p = copy.leg.cloth.geometry.attributes.position.array;
          const j = copy.index * 3;
          p[j] = pos[i];
          p[j + 1] = pos[i + 1];
          p[j + 2] = pos[i + 2];
        }
      } else if (n.index % (leg.U + 1) === 0) {
        const seam = i + 3 * leg.U;
        pos[seam] = pos[i];
        pos[seam + 1] = pos[i + 1];
        pos[seam + 2] = pos[i + 2];
      }
      if (pos[i + 1] > 2.54) dressHull.deposit(pos[i], pos[i + 1], pos[i + 2]);
    }

    for (const meshLeg of grab.meshLegs) meshLeg.cloth.geometry.attributes.position.needsUpdate = true;
    if (!held) {
      const n = grab.contactNode;
      if (n && grab.releaseLift > 0.014) {
        const gap = n.dx * n.nx + n.dy * n.ny + n.dz * n.nz;
        if (gap < Math.max(0.009, grab.releaseLift * 0.1)) {
          audio.contact(Math.min(1, grab.releaseLift * 2.2), Math.max(0, -(n.vx * n.nx + n.vy * n.ny + n.vz * n.nz)));
          grab.releaseLift = 0;
        }
      }
      grab.age += dt;
      if (grab.age > 0.98) parkPatch();
    }
  }

  function updateContactSkin() {
    if (!grab || !grab.leg.holes.length || grab.rise) return;
    const { leg, nodes } = grab;
    const skin = leg.skin.geometry;
    const p = skin.attributes.position.array;
    const cloth = leg.cloth.geometry.attributes.position.array;
    let changed = false;
    for (const n of nodes) {
      const i = n.index * 3;
      const row = leg.poseRows[n.row];
      const dx = row[0] * leg.poseAmount;
      const dz = row[1] * leg.poseAmount;
      const sep = Math.hypot(cloth[i] - leg.rest[i], cloth[i + 1] - leg.rest[i + 1], cloth[i + 2] - leg.rest[i + 2]);
      const att = 1 - smooth(0.006, 0.045, sep);
      const x = leg.baseSkin[i] + dx + (leg.calmSkin[i] - leg.baseSkin[i]) * att;
      const z = leg.baseSkin[i + 2] + dz + (leg.calmSkin[i + 2] - leg.baseSkin[i + 2]) * att;
      if (Math.abs(x - p[i]) + Math.abs(z - p[i + 2]) > 1e-6) {
        p[i] = x;
        p[i + 2] = z;
        changed = true;
      }
      if (n.index % (leg.U + 1) === 0) {
        p[i + leg.U * 3] = x;
        p[i + leg.U * 3 + 2] = z;
      }
    }
    if (changed) {
      skin.attributes.position.needsUpdate = true;
      skin.computeVertexNormals();
      closeNormalSeam(skin, leg.U, leg.V);
    }
  }

  const acrossV = new THREE.Vector3();
  const upV = new THREE.Vector3();
  const normV = new THREE.Vector3();
  function updateMeshStrain() {
    if (!grab) return;
    const { leg, nodes, anchorIndex } = grab;
    const geom = leg.cloth.geometry;
    const pos = geom.attributes.position.array;
    const rest = leg.rest;
    const stretch = geom.attributes.stretch;
    const load = Math.hypot(pos[anchorIndex] - rest[anchorIndex], pos[anchorIndex + 1] - rest[anchorIndex + 1], pos[anchorIndex + 2] - rest[anchorIndex + 2]);

    if (grab.rise) {
      for (const n of nodes) {
        const i = 3 * n.index;
        const p = n.leg.rest;
        let ext = 0;
        for (const id of n.nb) {
          const q = nodes[id];
          const j = 3 * q.index;
          const r = q.leg.rest;
          const x = p[i] - r[j];
          const y = p[i + 1] - r[j + 1];
          const z = p[i + 2] - r[j + 2];
          const len = Math.hypot(x, y, z);
          if (len > 0.002) ext = Math.max(ext, Math.hypot(x + n.dx - q.dx, y + n.dy - q.dy, z + n.dz - q.dz) / len - 1);
        }
        for (const copy of n.copies) copy.leg.cloth.geometry.attributes.stretch.array[copy.index] = ext + 0.95 * load * n.loadWeight;
      }
      for (const owner of grab.meshLegs) owner.cloth.geometry.attributes.stretch.needsUpdate = true;
      return;
    }

    const tangArea = (coords, l, r, b, a) => {
      acrossV.set(coords[r] - coords[l], coords[r + 1] - coords[l + 1], coords[r + 2] - coords[l + 2]);
      upV.set(coords[a] - coords[b], coords[a + 1] - coords[b + 1], coords[a + 2] - coords[b + 2]);
      return normV.crossVectors(acrossV, upV).length();
    };
    const stride = leg.U + 1;
    for (const n of nodes) {
      const row = n.row * stride;
      const col = n.index - row;
      const l = 3 * (row + ((col + leg.U - 1) % leg.U));
      const r = 3 * (row + ((col + 1) % leg.U));
      const b = 3 * (n.index - stride);
      const a = 3 * (n.index + stride);
      const baseArea = tangArea(rest, l, r, b, a);
      const baseU = acrossV.length();
      const baseV = upV.length();
      const area = tangArea(pos, l, r, b, a) / Math.max(1e-6, baseArea);
      const axial = Math.max(acrossV.length() / Math.max(1e-4, baseU), upV.length() / Math.max(1e-4, baseV));
      const ext = 0.74 * Math.max(0, area - 1) + 0.42 * Math.max(0, axial - 1) + 0.95 * load * n.loadWeight * smooth(0.5, 1, area);
      stretch.array[n.index] = ext;
      if (col === 0) stretch.array[n.index + leg.U] = ext;
    }
    stretch.needsUpdate = true;
  }

  function poseHand(dt, angle) {
    const pin = drape.pinch;
    const held = grab?.held || pin;
    if (held) {
      if (!handWasHeld) {
        handOpen = 1;
        handSign = pin ? (pin.point.x >= 0 ? 1 : -1) : grab.leg.side;
      }
      handOpen *= Math.exp(-dt * 33);
      handRel = 0;
      glove.group.visible = true;
      if (pin) {
        drape.pinPosition(glove.group.position);
        handNorm.set(pin.point.x, 0, pin.point.z - dressHull.centerZ).normalize();
        handPull.copy(pin.delta);
      } else {
        const { leg, triangle, bary } = grab;
        const g = leg.cloth.geometry;
        const pos = g.attributes.position;
        const norm = g.attributes.normal;
        glove.group.position.set(0, 0, 0);
        handNorm.set(0, 0, 0);
        for (let k = 0; k < 3; k++) {
          const i = triangle[k];
          const w = bary.getComponent(k);
          glove.group.position.x += pos.getX(i) * w;
          glove.group.position.y += pos.getY(i) * w;
          glove.group.position.z += pos.getZ(i) * w;
          handNorm.x += norm.getX(i) * w;
          handNorm.y += norm.getY(i) * w;
          handNorm.z += norm.getZ(i) * w;
        }
        body.localToWorld(glove.group.position);
        handNorm.normalize();
        handPull.copy(grab.target);
      }
      handNorm.applyQuaternion(body.quaternion);
      handPull.applyQuaternion(body.quaternion);
      handAxis.set(Math.cos(angle) * handSign * 0.47, -0.14, -Math.sin(angle) * handSign * 0.47)
        .addScaledVector(handNorm, 0.75)
        .addScaledVector(handPull, 1.6)
        .normalize();
      handDepth.set(Math.sin(angle), 0.06, Math.cos(angle));
      handUp.crossVectors(handDepth, handAxis).multiplyScalar(handSign);
      if (handUp.lengthSq() < 0.008) handUp.set(0, 1, 0);
      handUp.normalize();
      handDepth.crossVectors(handAxis, handUp).multiplyScalar(handSign).normalize();
      handUp.crossVectors(handDepth, handAxis).multiplyScalar(handSign).normalize();
      handFrame.makeBasis(handPull.copy(handAxis).multiplyScalar(handSign), handUp, handDepth);
      handRot.setFromRotationMatrix(handFrame);
      if (!handWasHeld) glove.group.quaternion.copy(handRot);
      else glove.group.quaternion.slerp(handRot, 1 - Math.exp(-dt * 18));
      glove.group.scale.set(handSign, 1, 1);
    } else if (handRel < 1) {
      handRel = Math.min(1, handRel + dt / 0.16);
      handOpen = handRel;
      glove.group.position.addScaledVector(handAxis, dt * 0.72);
      const sc = 1 - smooth(0.3, 1, handRel);
      glove.group.scale.set(handSign * sc, sc, sc);
      glove.group.visible = handRel < 1;
    } else {
      glove.group.visible = false;
    }
    for (const { joint, spread } of glove.joints) joint.rotation.z = spread * handOpen;
    handWasHeld = !!held;
  }

  return {
    beginGrab,
    updateTarget,
    releaseGrab,
    parkPatch,
    stepPhysics,
    tickReflex,
    settleReflex,
    updateContactSkin,
    updateMeshStrain,
    poseHand,
    getGrab: () => grab,
    getTension: () => tension,
    setTension: (v) => {
      tension = v;
    },
    getSwing: () => swing,
    getReflex: () => reflex,
  };
}
