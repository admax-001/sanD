import * as THREE from 'three';

const TAU = Math.PI * 2;

/** Deterministic PRNG (Mulberry32) for repeatable procedural textures */
function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Seamless tileable 2D value noise with integer grid period */
function makeTileNoise(period, seed) {
  const rand = mulberry32(seed);
  const grid = new Float32Array(period * period);
  for (let i = 0; i < grid.length; i++) grid[i] = rand();
  return (u, v) => {
    const x = ((u % 1) + 1) % 1 * period;
    const y = ((v % 1) + 1) % 1 * period;
    const x0 = Math.floor(x) % period;
    const y0 = Math.floor(y) % period;
    const x1 = (x0 + 1) % period;
    const y1 = (y0 + 1) % period;
    const fx = x - Math.floor(x);
    const fy = y - Math.floor(y);
    const sx = fx * fx * (3 - 2 * fx);
    const sy = fy * fy * (3 - 2 * fy);
    const a = grid[y0 * period + x0];
    const b = grid[y0 * period + x1];
    const c = grid[y1 * period + x0];
    const d = grid[y1 * period + x1];
    return (a + (b - a) * sx) * (1 - sy) + (c + (d - c) * sx) * sy;
  };
}

function makeCanvas(size) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  return canvas.getContext('2d');
}

function wrapTexture(ctx, renderer, maxAniso = 8) {
  const tex = new THREE.CanvasTexture(ctx.canvas);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = Math.min(maxAniso, renderer.capabilities.getMaxAnisotropy());
  return tex;
}

/**
 * Generates 100% procedural skin maps:
 * - dermis: RGB packed seamless field (R = perfusion warmth, G = pigment mottling, B = follicle height)
 * - grain: seamless micro-skin relief & slope normals
 */
export function createSkinTextures(renderer) {
  // 1. Packed Dermis Field (512x512)
  const dSize = 512;
  const dCtx = makeCanvas(dSize);
  const dImg = dCtx.createImageData(dSize, dSize);
  const perfLow = makeTileNoise(6, 101);
  const perfMid = makeTileNoise(16, 202);
  const pigLow = makeTileNoise(8, 303);
  const pigMid = makeTileNoise(24, 404);
  const poreFine = makeTileNoise(96, 505);
  const rand = mulberry32(9091);

  // Scatter subtle follicle pits in tile space
  const poreField = new Float32Array(dSize * dSize);
  poreField.fill(0.53);
  for (let i = 0; i < 4200; i++) {
    const px = Math.floor(rand() * dSize);
    const py = Math.floor(rand() * dSize);
    const depth = 0.05 + rand() * 0.14;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const w = dx === 0 && dy === 0 ? 1 : 0.35;
        const ix = (px + dx + dSize) % dSize;
        const iy = (py + dy + dSize) % dSize;
        poreField[iy * dSize + ix] = Math.max(0.18, poreField[iy * dSize + ix] - depth * w);
      }
    }
  }

  for (let y = 0; y < dSize; y++) {
    const v = y / dSize;
    for (let x = 0; x < dSize; x++) {
      const u = x / dSize;
      const idx = (y * dSize + x) * 4;
      const perfusion = 0.5 + (perfLow(u, v) - 0.5) * 0.42 + (perfMid(u, v) - 0.5) * 0.24;
      const pigment = 0.5 + (pigLow(u, v) - 0.5) * 0.36 + (pigMid(u, v) - 0.5) * 0.22;
      const height = poreField[y * dSize + x] + (poreFine(u, v) - 0.5) * 0.08;
      dImg.data[idx] = Math.max(0, Math.min(255, Math.round(perfusion * 255)));
      dImg.data[idx + 1] = Math.max(0, Math.min(255, Math.round(pigment * 255)));
      dImg.data[idx + 2] = Math.max(0, Math.min(255, Math.round(height * 255)));
      dImg.data[idx + 3] = 255;
    }
  }
  dCtx.putImageData(dImg, 0, 0);

  // 2. Micro-skin Grain / Slope Map (256x256)
  const gSize = 256;
  const gCtx = makeCanvas(gSize);
  const gImg = gCtx.createImageData(gSize, gSize);
  const microH = new Float32Array(gSize * gSize);
  const n1 = makeTileNoise(32, 707);
  const n2 = makeTileNoise(64, 808);
  for (let y = 0; y < gSize; y++) {
    const v = y / gSize;
    for (let x = 0; x < gSize; x++) {
      const u = x / gSize;
      // Criss-crossing diamond skin micro-creases
      const diagA = Math.abs(Math.sin(TAU * (u * 14 + v * 10 + 0.14 * n1(u, v))));
      const diagB = Math.abs(Math.sin(TAU * (u * 12 - v * 15 + 0.14 * n2(u, v))));
      const cell = Math.pow(Math.min(diagA, diagB), 0.35);
      microH[y * gSize + x] = 0.48 + 0.36 * cell + 0.16 * n2(u, v);
    }
  }
  for (let y = 0; y < gSize; y++) {
    for (let x = 0; x < gSize; x++) {
      const hL = microH[y * gSize + ((x - 1 + gSize) % gSize)];
      const hR = microH[y * gSize + ((x + 1) % gSize)];
      const hD = microH[((y - 1 + gSize) % gSize) * gSize + x];
      const hU = microH[((y + 1) % gSize) * gSize + x];
      const sx = 0.5 + (hR - hL) * 1.15;
      const sy = 0.5 + (hU - hD) * 1.15;
      const h = microH[y * gSize + x];
      const idx = (y * gSize + x) * 4;
      gImg.data[idx] = Math.max(0, Math.min(255, Math.round(sx * 255)));
      gImg.data[idx + 1] = Math.max(0, Math.min(255, Math.round(sy * 255)));
      gImg.data[idx + 2] = Math.max(0, Math.min(255, Math.round(h * 255)));
      gImg.data[idx + 3] = 255;
    }
  }
  gCtx.putImageData(gImg, 0, 0);

  return {
    dermis: wrapTexture(dCtx, renderer, 8),
    grain: wrapTexture(gCtx, renderer, 4),
  };
}

/**
 * Generates procedural textile library shared across 3D shaders, shadow casters, and UI swatches.
 */
export function createTextileLibrary(renderer) {
  function drawDiagonalNet(ctx, size, step, width, bright) {
    for (const slope of [-1, 1]) {
      const path = new Path2D();
      for (let x = -size * 2; x <= size * 2; x += step) {
        path.moveTo(x, 0);
        path.lineTo(x + slope * size, size);
      }
      ctx.strokeStyle = bright ? '#b4b4b4' : '#6c6c6c';
      ctx.lineWidth = width;
      ctx.stroke(path);
      ctx.strokeStyle = bright ? '#ffffff' : '#a8a8a8';
      ctx.lineWidth = width * 0.44;
      ctx.stroke(path);
    }
  }

  function buildFishnet() {
    const ctx = makeCanvas(256);
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, 256, 256);
    drawDiagonalNet(ctx, 256, 256, 17, true);
    for (const [x, y] of [
      [0, 0],
      [256, 0],
      [128, 128],
      [0, 256],
      [256, 256],
    ]) {
      ctx.fillStyle = '#eaeaea';
      ctx.beginPath();
      ctx.ellipse(x, y, 9.5, 15.5, -0.24, 0, TAU);
      ctx.fill();
    }
    return wrapTexture(ctx, renderer, 8);
  }

  function buildLace() {
    const size = 512;
    const ctx = makeCanvas(size);
    ctx.fillStyle = '#050505';
    ctx.fillRect(0, 0, size, size);
    drawDiagonalNet(ctx, size, 32, 1.55, false);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    function drawLeaf(x, y, rot, sc) {
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(rot);
      ctx.scale(sc, sc);
      const p = new Path2D('M0 0 C-20 -10 -22 -34 -7 -66 C12 -46 18 -18 0 0Z');
      ctx.fillStyle = '#9f9f9f';
      ctx.fill(p);
      ctx.strokeStyle = '#ececec';
      ctx.lineWidth = 3;
      ctx.stroke(p);
      ctx.strokeStyle = '#dadada';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, -2);
      ctx.quadraticCurveTo(0, -34, -7, -62);
      ctx.stroke();
      ctx.restore();
    }

    function drawFlower(x, y, sc, turn) {
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(turn);
      ctx.scale(sc, sc);
      for (let i = 0; i < 5; i++) {
        ctx.rotate(TAU / 5);
        const petal = new Path2D(
          'M-4 -6 C-18 -13 -24 -27 -15 -38 C-9 -44 -2 -43 0 -39 C8 -46 18 -41 20 -31 C22 -20 11 -11 4 -6 Q0 -11 -4 -6Z'
        );
        ctx.fillStyle = '#969696';
        ctx.fill(petal);
        ctx.strokeStyle = '#f3f3f3';
        ctx.lineWidth = 3.8;
        ctx.stroke(petal);
      }
      ctx.fillStyle = '#f4f4f4';
      ctx.beginPath();
      ctx.arc(0, 0, 6.5, 0, TAU);
      ctx.fill();
      ctx.restore();
    }

    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        ctx.save();
        ctx.translate(ox * size, oy * size);
        for (let strand = 0; strand < 2; strand++) {
          ctx.save();
          ctx.translate(strand * 256, strand * 256);
          const stem = new Path2D('M104 0 C40 82 50 158 122 232 S172 428 104 512');
          ctx.strokeStyle = '#b4b4b4';
          ctx.lineWidth = 5.6;
          ctx.stroke(stem);
          ctx.strokeStyle = '#f0f0f0';
          ctx.lineWidth = 2.2;
          ctx.stroke(stem);

          const twigs = new Path2D('M72 126 Q106 102 130 82 M131 246 Q96 235 76 208 M148 394 Q182 378 202 348');
          ctx.strokeStyle = '#d8d8d8';
          ctx.lineWidth = 3.6;
          ctx.stroke(twigs);

          drawLeaf(76, 134, -0.78, 0.78);
          drawLeaf(112, 102, 0.82, 0.84);
          drawLeaf(135, 250, 0.9, 0.74);
          drawLeaf(147, 386, -0.74, 0.82);
          drawLeaf(184, 366, 0.5, 0.65);

          drawFlower(138, 78, strand ? 0.74 : 0.88, 0.32);
          drawFlower(74, 204, 0.56, -0.14);
          drawFlower(202, 344, 0.62, 0.61);
          ctx.restore();
        }
        ctx.restore();
      }
    }
    return wrapTexture(ctx, renderer, 8);
  }

  function buildTartan(palette) {
    const size = 256;
    const ctx = makeCanvas(size);
    const img = ctx.createImageData(size, size);
    const halfPattern = [
      [30, 0],
      [10, 1],
      [4, 0],
      [3, 3],
      [5, 1],
      [2, 2],
      [6, 1],
      [9, 0],
      [51, 2],
      [3, 3],
      [5, 2],
    ];
    const warp = halfPattern.flatMap(([count, dye]) => Array(count).fill(palette[dye]));
    const sett = warp.concat(warp.slice().reverse());
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const twill = ((x + y) & 7) < 4 ? 0.72 : 0.28;
        const wx = sett[x];
        const wy = sett[y];
        const grain = ((x & 1) - (y & 1)) * 1.1;
        const idx = (y * size + x) * 4;
        for (let c = 0; c < 3; c++) {
          img.data[idx + c] = Math.max(0, Math.min(255, wx[c] * twill + wy[c] * (1 - twill) + grain));
        }
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    return wrapTexture(ctx, renderer, 8);
  }

  function buildBrushedWool() {
    const size = 512;
    const ctx = makeCanvas(size);
    const base = ctx.createImageData(size, size);
    const rand = mulberry32(42071);

    for (let y = 0; y < size; y++) {
      const v = y / size;
      for (let x = 0; x < size; x++) {
        const u = x / size;
        const idx = (y * size + x) * 4;
        const warp = 64 * u + 0.12 * Math.sin(TAU * (4 * v + 2 * u));
        const weft = 64 * v + 0.14 * Math.sin(TAU * (3 * u - v));
        const over = ((Math.floor(warp) + Math.floor(weft)) & 3) < 2;
        const crown = -Math.cos(TAU * (over ? warp : weft));
        const mottle = Math.sin(TAU * (3 * u - 2 * v) + Math.sin(TAU * 4 * v));
        base.data[idx] = 104 + 12 * crown + 6 * mottle + 13 * rand();
        base.data[idx + 1] = 94 + 21 * crown;
        base.data[idx + 2] = 0;
        base.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(base, 0, 0);
    ctx.lineCap = 'round';

    const fiberCount = 14500;
    for (let n = 0; n < fiberCount; n++) {
      const x = rand() * size;
      const y = rand() * size;
      const swirl = 0.44 * Math.sin((TAU * (2 * x + y)) / size) + 0.34 * Math.sin((TAU * (x - 3 * y)) / size);
      const angle = -1.1 + swirl + (rand() - 0.5) * 2.35;
      const proud = n >= fiberCount - 1200;
      const len = 2 + rand() ** 2 * (proud ? 19 : 11);
      const dx = Math.cos(angle) * len;
      const dy = Math.sin(angle) * len;
      const bend = (rand() - 0.5) * 0.68;
      const tone = Math.round(52 + 154 * rand());
      const height = Math.round(112 + 116 * rand());
      const tip = proud ? Math.round(148 + 107 * rand()) : 0;
      ctx.strokeStyle = `rgb(${tone},${height},${tip})`;
      ctx.lineWidth = 0.55 + rand() * (proud ? 1.0 : 1.35);

      const oxs = [0];
      const oys = [0];
      const margin = len + 2;
      if (x < margin) oxs.push(size);
      else if (x > size - margin) oxs.push(-size);
      if (y < margin) oys.push(size);
      else if (y > size - margin) oys.push(-size);

      ctx.beginPath();
      for (const ox of oxs) {
        for (const oy of oys) {
          const ax = x + ox;
          const ay = y + oy;
          ctx.moveTo(ax, ay);
          ctx.quadraticCurveTo(ax + dx * 0.55 - dy * bend, ay + dy * 0.55 + dx * bend, ax + dx, ay + dy);
        }
      }
      ctx.stroke();
    }
    return wrapTexture(ctx, renderer, 8);
  }

  function buildKnitBump() {
    const ctx = makeCanvas(64);
    ctx.fillStyle = '#848484';
    ctx.fillRect(0, 0, 64, 64);
    ctx.strokeStyle = '#bcbcbc';
    ctx.lineWidth = 1.5;
    for (let y = -8; y < 72; y += 8) {
      for (let x = -8; x < 72; x += 8) {
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.quadraticCurveTo(x + 1, y + 4, x + 4, y + 6);
        ctx.quadraticCurveTo(x + 7, y + 4, x + 8, y);
        ctx.stroke();
      }
    }
    const tex = wrapTexture(ctx, renderer, 4);
    tex.repeat.set(3, 5);
    return tex;
  }

  return {
    brushedWool: buildBrushedWool(),
    knitBump: buildKnitBump(),
    stockings: [
      { name: '墨黑', ivory: 0 },
      { name: '珍珠白', ivory: 1 },
      { name: '黑色细网格', ivory: 0, map: buildFishnet(), repeat: [38, 52] },
      { name: '白色蕾丝提花', ivory: 1, map: buildLace(), repeat: [5, 10] },
    ],
    skirts: [
      { name: '墨黑双线百褶短裙', short: '墨黑双线' },
      {
        name: '灰蓝格纹百褶短裙',
        short: '灰蓝格纹',
        map: buildTartan([
          [116, 136, 154],
          [53, 73, 96],
          [84, 102, 124],
          [206, 206, 190],
        ]),
      },
      {
        name: '红黑格纹百褶短裙',
        short: '红黑格纹',
        map: buildTartan([
          [148, 48, 54],
          [70, 42, 50],
          [40, 38, 47],
          [194, 142, 118],
        ]),
      },
      { name: '奶白百褶短裙', short: '奶白短裙' },
    ],
  };
}
