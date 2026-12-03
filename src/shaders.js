export const BASE_VERTEX_SHADER = /* glsl */ `
varying vec2 vUv;
varying vec3 vLocal;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;

void main() {
  vLocal = position;
  vUv = uv;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = mat3(modelMatrix) * normal;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const CLOTH_VERTEX_SHADER = /* glsl */ `
attribute float stretch;
attribute vec3 restWale;
attribute vec3 riseWeave;

varying vec2 vUv;
varying vec3 vLocal;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying float vStretch;
varying vec3 vYarnAxis;
varying vec3 vRiseChart;

void main() {
  vLocal = position;
  vUv = uv;
  vStretch = stretch;
  vRiseChart = riseWeave;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = mat3(modelMatrix) * normal;
  vYarnAxis = mat3(modelMatrix) * restWale;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const ABDOMEN_VERTEX_SHADER = /* glsl */ `
attribute float heightAboveBand;

varying vec2 vUv;
varying vec3 vLocal;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying float vBeltDist;

void main() {
  vLocal = position;
  vUv = uv;
  vBeltDist = heightAboveBand;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = mat3(modelMatrix) * normal;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const PILE_VERTEX_SHADER = /* glsl */ `
varying vec2 vUv;
varying vec3 vLocal;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;

void main() {
  vec3 lifted = position + 0.0046 * normal;
  vLocal = lifted;
  vUv = uv;
  vec4 wp = modelMatrix * vec4(lifted, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = mat3(modelMatrix) * normal;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const SHADER_COMMON = /* glsl */ `
uniform float uInspectionLight;
uniform sampler2D uEdgeTexture;

varying vec2 vUv;
varying vec3 vLocal;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;

const float TAU = 6.28318530718;

float filteredCos(float phase) {
  float fw = fwidth(phase);
  return cos(phase * TAU) * exp(-3.2 * fw * fw);
}

float hash21(vec2 p) {
  p = fract(p * vec2(0.1031, 0.11369));
  p += dot(p, p.yx + 19.19);
  return fract((p.x + p.y) * p.x);
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float gaussianBell(float x, float c, float r) {
  float t = (x - c) / r;
  return exp(-t * t);
}

vec3 viewToWorldDir(vec3 dir) {
  return normalize(dir * mat3(viewMatrix));
}

vec3 sightDir() {
  return viewToWorldDir(vec3(0.0, 0.0, 1.0));
}

vec3 keyLightDir() {
  return normalize(mix(vec3(-0.72, 0.64, 0.91), viewToWorldDir(vec3(-1.0, 0.22, 0.15)), uInspectionLight));
}

vec3 rimLightDir() {
  return normalize(vec3(0.81, 0.34, -0.91));
}

float hemOcclusion(vec3 p) {
  vec2 radial = vec2(p.x, p.z + 0.048);
  vec2 edge = texture2D(uEdgeTexture, vec2(atan(radial.x, radial.y) / TAU, 0.5)).rg;
  float hemY = 2.1 + 1.9 * edge.r;
  float air = clamp(1.95 * edge.g - length(radial), 0.0, 0.55);
  float below = hemY - p.y;
  float lower = 0.52 + 0.34 * smoothstep(-0.02, 0.12 + air * 0.35, below) + 0.14 * smoothstep(0.01, 0.05 + 0.18 * air, below);
  float penumbra = 0.10 + 0.58 * air;
  float upper = 0.54 + 0.12 * air + 0.40 * smoothstep(-penumbra, 0.25 + penumbra, below) + 0.05 * smoothstep(0.0, penumbra, below);
  return mix(lower, min(1.0, upper), smoothstep(2.64, 2.99, p.y));
}

float seatCavity(vec3 p) {
  return smoothstep(0.14, 0.39, -p.z) * gaussianBell(p.x, 0.0, 0.095) * smoothstep(3.02, 3.21, p.y) * (1.0 - smoothstep(3.38, 3.78, p.y));
}

float seatContactAO(vec3 p, vec3 n) {
  float ax = abs(p.x);
  float foldY = 3.01 + 0.72 * (ax - 0.275) * (ax - 0.275) + 0.035 * gaussianBell(ax, 0.0, 0.11);
  float span = smoothstep(0.004, 0.08, ax) * (1.0 - smoothstep(0.44, 0.72, ax));
  float contact = 0.14 * gaussianBell(p.y, foldY - 0.006, 0.05) + 0.045 * gaussianBell(p.y, foldY - 0.032, 0.12);
  return 1.0 - 0.15 * seatCavity(p) - span * contact * smoothstep(0.18, 0.70, -n.z) * (0.58 + 0.42 * smoothstep(-0.1, 0.6, -n.y));
}
`;

const SKIN_LAYERS_GLSL = /* glsl */ `
uniform sampler2D uDermis;
uniform sampler2D uGrain;
uniform float uSkinTiles;
uniform vec2 uSkinOffset;
uniform vec3 uSkinBaseColor;
uniform float uSkinRoughBias;
uniform float uMannequinMode;

struct SkinSample {
  vec3 albedo;
  vec3 normal;
  float roughness;
};

SkinSample sampleSkinUV(vec3 outward, float warmth, float golden, float dryness, float u, float tiles, vec2 offset) {
  float az = u * TAU;
  vec2 coord = vec2(u * tiles, vLocal.y * 1.55) + offset;
  coord += 0.022 * vec2(sin(az * 2.0 + vLocal.y * 2.6), cos(az + vLocal.y * 3.2));
  vec2 wide = vec2(u, vLocal.y * 0.62) + offset * 0.37;

  vec3 field = texture2D(uDermis, coord).rgb;
  vec3 broad = texture2D(uDermis, wide).rgb;

  float blood = (field.r - 0.5) * 0.92 + (broad.r - 0.5) * 0.72 + warmth;
  float pigment = (field.g - 0.5) * 0.64 + (broad.g - 0.5) * 0.38;
  float follicle = max(0.0, 0.535 - field.b);

  vec3 organic = uSkinBaseColor;
  organic += blood * vec3(0.045, -0.072, -0.058);
  organic -= pigment * vec3(0.082, 0.105, 0.095);
  organic += golden * vec3(0.021, 0.011, -0.042) - follicle * vec3(0.18, 0.22, 0.19);

  vec2 grainUv = coord * 3.1 + 0.03 * field.rg;
  vec3 g = texture2D(uGrain, grainUv).rgb;
  vec2 ridge = vec2(
    textureOffset(uDermis, coord, ivec2(1, 0)).b - field.b,
    textureOffset(uDermis, coord, ivec2(0, 1)).b - field.b
  );
  vec2 slope = ((g.rg - 0.5) * 0.45 - ridge * 0.75) * (1.0 - 0.75 * uMannequinMode);

  vec3 tangent = normalize(cross(vec3(0.0, 1.0, 0.0), outward) + vec3(0.00001));
  vec3 bitangent = normalize(cross(outward, tangent));

  vec3 plaster = mix(vec3(0.84, 0.83, 0.80), uSkinBaseColor, 0.25) + (g.b - 0.5) * 0.018;

  SkinSample s;
  s.normal = normalize(outward + slope.x * tangent + slope.y * bitangent);
  s.albedo = mix(organic + (g.b - 0.54) * 0.024, plaster, uMannequinMode);
  s.roughness = clamp(mix(0.47 + dryness + uSkinRoughBias + (field.b - 0.52) * 0.22 + (broad.g - 0.5) * 0.14, 0.78, uMannequinMode), 0.28, 0.88);
  return s;
}

float ggxSkinSpec(vec3 N, vec3 V, vec3 L, float roughness) {
  vec3 H = normalize(V + L);
  float nl = max(dot(N, L), 0.0);
  float nv = max(dot(N, V), 0.025);
  float nh = max(dot(N, H), 0.0);
  float a2 = pow(roughness, 4.0) + 0.017;
  float d = nh * nh * (a2 - 1.0) + 1.0;
  float D = a2 / (3.14159265 * d * d);
  float Vis = 0.5 / max(0.001, nv * sqrt(nl * nl * (1.0 - a2) + a2) + nl * sqrt(nv * nv * (1.0 - a2) + a2));
  float F = 0.031 + 0.969 * pow(1.0 - clamp(dot(V, H), 0.0, 1.0), 5.0);
  return D * Vis * F * nl;
}

vec3 shadeSkin(SkinSample skin, float shadowAmt, float cavity) {
  vec3 N = skin.normal;
  vec3 V = sightDir();
  vec3 L = normalize(vec3(-0.73, 0.52, 0.87));
  vec3 H = normalize(L + V);

  float nl = dot(N, L);
  float direct = clamp((nl + 0.18) / 1.18, 0.0, 1.0);
  float facing = max(0.0, dot(N, V));
  vec3 scatter = vec3(0.031, 0.013, 0.007) * (1.0 - direct) * (1.0 - uMannequinMode);

  vec3 col = skin.albedo * (0.54 + 0.40 * direct * (1.0 - shadowAmt) + 0.06 * facing) + scatter;
  float spec = (0.044 * pow(max(dot(N, H), 0.0), 7.0) + 2.2 * ggxSkinSpec(N, V, L, skin.roughness)) * (1.0 - 0.65 * uMannequinMode);
  col += vec3(1.0, 0.954, 0.905) * spec * (1.0 - shadowAmt);
  col += vec3(0.79, 0.86, 0.95) * 0.78 * ggxSkinSpec(N, V, normalize(vec3(0.76, 0.25, 0.79)), skin.roughness + 0.055) * (1.0 - shadowAmt) * (1.0 - 0.65 * uMannequinMode);
  col += vec3(0.045, 0.048, 0.052) * pow(max(dot(N, rimLightDir()), 0.0), 3.0) * (0.55 + 0.45 * pow(1.0 - facing, 2.0));

  float fill = max(dot(N, normalize(vec3(0.59, 0.62, -0.70))), 0.0);
  col += skin.albedo * 0.21 * fill * fill * smoothstep(2.70, 3.24, vLocal.y) * (1.0 - smoothstep(4.24, 4.60, vLocal.y));

  vec3 backLamp = normalize(vec3(-0.24, 0.86, -0.88));
  float wrap = clamp((dot(N, backLamp) + 0.13) / 1.13, 0.0, 1.0);
  float backSpec = pow(max(dot(N, normalize(backLamp + V)), 0.0), 10.0);
  col += (skin.albedo * 0.19 * wrap + 0.048 * backSpec * wrap * (1.0 - 0.6 * uMannequinMode)) * smoothstep(2.54, 3.05, vLocal.y);

  return col * cavity;
}

vec3 lightTorso(vec3 col, vec3 N) {
  float win = dot(N, normalize(vec3(-0.92, 0.36, 0.60)));
  col *= 0.86 + 0.15 * smoothstep(-0.50, 0.67, win);
  col += vec3(0.065, 0.060, 0.058) * pow(max(0.0, win), 2.0) * (1.0 - 0.55 * uMannequinMode);
  return col + vec3(0.036, 0.040, 0.047) * pow(max(dot(N, rimLightDir()), 0.0), 4.0);
}
`;

export const LEG_SKIN_FRAGMENT =
  SHADER_COMMON +
  SKIN_LAYERS_GLSL +
  /* glsl */ `
uniform sampler2D uYarnDepth;
uniform sampler2D uYarnCoverage;
uniform mat4 uYarnLightMatrix;
uniform float uSide;

float sampleYarnShadowTap(vec2 uv, float depth, float bias) {
  float gap = depth - texture2D(uYarnDepth, uv).r;
  vec2 yarn = texture2D(uYarnCoverage, uv).rg;
  float contact = 1.0 - smoothstep(0.025, 0.105, gap * 8.75);
  return (yarn.x * 0.15 + yarn.y * 0.40) * contact * smoothstep(bias, bias + 0.00025, gap);
}

float computeYarnShadow(vec3 N, vec3 L) {
  vec3 lc = (uYarnLightMatrix * vec4(vLocal, 1.0)).xyz * 0.5 + 0.5;
  if (any(lessThan(lc, vec3(0.0))) || any(greaterThan(lc, vec3(1.0)))) return 0.0;
  float bias = 0.00008 + 0.00016 * (1.0 - max(dot(N, L), 0.0));
  float gap = max(0.0, lc.z - texture2D(uYarnDepth, lc.xy).r);
  float stepSize = clamp(0.80 + gap * 320.0, 0.8, 6.0) / 1024.0;
  float sum = 0.0;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      float w = (i == 0 ? 2.0 : 1.0) * (j == 0 ? 2.0 : 1.0);
      sum += w * sampleYarnShadowTap(lc.xy + vec2(float(i), float(j)) * stepSize, lc.z, bias);
    }
  }
  return sum / 16.0;
}

void main() {
  vec3 N = normalize(vWorldNormal);
  vec3 L = normalize(vec3(-0.73, 0.52, 0.87));
  float angle = (vUv.x - 0.5) * TAU;
  float medial = uSide * sin(angle);
  float kneeY = uSide > 0.0 ? 1.61 : 1.63;
  float dy = vLocal.y - kneeY;
  float front = smoothstep(0.08, 0.83, cos(angle));

  float blushW = 0.67 + 0.09 * smoothstep(-0.12, 0.13, dy);
  float blush = exp(-pow((dy + 0.024 * medial) / 0.21, 2.0) - pow((medial - 0.055) / blushW, 2.0)) * front;
  float innerThigh = smoothstep(-0.10, 0.85, medial) * gaussianBell(vLocal.y, 2.65, 0.61);
  float backKnee = gaussianBell(dy, 0.0, 0.22) * smoothstep(0.05, 0.88, -cos(angle));
  float warmth = 0.84 * blush + 0.20 * innerThigh + 0.14 * backKnee - 0.12 * gaussianBell(vLocal.y, 1.02, 0.39) * front;
  float golden = 0.35 + 0.26 * cos(angle - 0.85) * gaussianBell(vLocal.y, 2.22, 1.13);

  SkinSample skin = sampleSkinUV(N, warmth, golden, 0.02 * front - 0.028 * blush, vUv.x, uSkinTiles, uSkinOffset);

  float hollow = gaussianBell(vLocal.y, kneeY - 0.105, 0.088) * gaussianBell(medial, -0.47, 0.26)
               + 0.72 * gaussianBell(vLocal.y, kneeY - 0.065, 0.104) * gaussianBell(medial, 0.56, 0.23);
  float highThigh = smoothstep(2.72, 3.20, vLocal.y);
  float innerAO = 0.13 * highThigh * smoothstep(0.60, 0.97, medial) * (0.58 + 0.42 * front);

  vec3 col = shadeSkin(skin, computeYarnShadow(N, L), (1.0 - 0.08 * hollow * front) * (1.0 - innerAO));

  if (vLocal.y > 3.48) {
    float pu = 0.5 + atan(vLocal.x, vLocal.z + 0.05) / TAU;
    SkinSample hip = sampleSkinUV(N, 0.04, 0.22, 0.0, pu, 5.0, vec2(0.51, 0.31));
    col = mix(col, lightTorso(shadeSkin(hip, 0.0, 1.0), hip.normal), smoothstep(3.48, 3.82, vLocal.y));
  }

  col *= hemOcclusion(vLocal) * seatContactAO(vLocal, N);
  gl_FragColor = vec4(col, 1.0);
}
`;

export const PELVIS_SKIN_FRAGMENT =
  SHADER_COMMON +
  SKIN_LAYERS_GLSL +
  /* glsl */ `
void main() {
  vec3 N = normalize(vWorldNormal);
  float pu = 0.5 + atan(vLocal.x, vLocal.z + 0.05) / TAU;
  SkinSample skin = sampleSkinUV(N, 0.04, 0.22, 0.0, pu, 5.0, vec2(0.51, 0.31));
  vec3 col = lightTorso(shadeSkin(skin, 0.0, 1.0), skin.normal);
  gl_FragColor = vec4(col * hemOcclusion(vLocal), 1.0);
}
`;

export const ABDOMEN_SKIN_FRAGMENT =
  SHADER_COMMON +
  SKIN_LAYERS_GLSL +
  /* glsl */ `
uniform float uNavelY;
varying float vBeltDist;

void main() {
  vec3 N = normalize(vWorldNormal);
  float angle = (vUv.x - 0.5) * TAU;
  float front = smoothstep(0.20, 0.90, cos(angle));
  float dy = vLocal.y - uNavelY;
  float dx = vLocal.x - 0.08 * dy;

  float hollow = gaussianBell(dx, 0.0, 0.022) * gaussianBell(dy, 0.004, 0.032) * front;
  float lidY = 0.026 - 0.009 * (dx / 0.03) * (dx / 0.03) + 0.07 * dx;
  float innerFold = gaussianBell(dx, 0.001, 0.022) * gaussianBell(dy, lidY - 0.010, 0.0065) * front;

  float warmth = 0.13 * front * gaussianBell(dy, 0.005, 0.27) + 0.25 * hollow - 0.14 * (1.0 - front);
  float golden = 0.15 + 0.30 * abs(sin(angle)) + 0.16 * gaussianBell(dy, -0.115, 0.12);

  SkinSample skin = sampleSkinUV(N, warmth, golden, -0.015, vUv.x, uSkinTiles, uSkinOffset);
  skin.albedo -= vec3(0.034, 0.055, 0.048) * hollow * (1.0 - 0.7 * uMannequinMode);

  vec3 col = shadeSkin(skin, 0.0, 1.0 - 0.26 * hollow - 0.18 * innerFold);
  float underCloth = mix(hemOcclusion(vLocal), 1.0, smoothstep(-0.072, -0.008, vBeltDist));
  gl_FragColor = vec4(lightTorso(col, skin.normal) * underCloth, 1.0);
}
`;

export const OPEN_WEAVE_GLSL = /* glsl */ `
uniform float uPatterned;
uniform float uDenier;
uniform sampler2D uYarnTile;
uniform vec2 uYarnRepeat;
varying vec3 vRiseChart;

float fiberRetention(float ext) {
  return 1.0 / (1.0 + 2.65 * clamp(ext, 0.0, 5.0));
}

float openCoverage(vec2 uv) {
  float thread = texture2D(uYarnTile, uv * uYarnRepeat).r;
  if (vRiseChart.z > 0.0) {
    thread = mix(thread, texture2D(uYarnTile, vRiseChart.xy * uYarnRepeat).r, vRiseChart.z);
  }
  return clamp(thread * (0.86 + 0.006 * uDenier), 0.0, 1.0);
}
`;

export const STOCKING_FRAGMENT =
  SHADER_COMMON +
  OPEN_WEAVE_GLSL +
  /* glsl */ `
uniform float uIvory;
uniform float uSilkPhase;
uniform sampler2D uIntegrity;
uniform vec3 uStockingTint;
uniform float uStockingTintMix;
uniform float uCustomColorMode;
uniform sampler2D uCustomGraphic;
uniform float uCustomGraphicMix;
uniform vec2 uCustomGraphicRepeat;

varying float vStretch;
varying vec3 vYarnAxis;

float stripReflection(vec3 L, vec3 V, vec3 N, vec3 wale, vec3 course, float wWidth, float wLength) {
  vec3 H = normalize(L + V);
  vec2 slope = vec2(dot(H, course) / wWidth, dot(H, wale) / wLength);
  return exp(-dot(slope, slope)) * smoothstep(-0.15, 0.30, dot(N, L)) * smoothstep(0.16, 0.70, dot(N, H));
}

vec4 knitMicro(vec2 uv) {
  vec2 yarn = uv * vec2(240.0, 650.0);
  float knit = filteredCos(yarn.y + 0.24 * cos(TAU * yarn.x)) * 0.55 + filteredCos(2.0 * yarn.x + abs(fract(yarn.y) - 0.5)) * 0.45;
  vec2 fw = fwidth(yarn);
  float resolved = 1.0 - smoothstep(0.19, 0.58, max(fw.x, fw.y));
  float course = fract(yarn.y);
  float needle = abs(fract(yarn.x + 0.5) - 0.5);
  float path = 0.09 + 0.27 * sin(3.14159265 * course);
  float filament = exp(-pow((needle - path) / 0.09, 2.0));
  float slub = (valueNoise(vec2(uv.x * 47.0, uv.y * 1140.0)) - 0.5) * exp(-fwidth(uv.y) * 400.0);
  return vec4(knit, resolved * (filament - 0.30), slub, filteredCos(uv.x * 156.0 + 0.10 * sin(TAU * uv.y * 12.0)));
}

void main() {
  vec3 N = normalize(vWorldNormal);
  vec3 V = sightDir();
  float facing = abs(dot(N, V));

  vec3 damage = texture2D(uIntegrity, vUv).rgb;
  float intact = damage.r;
  if (intact < 0.015) discard;

  vec2 texel = vec2(1.0 / 1024.0, 1.0 / 1536.0);
  float cutL = 1.0 - smoothstep(0.045, 0.48, texture2D(uIntegrity, vUv - vec2(2.4 * texel.x, 0.0)).g);
  float cutR = 1.0 - smoothstep(0.045, 0.48, texture2D(uIntegrity, vUv + vec2(2.4 * texel.x, 0.0)).g);
  float cutD = 1.0 - smoothstep(0.045, 0.48, texture2D(uIntegrity, vUv - vec2(0.0, 2.4 * texel.y)).g);
  float cutU = 1.0 - smoothstep(0.045, 0.48, texture2D(uIntegrity, vUv + vec2(0.0, 2.4 * texel.y)).g);
  float lip = max(max(cutL, cutR), max(cutU, cutD)) * smoothstep(0.18, 0.70, damage.g);

  vec4 detail = knitMicro(vUv);
  if (vRiseChart.z > 0.0) detail = mix(detail, knitMicro(vRiseChart.xy), vRiseChart.z);
  float knit = detail.x;
  float loops = detail.y;
  float slub = detail.z;
  float wale = detail.w;

  float baseDensity = 0.245 + 0.0060 * uDenier;
  float density = 1.0 - pow(1.0 - baseDensity, 1.0 / max(0.20, pow(facing, 0.71)));
  float pull = clamp(vStretch, 0.0, 5.0);
  float retained = fiberRetention(pull);
  density += 0.039 * knit + 0.082 * slub + 0.114 * loops;
  density = mix(density, 0.93, lip * (0.50 + 0.13 * knit));

  vec3 defaultDye = mix(vec3(0.092, 0.091, 0.098), vec3(0.94, 0.925, 0.892), uIvory);
  vec3 dye = mix(defaultDye, uStockingTint, uStockingTintMix);

  vec3 Nl = faceforward(N, -V, N);
  vec3 dpdx = dFdx(vWorldPos);
  vec3 dpdy = dFdy(vWorldPos);
  vec2 du = dFdx(vUv);
  vec2 dv = dFdy(vUv);
  vec3 tangent = (du.x * dpdy - dv.x * dpdx) * sign(du.x * dv.y - du.y * dv.x);
  tangent -= Nl * dot(tangent, Nl);
  vec3 W = tangent / max(length(tangent), 1e-12);

  vec3 restAxis = vYarnAxis - Nl * dot(vYarnAxis, Nl);
  float relaxed = smoothstep(2.85, 3.12, vLocal.y) * (1.0 - smoothstep(0.03, 0.30, vStretch));
  if (length(restAxis) > 0.1) {
    W = normalize(mix(W, normalize(restAxis) * (dot(restAxis, W) < 0.0 ? -1.0 : 1.0), relaxed));
  }
  vec3 T = cross(W, Nl);

  vec3 softbox = normalize(mix(vec3(-0.57 + 0.28 * sin(uSilkPhase), 0.44, 0.96), keyLightDir(), uInspectionLight));
  vec3 rimBox = normalize(vec3(0.92, 0.24, -0.58));
  float soft = stripReflection(softbox, V, Nl, W, T, 0.48, 0.86);
  float silk = stripReflection(softbox, V, Nl, W, T, 0.215, 0.72);
  float rim = stripReflection(rimBox, V, Nl, W, T, 0.24, 0.76);
  float grazing = pow(1.0 - facing, 2.3);

  vec3 col = dye * (0.75 + 0.25 * max(dot(Nl, keyLightDir()), 0.0));
  col += mix(vec3(0.105, 0.10, 0.115), vec3(0.074, 0.07, 0.068), uIvory) * grazing;
  col += vec3(0.053, 0.086, 0.106) * pow(max(dot(Nl, rimLightDir()), 0.0), 3.6);

  vec3 B = cross(Nl, T);
  float litLip = (cutR - cutL) * dot(T, keyLightDir()) + (cutU - cutD) * dot(B, keyLightDir());
  col += vec3(0.074, 0.070, 0.067) * lip * clamp(litLip, -0.46, 1.0);
  col += 0.058 * loops + knit * 0.044 + slub * 0.062 + min(pull, 1.0) * vec3(0.050, 0.056, 0.055) * wale;
  col += vec3(0.023, 0.023, 0.026) * pow(1.0 - facing, 3.6);
  col += vec3(0.032, 0.049, 0.050) * min(pull, 1.4);

  if (uPatterned > 0.5) {
    float yarnCover = openCoverage(vUv);
    vec3 across = cross(dFdy(vWorldPos), Nl);
    vec3 along = cross(Nl, dFdx(vWorldPos));
    float area = dot(dFdx(vWorldPos), across);
    vec3 slope = (across * dFdx(yarnCover) + along * dFdy(yarnCover)) * sign(area) / max(abs(area), 1e-10);
    slope *= 0.0014 / max(1.0, length(slope) * 0.0035);
    vec3 fiberN = normalize(Nl - slope);
    float fill = mix(0.013, 0.034, uIvory) + 0.008 * uDenier / 60.0;
    density = mix(fill, 0.97, yarnCover);
    density = mix(density, max(density, 0.70), lip * 0.48);
    vec3 patDye = mix(mix(vec3(0.080, 0.076, 0.085), vec3(0.942, 0.925, 0.902), uIvory), uStockingTint, uStockingTintMix);
    if (uCustomColorMode > 0.5) {
      vec3 customRgb = texture2D(uYarnTile, vUv * uYarnRepeat).rgb;
      if (vRiseChart.z > 0.0) customRgb = mix(customRgb, texture2D(uYarnTile, vRiseChart.xy * uYarnRepeat).rgb, vRiseChart.z);
      patDye = customRgb;
      density = mix(baseDensity, 0.94, 0.72);
    }
    col = patDye * (0.65 + 0.34 * max(dot(fiberN, keyLightDir()), 0.0));
    col += 0.032 * grazing + 0.032 * loops + 0.025 * knit;
  }

  // Optional full-color custom graphic / tattoo / print overlay on stockings
  if (uCustomGraphicMix > 0.01) {
    vec2 gUv = vUv * uCustomGraphicRepeat;
    vec4 gTex = texture2D(uCustomGraphic, gUv);
    float gAmt = gTex.a * uCustomGraphicMix;
    vec3 gLit = gTex.rgb * (0.72 + 0.28 * max(dot(Nl, keyLightDir()), 0.0));
    col = mix(col, gLit, gAmt);
    density = mix(density, max(density, 0.86), gAmt * 0.65);
  }

  float rib = filteredCos(vUv.x * 188.0 + 0.13 * cos(TAU * vUv.y * 82.0));
  if (vRiseChart.z > 0.0) {
    rib = mix(rib, filteredCos(vRiseChart.x * 188.0 + 0.13 * cos(TAU * vRiseChart.y * 82.0)), vRiseChart.z);
  }
  float stretchedKnit = mix(0.53 * knit + 0.47 * rib, rib, 0.55 * smoothstep(0.65, 1.8, pull));
  float thinSheet = 1.0 - pow(1.0 - clamp(density, 0.001, 0.992), retained);
  float thinPattern = density * mix(retained, sqrt(retained), 0.40);
  density = mix(thinSheet, thinPattern, uPatterned * (1.0 - uCustomColorMode));
  density += 0.094 * stretchedKnit * (1.0 - retained) * sqrt(retained) * (1.0 - uPatterned);
  col += 0.090 * stretchedKnit * (1.0 - retained);

  float glints = clamp(1.0 + 0.40 * knit + 0.85 * loops + 0.34 * slub, 0.52, 1.55);
  float fray = (1.0 - damage.b) * intact;
  float gloss = mix(1.0, 0.48, uIvory) * (1.0 - 0.26 * uPatterned);
  col += gloss * ((1.0 - 0.48 * smoothstep(2.77, 3.26, vLocal.y) * smoothstep(0.18, 0.80, N.z))
       * (vec3(0.213, 0.201, 0.207) * soft + vec3(0.154, 0.147, 0.148) * silk) * glints
       + vec3(0.10, 0.26, 0.29) * rim);
  col += fray * (vec3(0.072, 0.069, 0.071) + vec3(0.24, 0.22, 0.21) * (soft + rim + 0.40 * grazing) * glints);
  col *= hemOcclusion(vLocal) * seatContactAO(vLocal, N);

  gl_FragColor = vec4(col, clamp(density * intact, 0.0, 0.98));
}
`;

export const SHADOW_CASTER_VERTEX = /* glsl */ `
attribute float stretch;
attribute vec3 riseWeave;
varying float vExt;
varying vec3 vRiseChart;
varying vec2 vYarnUv;
void main() {
  vExt = stretch;
  vRiseChart = riseWeave;
  vYarnUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const SHADOW_CASTER_FRAGMENT =
  OPEN_WEAVE_GLSL +
  /* glsl */ `
uniform sampler2D uCoverage;
varying float vExt;
varying vec2 vYarnUv;

void main() {
  float a = texture2D(uCoverage, vYarnUv).r;
  if (a < 0.018) discard;
  vec2 stepUv = vec2(5.0 / 1024.0, 5.0 / 1536.0);
  float nb = min(
    min(texture2D(uCoverage, vYarnUv + vec2(stepUv.x, 0.0)).g, texture2D(uCoverage, vYarnUv - vec2(stepUv.x, 0.0)).g),
    min(texture2D(uCoverage, vYarnUv + vec2(0.0, stepUv.y)).g, texture2D(uCoverage, vYarnUv - vec2(0.0, stepUv.y)).g)
  );
  float frayed = a * (1.0 - smoothstep(0.06, 0.76, nb));
  float retained = fiberRetention(vExt);
  float fiber = uPatterned > 0.5 ? openCoverage(vYarnUv) : 1.0;
  gl_FragColor = vec4(vec2(a * fiber, frayed * mix(fiber, 1.0, 0.24)) * mix(retained, sqrt(retained), uPatterned * 0.40), 0.0, 1.0);
}
`;

export const BRIEFS_FRAGMENT =
  SHADER_COMMON +
  /* glsl */ `
void main() {
  vec3 N = normalize(vWorldNormal);
  vec3 V = sightDir();
  if (dot(N, V) < 0.0) N = -N;

  float az = atan(vLocal.x, vLocal.z + 0.052) / TAU;
  vec2 yarn = vec2(az * 680.0, vLocal.y * 290.0);
  float wale = filteredCos(yarn.x + 0.19 * cos(TAU * yarn.y));
  float course = filteredCos(yarn.y + 0.23 * cos(TAU * yarn.x));
  float fiber = 0.60 * wale + 0.40 * course;

  vec2 tex = vec2(az * 146.0, vLocal.y * 46.0);
  float marl = 0.55 * (valueNoise(tex * vec2(2.0, 4.0)) - 0.5) + 0.45 * (valueNoise(tex * vec2(1.5, 11.0)) - 0.5);

  vec3 T = normalize(vec3(N.z, 0.0, -N.x) + vec3(0.0001));
  vec3 B = normalize(cross(N, T));
  N = normalize(N + 0.045 * wale * T + 0.028 * course * B);

  float binding = 1.0 - smoothstep(0.010, 0.019, vUv.y);
  float stitch = gaussianBell(vUv.y, 0.0125, 0.0017) * (0.5 + 0.5 * filteredCos(az * 380.0 + vLocal.y * 205.0));

  vec3 dye = vec3(0.795, 0.680, 0.818) * (0.98 + 0.038 * marl + 0.021 * fiber - 0.03 * binding);
  dye += binding * vec3(0.013, 0.010, 0.022);

  vec3 K = normalize(vec3(-0.81, 0.70, 0.65));
  vec3 S = normalize(vec3(0.67, 0.58, -0.84));
  float key = smoothstep(-0.35, 0.90, dot(N, K));
  float fill = smoothstep(-0.18, 0.94, dot(N, S));

  vec3 col = dye * (0.47 + 0.54 * key + 0.34 * fill);
  float nv = clamp(dot(N, V), 0.0, 1.0);
  float silk = 0.60 * pow(max(dot(N, normalize(K + V)), 0.0), 18.0) + 0.35 * pow(max(dot(N, normalize(S + V)), 0.0), 13.0);
  col += vec3(0.115, 0.112, 0.108) * silk + 0.032 * pow(1.0 - nv, 2.5) * (0.28 + 0.72 * max(key, fill));
  col += (0.023 * fiber + 0.017 * marl) * (0.55 + 0.45 * key) + 0.032 * stitch;

  float enclosure = gaussianBell(vLocal.x, 0.0, 0.16) * (1.0 - smoothstep(3.12, 3.46, vLocal.y));
  col *= 1.0 - 0.24 * enclosure * (0.33 + 0.67 * smoothstep(-0.2, 0.87, -N.y));
  col *= 1.0 - 0.30 * seatCavity(vLocal);

  gl_FragColor = vec4(col * hemOcclusion(vLocal), 1.0);
}
`;

const SKIRT_FABRIC_GLSL = /* glsl */ `
uniform float uSkirtStyle;
uniform sampler2D uTartanTile;
uniform sampler2D uWoolTile;
uniform sampler2D uSkirtCustomMap;
uniform float uUseSkirtCustomMap;
uniform vec2 uSkirtCustomRepeat;
uniform vec3 uSkirtTint;
uniform float uSkirtTintMix;

vec3 pickSkirtDye(vec2 uv, vec3 fallback) {
  if (uUseSkirtCustomMap > 0.5) {
    vec3 customCol = texture2D(uSkirtCustomMap, uv * (uSkirtCustomRepeat / vec2(12.0, 3.3))).rgb;
    return mix(customCol, customCol * uSkirtTint * 1.4, uSkirtTintMix * 0.45);
  }
  vec3 c = fallback;
  if (uSkirtStyle > 2.5) c = vec3(0.858, 0.852, 0.834);
  else if (uSkirtStyle >= 0.5) c = texture2D(uTartanTile, uv).rgb;
  return mix(c, uSkirtTint, uSkirtTintMix);
}

vec2 woolPileUV(vec2 chart) {
  return chart * vec2(14.0, 2.6) + 0.056 * vec2(sin(TAU * (chart.x * 3.0 + chart.y * 0.71)), cos(TAU * (chart.x * 4.0 - chart.y * 0.67)));
}

vec3 shadeFlannel(vec3 dye, vec2 chart, vec3 N, float pile, float ao) {
  vec2 uv = woolPileUV(chart);
  vec3 fibres = texture2D(uWoolTile, uv).rgb;
  vec2 slope = vec2(
    textureOffset(uWoolTile, uv, ivec2(1, 0)).g,
    textureOffset(uWoolTile, uv, ivec2(0, 1)).g
  ) - fibres.gg;

  vec3 across = normalize(cross(vec3(0.0, 1.0, 0.0), N) + vec3(0.00001));
  vec3 along = normalize(cross(N, across));
  N = normalize(N - pile * 0.46 * (slope.x * across + slope.y * along));

  float loft = texture2D(uWoolTile, uv * vec2(0.5, 0.53) + vec2(0.37, 0.21)).r - 0.45;
  float marl = (fibres.r - 0.45) * 1.55 + loft * 0.65;
  float az = TAU * chart.x;
  float tufts = valueNoise(vec2(cos(az) * 32.0 + sin(az) * 8.0, sin(az) * 30.0 + chart.y * 22.0)) - 0.5;

  float lambert = dot(N, keyLightDir());
  float facing = abs(dot(N, sightDir()));
  float light = 0.48 + 0.49 * max((lambert + 0.18) / 1.18, 0.0) + 0.11 * max(dot(N, normalize(vec3(0.71, 0.48, 0.42))), 0.0);
  float grazing = pow(1.0 - clamp(facing, 0.0, 1.0), 2.0) * (0.27 + 0.73 * max(lambert, 0.0));

  float pale = smoothstep(0.18, 0.80, dot(dye, vec3(0.24, 0.63, 0.13)));
  vec3 wool = dye * (1.0 + pile * (marl * mix(0.68, 0.22, pale) + tufts * mix(0.13, 0.045, pale)));
  wool += vec3(0.062, 0.060, 0.056) * pile * (marl + 0.80 * fibres.b) * (1.0 - 0.65 * pale);

  return (wool * light + pile * grazing * (0.64 + dye * 0.35) * (0.050 + 0.13 * fibres.b + 0.032 * tufts)) * ao;
}
`;

export const SKIRT_FRAGMENT =
  SHADER_COMMON +
  SKIRT_FABRIC_GLSL +
  /* glsl */ `
void main() {
  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;

  float d = vUv.y * 1.36;
  float p = fract(vUv.x * 18.0);
  float w = fwidth(d) * 0.8;
  float ribbon = (smoothstep(0.034 - w, 0.034 + w, d) - smoothstep(0.058 - w, 0.058 + w, d))
               + (smoothstep(0.078 - w, 0.078 + w, d) - smoothstep(0.111 - w, 0.111 + w, d));
  float selvage = gaussianBell(d, 0.012, 0.004) + gaussianBell(d, 0.119, 0.0025);
  float groove = gaussianBell(p, 0.27, 0.128) + 0.24 * gaussianBell(p, 0.43, 0.14);
  float ao = 1.0 - 0.36 * groove * (1.0 - smoothstep(0.78, 1.0, vUv.y));

  vec3 base = mix(vec3(0.163, 0.170, 0.189), vec3(0.75, 0.735, 0.700), ribbon);
  base = pickSkirtDye(vUv * vec2(12.0, 3.3), base);

  float trim = (uSkirtStyle < 0.5 && uUseSkirtCustomMap < 0.5 && uSkirtTintMix < 0.5) ? ribbon : 0.0;
  vec3 col = shadeFlannel(base, vUv, N, (1.0 - 0.40 * trim) * (1.0 - 0.24 * groove), ao);

  if (trim > 0.001) {
    float edge = gaussianBell(d, 0.034, 0.003) + gaussianBell(d, 0.079, 0.003);
    col += 0.019 * edge;
    col *= 1.0 - 0.09 * (gaussianBell(d, 0.060, 0.0035) + gaussianBell(d, 0.114, 0.0035));
  }
  col += selvage * (0.021 + 0.013 * filteredCos(vUv.x * 460.0));
  col *= 1.0 - 0.075 * gaussianBell(d, 0.018, 0.0055);
  gl_FragColor = vec4(col, 1.0);
}
`;

export const PILE_FRAGMENT =
  SHADER_COMMON +
  SKIRT_FABRIC_GLSL +
  /* glsl */ `
void main() {
  vec2 uv = woolPileUV(vUv);
  vec3 fibre = texture2D(uWoolTile, uv).rgb;
  float width = max(fwidth(uv.x), fwidth(uv.y)) * 512.0;
  float edge = 1.0 - abs(dot(normalize(vWorldNormal), sightDir()));
  float alpha = smoothstep(0.10, 0.72, fibre.b) * (0.23 + 0.65 * edge * edge) * (1.0 - smoothstep(2.0, 5.5, width));
  if (alpha < 0.015) discard;

  float d = vUv.y * 1.36;
  float ribbon = step(0.034, d) * (1.0 - step(0.058, d)) + step(0.078, d) * (1.0 - step(0.111, d));
  vec3 dye = pickSkirtDye(vUv * vec2(12.0, 3.3), mix(vec3(0.163, 0.170, 0.189), vec3(0.75, 0.735, 0.70), ribbon));
  float diff = 0.62 + 0.34 * max(dot(normalize(vWorldNormal), keyLightDir()), 0.0);
  gl_FragColor = vec4(dye * diff + vec3(0.070, 0.068, 0.064) * (0.35 + fibre.r), alpha);
}
`;

export const HEM_LINING_FRAGMENT =
  SHADER_COMMON +
  SKIRT_FABRIC_GLSL +
  /* glsl */ `
void main() {
  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 dye = pickSkirtDye(vUv * vec2(12.0, 3.3), vec3(0.148, 0.156, 0.182));
  float stitch = gaussianBell(vUv.y, 0.056, 0.0023) * (0.63 + 0.37 * filteredCos(vUv.x * 340.0));
  float turn = 1.0 - smoothstep(0.008, 0.074, vUv.y);
  vec3 col = shadeFlannel(dye, vUv, N, 0.55, 0.78 + 0.13 * turn) + 0.022 * stitch;
  gl_FragColor = vec4(col, 1.0);
}
`;

export const WAISTBAND_FRAGMENT =
  SHADER_COMMON +
  SKIRT_FABRIC_GLSL +
  /* glsl */ `
void main() {
  float y = min(1.0, vUv.y * 16.0 / 13.0);
  float stitch = gaussianBell(y, 0.09, 0.013) + 0.58 * gaussianBell(y, 0.92, 0.014);
  vec3 N = normalize(vWorldNormal);
  vec3 dye = pickSkirtDye(vec2(vUv.x * 12.0, 3.3 + y * 0.38), vec3(0.140, 0.146, 0.163));
  vec3 cloth = shadeFlannel(dye, vec2(vUv.x, 1.0 + y * 0.15), N, 0.69, 1.0);
  cloth += 0.018 * stitch * (0.65 + 0.35 * filteredCos(vUv.x * 420.0));
  cloth *= 1.0 - 0.18 * smoothstep(14.0 / 16.0, 1.0, vUv.y);
  gl_FragColor = vec4(cloth, 1.0);
}
`;
