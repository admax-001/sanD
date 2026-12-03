import * as THREE from 'three';

const STORAGE_KEY = 'filamentLab.aiConfig.v1';

export const PROVIDER_PRESETS = {
  offline: {
    label: '离线智能解析（免 Key）',
    protocol: 'offline',
    endpoint: '',
    model: 'local-heuristic',
  },
  openai: {
    label: 'OpenAI (GPT-4o)',
    protocol: 'openai',
    endpoint: 'https://api.openai.com/v1/chat/completions',
    model: 'gpt-4o-mini',
  },
  gemini: {
    label: 'Google Gemini',
    protocol: 'gemini',
    endpoint: 'https://generativelanguage.googleapis.com/v1beta',
    model: 'gemini-2.5-flash',
  },
  deepseek: {
    label: 'DeepSeek',
    protocol: 'openai',
    endpoint: 'https://api.deepseek.com/v1/chat/completions',
    model: 'deepseek-chat',
  },
  openrouter: {
    label: 'OpenRouter',
    protocol: 'openai',
    endpoint: 'https://openrouter.ai/api/v1/chat/completions',
    model: 'google/gemini-2.5-flash',
  },
  ollama: {
    label: '本地 Ollama',
    protocol: 'openai',
    endpoint: 'http://127.0.0.1:11434/v1/chat/completions',
    model: 'qwen2.5:7b',
  },
};

export function loadAIConfig() {
  const fallback = {
    preset: 'offline',
    protocol: 'offline',
    endpoint: '',
    apiKey: '',
    model: 'local-heuristic',
  };
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return fallback;
    return { ...fallback, ...JSON.parse(raw) };
  } catch {
    return fallback;
  }
}

export function saveAIConfig(cfg) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg));
  } catch {
    // ignore
  }
}

/** Strict sanitizer for AI-generated SVG before rasterizing to an offscreen canvas */
export function sanitizeSvg(rawSvg) {
  const match = rawSvg.match(/<svg[\s\S]*?<\/svg>/i);
  if (!match) return null;
  let svg = match[0];
  svg = svg
    .replace(/<script[\s\S]*?<\/script>/gi, '')
    .replace(/<foreignObject[\s\S]*?<\/foreignObject>/gi, '')
    .replace(/\son\w+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    .replace(/(?:xlink:)?href\s*=\s*(?:"(?:javascript:|https?:|\/\/)[^"]*"|'(?:javascript:|https?:|\/\/)[^']*')/gi, '')
    .replace(/url\(\s*['"]?(?:https?:|\/\/|javascript:)[^)]*\)/gi, 'none');
  if (!/xmlns=/.test(svg)) {
    svg = svg.replace('<svg', '<svg xmlns="http://www.w3.org/2000/svg"');
  }
  return svg;
}

/** Rasterizes sanitized SVG markup into a seamless THREE.CanvasTexture */
export function svgToTexture(rawSvg, renderer, size = 512) {
  return new Promise((resolve, reject) => {
    const clean = sanitizeSvg(rawSvg);
    if (!clean) {
      reject(new Error('未检测到有效的 SVG 矢量代码'));
      return;
    }
    const blob = new Blob([clean], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = size;
      canvas.height = size;
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, size, size);
      ctx.drawImage(img, 0, 0, size, size);
      URL.revokeObjectURL(url);
      const tex = new THREE.CanvasTexture(canvas);
      tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
      tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.needsUpdate = true;
      resolve({ texture: tex, canvas, svg: clean });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('SVG 渲染失败'));
    };
    img.src = url;
  });
}

function extractJsonObject(text) {
  const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1] : text;
  const start = candidate.indexOf('{');
  const end = candidate.lastIndexOf('}');
  if (start === -1 || end === -1 || end <= start) {
    throw new Error('模型未返回有效的 JSON 格式');
  }
  return JSON.parse(candidate.slice(start, end + 1));
}

async function callModel({ config, systemPrompt, userPrompt, imageDataUrl = null, maxTokens = 1400 }) {
  if (config.protocol === 'gemini') {
    if (!config.apiKey) throw new Error('请先填写 Gemini API Key，或切换为离线智能模式');
    const base = (config.endpoint || PROVIDER_PRESETS.gemini.endpoint).replace(/\/$/, '');
    const model = config.model || 'gemini-2.5-flash';
    const url = `${base}/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(config.apiKey)}`;
    const parts = [{ text: `${systemPrompt}\n\n用户需求：${userPrompt}` }];
    if (imageDataUrl) {
      const m = imageDataUrl.match(/^data:([^;]+);base64,(.+)$/);
      if (m) {
        parts.push({ inline_data: { mime_type: m[1], data: m[2] } });
      }
    }
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ role: 'user', parts }],
        generationConfig: { temperature: 0.7, maxOutputTokens: maxTokens },
      }),
    });
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`Gemini API 错误 (${res.status}): ${errText.slice(0, 180)}`);
    }
    const data = await res.json();
    const out = data?.candidates?.[0]?.content?.parts?.map((p) => p.text || '').join('') || '';
    if (!out) throw new Error('Gemini 未返回文本内容');
    return out;
  }

  // OpenAI-compatible Chat Completions (OpenAI / DeepSeek / OpenRouter / Ollama / etc.)
  const endpoint = (config.endpoint || PROVIDER_PRESETS.openai.endpoint).trim();
  if (!endpoint) throw new Error('请填写有效的 API Endpoint');
  const headers = { 'Content-Type': 'application/json' };
  if (config.apiKey) headers.Authorization = `Bearer ${config.apiKey.trim()}`;

  const userContent = imageDataUrl
    ? [
        { type: 'text', text: userPrompt },
        { type: 'image_url', image_url: { url: imageDataUrl } },
      ]
    : userPrompt;

  const res = await fetch(endpoint, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      model: config.model || 'gpt-4o-mini',
      temperature: 0.7,
      max_tokens: maxTokens,
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userContent },
      ],
    }),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`API 错误 (${res.status}): ${errText.slice(0, 180)}`);
  }
  const data = await res.json();
  const out = data?.choices?.[0]?.message?.content || '';
  if (!out) throw new Error('模型未返回内容');
  return out;
}

/** Local zero-key heuristic interpreter so AI Studio works immediately offline */
function offlineInterpretLook(prompt) {
  const p = prompt.toLowerCase();
  const pickColor = (pairs, fallback) => {
    for (const [kw, hex] of pairs) {
      if (p.includes(kw)) return hex;
    }
    return fallback;
  };

  const stockingStyle = p.includes('蕾丝') || p.includes('lace') || p.includes('花') ? 3
    : p.includes('网格') || p.includes('渔网') || p.includes('fishnet') || p.includes('网袜') ? 2
    : p.includes('白') || p.includes('奶') || p.includes('ivory') || p.includes('white') ? 1
    : 0;

  const skirtStyle = p.includes('红') && (p.includes('格') || p.includes('tartan') || p.includes('苏格兰')) ? 2
    : p.includes('蓝') && (p.includes('格') || p.includes('tartan')) ? 1
    : p.includes('白裙') || p.includes('奶白') || p.includes('浅色裙') || p.includes('white skirt') ? 3
    : p.includes('格纹') || p.includes('格子') || p.includes('plaid') ? 1
    : 0;

  const stockingTint = pickColor(
    [
      ['酒红', '#5d1826'],
      ['勃艮第', '#551725'],
      ['咖啡', '#4a3126'],
      ['焦糖', '#6d4430'],
      ['可可', '#51372b'],
      ['灰', '#585c66'],
      ['炭灰', '#3a3d45'],
      ['深蓝', '#1c2944'],
      ['藏青', '#1d2740'],
      ['墨绿', '#1b3a30'],
      ['紫', '#3c254d'],
      ['粉', '#d9a4b0'],
      ['肉色', '#d2a288'],
      ['肤色', '#d2a288'],
    ],
    null
  );

  const skirtTint = pickColor(
    [
      ['酒红裙', '#681f2c'],
      ['卡其', '#a68d70'],
      ['驼色', '#b08f6c'],
      ['米色', '#d8cdb8'],
      ['燕麦', '#d5cbb9'],
      ['抹茶', '#6c7e62'],
      ['墨绿裙', '#274337'],
      ['藏青裙', '#22314a'],
      ['牛仔', '#466484'],
      ['粉裙', '#cfa0ab'],
      ['樱花', '#dbb2bc'],
      ['紫裙', '#5e4a73'],
      ['灰裙', '#707782'],
    ],
    null
  );

  const denierMatch = p.match(/(\d{1,2})\s*d\b/i);
  const denier = denierMatch ? Math.max(8, Math.min(60, parseInt(denierMatch[1], 10))) : p.includes('厚') ? 45 : p.includes('超薄') || p.includes('薄') ? 12 : 20;

  let characterPreset = 'classic';
  if (p.includes('运动') || p.includes('小麦') || p.includes('健美') || p.includes('athletic')) characterPreset = 'athletic';
  else if (p.includes('丰满') || p.includes('丰腴') || p.includes('圆润') || p.includes('curvy')) characterPreset = 'curvy';
  else if (p.includes('高挑') || p.includes('修长') || p.includes('模特') || p.includes('tall')) characterPreset = 'tall';
  else if (p.includes('人台') || p.includes('雕塑') || p.includes('石膏') || p.includes('mannequin')) characterPreset = 'mannequin';

  const backdrop = p.includes('霓虹') || p.includes('赛博') || p.includes('夜')
    ? ['#34254a', '#161124']
    : p.includes('暖') || p.includes('日落') || p.includes('复古') || p.includes('法式')
      ? ['#917b6d', '#342623']
      : p.includes('樱花') || p.includes('粉') || p.includes('柔')
        ? ['#8c7a86', '#332934']
        : p.includes('浅') || p.includes('极简') || p.includes('白')
          ? ['#9ba8ab', '#46565c']
          : ['#7a939a', '#1b2e38'];

  const sideLight = p.includes('侧光') || p.includes('戏剧') || p.includes('赛博') || p.includes('逆光');
  const stillAir = p.includes('无风') || p.includes('静止');

  return {
    summary: `已根据描述「${prompt.slice(0, 32)}」应用离线造型方案（配置 API Key 可解锁大模型深度创意与视觉识图）。`,
    characterPreset,
    stockingStyle,
    stockingTint,
    denier,
    elastic: p.includes('紧') ? 48 : p.includes('高弹') ? 85 : 65,
    skirtStyle,
    skirtTint,
    sideLight,
    stillAir,
    backdropInner: backdrop[0],
    backdropOuter: backdrop[1],
  };
}

function offlineGenerateSvg(prompt, target) {
  const p = prompt.toLowerCase();
  if (target === 'stocking') {
    if (p.includes('星') || p.includes('月') || p.includes('star') || p.includes('moon')) {
      return {
        summary: '已生成「星月暗纹提花」无缝矢量丝袜贴图（离线生成器）',
        repeat: [6, 12],
        colorMode: false,
        svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
          <rect width="256" height="256" fill="#060606"/>
          <g stroke="#666" stroke-width="1.2" opacity="0.55">
            <path d="M0 0L256 256M256 0L0 256M128 0L256 128M0 128L128 256M128 0L0 128M256 128L128 256"/>
          </g>
          <g fill="#f2f2f2">
            <path d="M64 38 A22 22 0 1 0 64 82 A16 16 0 1 1 64 38Z"/>
            <path d="M192 166 A22 22 0 1 0 192 210 A16 16 0 1 1 192 166Z"/>
            <polygon points="190,42 195,58 212,62 195,66 190,82 185,66 168,62 185,58"/>
            <polygon points="64,168 69,184 86,188 69,192 64,208 59,192 42,188 59,184"/>
            <circle cx="128" cy="128" r="5"/>
            <circle cx="30" cy="128" r="3"/>
            <circle cx="226" cy="128" r="3"/>
            <circle cx="128" cy="30" r="3"/>
            <circle cx="128" cy="226" r="3"/>
          </g>
        </svg>`,
      };
    }
    if (p.includes('心') || p.includes('爱') || p.includes('heart')) {
      return {
        summary: '已生成「爱心网眼提花」无缝矢量丝袜贴图（离线生成器）',
        repeat: [10, 18],
        colorMode: false,
        svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
          <rect width="256" height="256" fill="#040404"/>
          <g stroke="#8e8e8e" stroke-width="2.5" fill="none">
            <path d="M0 128L128 0L256 128L128 256Z"/>
            <path d="M0 0L256 256M256 0L0 256" opacity="0.45"/>
          </g>
          <path d="M128 158 C128 158 92 134 92 111 C92 97 104 89 116 95 C122 98 126 104 128 109 C130 104 134 98 140 95 C152 89 164 97 164 111 C164 134 128 158 128 158 Z" fill="#f3f3f3"/>
        </svg>`,
      };
    }
    return {
      summary: '已生成「巴洛克菱格藤蔓」无缝矢量丝袜贴图（离线生成器）',
      repeat: [7, 14],
      colorMode: false,
      svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
        <rect width="256" height="256" fill="#050505"/>
        <g stroke="#c8c8c8" stroke-width="3.2" fill="none">
          <path d="M0 128 Q64 64 128 0 Q192 64 256 128 Q192 192 128 256 Q64 192 0 128Z"/>
          <path d="M128 28 C165 64 165 192 128 228 C91 192 91 64 128 28Z" stroke="#ececec" stroke-width="2.4"/>
          <circle cx="128" cy="128" r="24" fill="#d8d8d8" stroke="#fff" stroke-width="2"/>
          <circle cx="0" cy="0" r="18" fill="#d8d8d8"/><circle cx="256" cy="0" r="18" fill="#d8d8d8"/>
          <circle cx="0" cy="256" r="18" fill="#d8d8d8"/><circle cx="256" cy="256" r="18" fill="#d8d8d8"/>
        </g>
      </svg>`,
    };
  }

  // Skirt procedural pattern
  const palette = p.includes('樱') || p.includes('粉')
    ? ['#e7ced6', '#b8768b', '#7b4358', '#f9f1f4']
    : p.includes('绿') || p.includes('森')
      ? ['#2f4a3c', '#577a64', '#1d2d25', '#d6c89c']
      : p.includes('金') || p.includes('棕') || p.includes('驼')
        ? ['#8c6e50', '#5a4330', '#33251b', '#e2cfa8']
        : ['#2c3c54', '#567294', '#1c2433', '#d9d3c3'];

  return {
    summary: '已生成「斜纹提花格纹」无缝短裙面料（离线生成器）',
    repeat: [12, 3.3],
    colorMode: true,
    svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
      <rect width="256" height="256" fill="${palette[0]}"/>
      <g opacity="0.72">
        <rect x="0" y="34" width="256" height="44" fill="${palette[1]}"/>
        <rect x="34" y="0" width="44" height="256" fill="${palette[1]}"/>
        <rect x="0" y="156" width="256" height="38" fill="${palette[2]}"/>
        <rect x="156" y="0" width="38" height="256" fill="${palette[2]}"/>
      </g>
      <g stroke="${palette[3]}" stroke-width="4" opacity="0.88">
        <line x1="0" y1="56" x2="256" y2="56"/>
        <line x1="56" y1="0" x2="56" y2="256"/>
        <line x1="0" y1="175" x2="256" y2="175" stroke-width="2.5"/>
        <line x1="175" y1="0" x2="175" y2="256" stroke-width="2.5"/>
      </g>
    </svg>`,
  };
}

/**
 * Generates a full 3D look configuration (character, skin, stocking, skirt, lighting, backdrop)
 * from a natural-language prompt and optional Vision reference image.
 */
export async function generateAILook(prompt, refImageDataUrl, config) {
  if (!config || config.protocol === 'offline' || (!config.apiKey && config.preset !== 'ollama')) {
    return offlineInterpretLook(prompt || '法式复古');
  }

  const systemPrompt = `你是 3D 织物物理实验室（Filament Lab）的造型与材质导演。
根据用户的文字描述（以及可能附带的穿搭参考图），输出严格合法的 JSON 对象（不要有多余说明），字段如下：
{
  "summary": "一句中文简述本次造型搭配思路",
  "characterPreset": "classic | athletic | curvy | tall | mannequin 之一",
  "body": { "thighScale": 0.85~1.18, "hipScale": 0.88~1.18, "heightScale": 0.92~1.10 },
  "skinTone": "#RRGGBB 或 null（默认自然肤色）",
  "skinRoughBias": -0.10~0.18,
  "stockingStyle": 0(纯黑半透)|1(珍珠白)|2(黑色细网格)|3(白色蕾丝提花),
  "stockingTint": "#RRGGBB 或 null（用于自定义丝袜染色，如酒红、咖啡、炭灰、墨绿等）",
  "denier": 8~60 整数,
  "elastic": 20~95 整数,
  "skirtStyle": 0(墨黑双线百褶)|1(灰蓝格纹)|2(红黑格纹)|3(奶白百褶),
  "skirtTint": "#RRGGBB 或 null（覆盖或润色短裙主色）",
  "sideLight": true/false,
  "stillAir": true/false,
  "backdropInner": "#RRGGBB 背景中心光色",
  "backdropOuter": "#RRGGBB 背景边缘暗角色"
}`;

  const raw = await callModel({
    config,
    systemPrompt,
    userPrompt: prompt || '请分析这张参考图的穿搭材质、肤色、丝袜厚度与氛围，并生成最贴近的 3D 参数。',
    imageDataUrl: refImageDataUrl,
  });
  return extractJsonObject(raw);
}

/**
 * Generates a seamless procedural SVG textile tile for stockings or skirts.
 */
export async function generateAIPattern(prompt, target, config) {
  if (!config || config.protocol === 'offline' || (!config.apiKey && config.preset !== 'ollama')) {
    return offlineGenerateSvg(prompt || '巴洛克菱格', target);
  }

  const isStocking = target === 'stocking';
  const systemPrompt = isStocking
    ? `你是无缝织物提花设计师。请根据用户需求设计一张 256x256 无缝循环丝袜提花/网纹 SVG。
要求：
1. 若为单色提花/蕾丝/网纹（colorMode=false），背景必须纯黑 #000000（代表镂空透明），纱线/花纹使用亮灰到纯白 #999999~#FFFFFF（代表纱线覆盖密度）。
2. 若用户明确要求彩色印花/渐变/卡通（colorMode=true），则使用完整彩色 SVG。
3. 四边必须无缝拼接，只使用基础矢量标签（path/circle/rect/polygon/line/g），禁止 script 或外链。
只返回 JSON：
{"summary":"一句中文说明","repeat":[6,12],"colorMode":false,"svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 256 256\\">...</svg>"}`
    : `你是服装面料设计师。请根据用户需求设计一张 256x256 无缝循环短裙面料 SVG（格纹/碎花/千鸟格/条纹/波点等）。
要求四边无缝拼接，色彩协调高级，只使用基础矢量标签，禁止 script 或外链。
只返回 JSON：
{"summary":"一句中文说明","repeat":[12,3.3],"colorMode":true,"svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 256 256\\">...</svg>"}`;

  const raw = await callModel({
    config,
    systemPrompt,
    userPrompt: prompt || (isStocking ? '哥特蔷薇蕾丝暗纹' : '复古英伦绿金苏格兰格纹'),
    maxTokens: 2000,
  });
  return extractJsonObject(raw);
}
