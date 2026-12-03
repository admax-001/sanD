import * as THREE from 'three';

/**
 * 100% Procedural Web Audio Fabric Sound & Ambient Synth.
 * Synthesizes realistic nylon, heavy wool, cotton friction, snap-back, and sharp ripping transients
 * using sculpted noise buffers + dynamic resonant filtering (zero external audio files).
 */
export function createAudioEngine(soundCheckbox, hapticsCheckbox, fabricState) {
  let ctx = null;
  let master = null;
  let strokeGain = null;
  let buffers = null;
  let ambientNodes = null;
  let ambientOn = false;

  let lastTime = 0;
  let nextStroke = 0;
  let travel = 0;
  let nearLimit = false;
  const prevTarget = new THREE.Vector3();

  // Restore saved preferences
  for (const el of [soundCheckbox, hapticsCheckbox]) {
    if (!el) continue;
    const key = `filamentLab.${el.id}`;
    try {
      const saved = localStorage.getItem(key);
      if (saved !== null) el.checked = saved === 'true';
    } catch {
      // ignore storage failures
    }
    el.addEventListener('change', () => {
      try {
        localStorage.setItem(key, String(el.checked));
      } catch {
        // ignore
      }
    });
  }

  function buildNoiseBuffer(audioCtx, durationSec, mode) {
    const sr = audioCtx.sampleRate;
    const len = Math.floor(sr * durationSec);
    const buf = audioCtx.createBuffer(1, len, sr);
    const out = buf.getChannelData(0);

    let b0 = 0;
    let b1 = 0;
    let prev = 0;
    let seed = mode.charCodeAt(0) * 1337 + len;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return (seed / 4294967296) * 2 - 1;
    };

    for (let i = 0; i < len; i++) {
      const t = i / len;
      const white = rand();

      if (mode === 'nylon') {
        // Crisp high-frequency micro-ribbed rustle
        const hp = white - prev * 0.82;
        prev = white;
        const rib = 0.65 + 0.35 * Math.sin(i * 0.28 + Math.sin(i * 0.017) * 5.0);
        const env = Math.sin(Math.PI * t) ** 0.45;
        out[i] = hp * rib * env * 0.42;
      } else if (mode === 'heavy') {
        // Lower warm wool brushing
        b0 = b0 * 0.86 + white * 0.14;
        b1 = b1 * 0.55 + white * 0.45;
        const env = Math.sin(Math.PI * t) ** 0.5;
        out[i] = (b1 - b0 * 0.65) * env * 0.85;
      } else if (mode === 'cotton') {
        // Mid-high airy rustle
        b0 = b0 * 0.72 + white * 0.28;
        const env = Math.sin(Math.PI * t) ** 0.45;
        out[i] = (white - b0 * 0.75) * env * 0.5;
      } else if (mode === 'snap') {
        // Elastic thump + short fabric slap
        const env = Math.exp(-t * 24);
        const body = Math.sin(2 * Math.PI * (145 * Math.exp(-t * 9) + 52) * (i / sr));
        b0 = b0 * 0.65 + white * 0.35;
        out[i] = (body * 0.7 + b0 * 0.55) * env * 0.9;
      } else if (mode === 'rip') {
        // Sharp fiber tear: staccato micro-snaps + high-band hiss tail
        const env = Math.pow(1 - t, 1.45) * (0.25 + 0.75 * Math.sin(Math.min(1, t * 14) * Math.PI * 0.5));
        const crackle = Math.abs(Math.sin(i * 0.041 + Math.sin(i * 0.008) * 11)) > 0.76 ? 1.55 : 0.45;
        const hp = white - prev * 0.72;
        prev = white;
        out[i] = hp * crackle * env * 0.95;
      }
    }
    return buf;
  }

  function ensureContext() {
    if (!ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return false;
      try {
        ctx = new AudioCtx();
      } catch {
        return false;
      }
      master = ctx.createGain();
      master.gain.value = soundCheckbox.checked ? 0.95 : 0;
      master.connect(ctx.destination);
      buffers = {
        nylon: buildNoiseBuffer(ctx, 0.36, 'nylon'),
        heavy: buildNoiseBuffer(ctx, 0.42, 'heavy'),
        cotton: buildNoiseBuffer(ctx, 0.38, 'cotton'),
        snap: buildNoiseBuffer(ctx, 0.16, 'snap'),
        rip: buildNoiseBuffer(ctx, 0.34, 'rip'),
      };
    }
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
    return true;
  }

  function stopStroke() {
    if (strokeGain && ctx) {
      strokeGain.gain.cancelScheduledValues(ctx.currentTime);
      strokeGain.gain.setTargetAtTime(0, ctx.currentTime, 0.018);
      strokeGain = null;
    }
  }

  function playBurst(kind, level, rate, cutoff, isStroke = false) {
    if (!soundCheckbox.checked || !ctx || ctx.state !== 'running' || document.hidden) return 0;
    const buf = buffers[kind];
    if (!buf) return 0;
    const src = ctx.createBufferSource();
    const bp = ctx.createBiquadFilter();
    const lp = ctx.createBiquadFilter();
    const gain = ctx.createGain();

    src.buffer = buf;
    src.playbackRate.value = rate * (0.94 + Math.random() * 0.12);

    bp.type = 'bandpass';
    bp.frequency.value = kind === 'nylon' ? 3800 : kind === 'heavy' ? 1850 : kind === 'rip' ? 3200 : 2500;
    bp.Q.value = kind === 'snap' ? 0.45 : 0.7;

    lp.type = 'lowpass';
    lp.frequency.value = cutoff;
    lp.Q.value = 0.65;

    gain.gain.value = level;
    src.connect(bp);
    bp.connect(lp);
    lp.connect(gain);
    gain.connect(master);

    if (isStroke) {
      stopStroke();
      strokeGain = gain;
    }
    src.onended = () => {
      if (strokeGain === gain) strokeGain = null;
      src.disconnect();
      bp.disconnect();
      lp.disconnect();
      gain.disconnect();
    };
    const offset = isStroke ? Math.random() * 0.08 : 0;
    src.start(ctx.currentTime, offset);
    return (buf.duration - offset) / src.playbackRate.value;
  }

  function pulse(ms) {
    if (hapticsCheckbox?.checked && navigator.vibrate) {
      navigator.vibrate(ms);
    }
  }

  function begin() {
    stopStroke();
    prevTarget.set(0, 0, 0);
    travel = 0;
    nearLimit = false;
    lastTime = performance.now();
    nextStroke = 0;
    if (soundCheckbox.checked) ensureContext();
  }

  function drag(target, load, isSkirt = false) {
    const now = performance.now();
    const dist = target.distanceTo(prevTarget);
    travel += dist;
    prevTarget.copy(target);

    if (!isSkirt && load > 0.8 && !nearLimit) {
      pulse(9);
      nearLimit = true;
    }
    if (load < 0.67) nearLimit = false;
    if (now - lastTime < 15 || travel < 0.0025) return;

    const speed = Math.min(1, (travel * 330) / Math.max(15, now - lastTime));
    lastTime = now;
    travel = 0;

    const heavy = isSkirt && fabricState.skirt !== 3;
    const kind = isSkirt ? (heavy ? 'heavy' : 'cotton') : 'nylon';
    const bodyWeight = isSkirt ? 1 : 0.62 + fabricState.denier / 120;
    const volume = (isSkirt ? 0.28 : 0.2) * bodyWeight * Math.sqrt(speed) * (0.72 + 0.28 * Math.min(1, load));

    if (now >= nextStroke || !strokeGain) {
      const dur = playBurst(kind, volume, 0.88 + 0.24 * speed, isSkirt ? (heavy ? 4200 : 6200) : 4400 + 1800 * speed, true);
      nextStroke = now + dur * 820;
    }
    if (strokeGain && ctx) {
      const t = ctx.currentTime;
      strokeGain.gain.cancelScheduledValues(t);
      strokeGain.gain.setTargetAtTime(volume, t, 0.014);
      strokeGain.gain.setTargetAtTime(0, t + 0.07, 0.028);
    }
  }

  function tear() {
    pulse(16);
    stopStroke();
    playBurst('rip', 0.34, 1.08, 6800, false);
  }

  function contact(lift, speed) {
    stopStroke();
    const strength = Math.min(1, 0.72 * lift + 0.28 * Math.min(1, speed));
    if (strength > 0.035) {
      playBurst('snap', 0.25 * strength, 0.9 + strength * 0.12, 1600 + strength * 1400, false);
    }
  }

  /** Soft procedural studio ambient chord pad (no external mp3 required) */
  function toggleAmbient() {
    if (!ensureContext()) return false;
    if (ambientOn) {
      ambientOn = false;
      if (ambientNodes) {
        const t = ctx.currentTime;
        ambientNodes.gain.gain.setTargetAtTime(0, t, 0.25);
        const old = ambientNodes;
        setTimeout(() => {
          old.oscs.forEach((o) => {
            try {
              o.stop();
              o.disconnect();
            } catch {
              // ignore
            }
          });
          old.lfo.stop();
          old.filter.disconnect();
          old.gain.disconnect();
        }, 900);
        ambientNodes = null;
      }
      return false;
    }

    ambientOn = true;
    const freqs = [146.83, 220.0, 261.63, 329.63, 440.0]; // Dm9 warm studio pad
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 520;
    filter.Q.value = 0.9;

    const gain = ctx.createGain();
    gain.gain.value = 0.0001;
    filter.connect(gain);
    gain.connect(ctx.destination);

    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    lfo.frequency.value = 0.11;
    lfoGain.gain.value = 180;
    lfo.connect(lfoGain);
    lfoGain.connect(filter.frequency);
    lfo.start();

    const oscs = freqs.map((f, idx) => {
      const osc = ctx.createOscillator();
      osc.type = idx % 2 === 0 ? 'sine' : 'triangle';
      osc.frequency.value = f;
      osc.detune.value = (idx - 2) * 4.5;
      const g = ctx.createGain();
      g.gain.value = idx === 0 ? 0.22 : 0.11;
      osc.connect(g);
      g.connect(filter);
      osc.start();
      return osc;
    });

    gain.gain.setTargetAtTime(0.055, ctx.currentTime, 0.6);
    ambientNodes = { oscs, lfo, filter, gain };
    return true;
  }

  soundCheckbox.addEventListener('change', () => {
    if (soundCheckbox.checked) ensureContext();
    if (master && ctx) {
      master.gain.setTargetAtTime(soundCheckbox.checked ? 0.95 : 0, ctx.currentTime, 0.01);
    }
  });

  document.addEventListener('pointerup', () => {
    if (soundCheckbox.checked && ctx?.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
  });

  return {
    begin,
    drag,
    tear,
    contact,
    stopStroke,
    toggleAmbient,
    isAmbientPlaying: () => ambientOn,
  };
}
