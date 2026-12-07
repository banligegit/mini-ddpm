const here = path => new URL(path, import.meta.url);
let pending;

async function createModels() {
  const begin = performance.now();
  const response = await fetch(here('config.json'), {cache: 'no-cache'});
  if (!response.ok) throw Error('读取模型配置失败（HTTP ' + response.status + '）。');
  const config = await response.json();
  const ort = await import('../../vendor/ort.webgpu.min.mjs');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = here('../../vendor/').href;
  const options = {executionProviders: ['wasm']};
  const [cond, decoder] = await Promise.all([
    ort.InferenceSession.create(here(config.onnx_path + '?v=' + config.onnx_sha256.slice(0, 12)).href, options),
    ort.InferenceSession.create(here(config.decoder_path + '?v=' + config.decoder_onnx_sha256.slice(0, 12)).href, options),
  ]);
  return {ort, cond, decoder, config, loadMs: performance.now() - begin};
}

export function loadModels() {
  if (!pending) pending = createModels().catch(error => { pending = undefined; throw error; });
  return pending;
}

export function noise1024(seed) {
  let state = seed >>> 0;
  function uniform() {
    state = (state + 0x6d2b79f5) >>> 0;
    let n = Math.imul(state ^ (state >>> 15), 1 | state);
    n ^= n + Math.imul(n ^ (n >>> 7), 61 | n);
    return (((n ^ (n >>> 14)) >>> 0) + 0.5) / 4294967296;
  }
  const values = new Float32Array(1024);
  for (let i = 0; i < 1024; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(uniform()));
    const angle = 2 * Math.PI * uniform();
    values[i] = radius * Math.cos(angle);
    values[i + 1] = radius * Math.sin(angle);
  }
  return values;
}

export function patchPermutation16(seed) {
  let state = ((seed >>> 0) ^ 0x9e3779b9) >>> 0;
  function nextU32() {
    state = (state + 0x6d2b79f5) >>> 0;
    let n = Math.imul(state ^ (state >>> 15), 1 | state);
    n ^= n + Math.imul(n ^ (n >>> 7), 61 | n);
    return (n ^ (n >>> 14)) >>> 0;
  }
  const perm = Array.from({length: 16}, (_, i) => i);
  for (let i = 15; i > 0; i--) {
    const j = nextU32() % (i + 1);
    const tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }
  // Guarantee non-identity permutation for clear visual disruption
  if (perm.every((v, idx) => v === idx)) {
    perm[0] = 1;
    perm[1] = 0;
  }
  return perm;
}

function unbiasedStd(arr) {
  const n = arr.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += arr[i];
  const mean = sum / n;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - mean;
    sq += d * d;
  }
  return Math.sqrt(sq / (n - 1));
}

function ddimStepUpdate(x, epsU, epsC, at, ap, hasNext, scale, eta, phi) {
  const sqrtAt = Math.sqrt(at);
  const sqrt1m = Math.sqrt(1 - at);
  const invSqrtAt = 1 / sqrtAt;
  const ratio = sqrt1m * invSqrtAt;
  const n = x.length;

  const x0C = new Float32Array(n);
  const diffD = new Float32Array(n);
  let normSq = 0;
  for (let j = 0; j < n; j++) {
    const c = (x[j] - sqrt1m * epsC[j]) * invSqrtAt;
    x0C[j] = c;
    diffD[j] = -ratio * (epsC[j] - epsU[j]);
    normSq += c * c;
  }

  if (eta !== 1) {
    const invNorm = 1 / (Math.sqrt(normSq) + 1e-8);
    let dot = 0;
    for (let j = 0; j < n; j++) dot += diffD[j] * (x0C[j] * invNorm);
    for (let j = 0; j < n; j++) {
      const u = x0C[j] * invNorm;
      const proj = dot * u;
      diffD[j] = eta * proj + (diffD[j] - proj);
    }
  }

  const clean = new Float32Array(n);
  const gMinus1 = scale - 1;
  for (let j = 0; j < n; j++) clean[j] = x0C[j] + gMinus1 * diffD[j];

  if (phi > 0) {
    const sc = unbiasedStd(x0C);
    const sg = Math.max(unbiasedStd(clean), 1e-6);
    const factor = phi * (sc / sg) + (1 - phi);
    for (let j = 0; j < n; j++) clean[j] *= factor;
  }

  if (!hasNext) return clean;

  const sqrtAp = Math.sqrt(ap);
  const sqrt1mAp = Math.sqrt(1 - ap);
  const invSqrt1m = 1 / sqrt1m;
  const next = new Float32Array(n);
  for (let j = 0; j < n; j++) {
    const epsEff = (x[j] - sqrtAt * clean[j]) * invSqrt1m;
    next[j] = sqrtAp * clean[j] + sqrt1mAp * epsEff;
  }
  return next;
}

export async function predictBatch(models, xBatch, batchSize, tScalar, labelsInt) {
  const {ort, cond} = models;
  const tArr = new Float32Array(batchSize);
  tArr.fill(tScalar);
  const yArr = new BigInt64Array(batchSize);
  for (let i = 0; i < batchSize; i++) yArr[i] = BigInt(labelsInt[i]);
  const feeds = {
    x: new ort.Tensor('float32', xBatch, [batchSize, 4, 16, 16]),
    t: new ort.Tensor('float32', tArr, [batchSize]),
    label: new ort.Tensor('int64', yArr, [batchSize]),
  };
  let epsTensor;
  try {
    const outObj = await cond.run(feeds);
    epsTensor = outObj.eps;
    return epsTensor.data.slice();
  } finally {
    if (epsTensor) epsTensor.dispose();
    Object.values(feeds).forEach(tensor => tensor.dispose());
  }
}

export function buildModeConfigs(peakScale = 6.0) {
  const s = Number(peakScale);
  const low = Math.min(2.0, s);
  const constSched = Array(20).fill(s);
  const rampSched = Array.from({length: 20}, (_, i) => (i < 8 ? low : s));
  return {
    s6: {schedule: constSched, eta: 1.0, rescale_phi: 0.0},
    late_2to6: {schedule: rampSched, eta: 1.0, rescale_phi: 0.0},
    apg_x0: {schedule: constSched, eta: 0.0, rescale_phi: 0.5},
    synergy: {schedule: rampSched, eta: 0.0, rescale_phi: 0.5},
  };
}

export function rgbFloatToRgbaAndStats(rgb) {
  const rgba = new Uint8ClampedArray(32 * 32 * 4);
  let extremeCount = 0;
  for (let j = 0; j < 1024; j++) {
    for (let c = 0; c < 3; c++) {
      const v = Math.min(255, Math.max(0, Math.round(rgb[c * 1024 + j] * 255)));
      rgba[4 * j + c] = v;
      if (v <= 5 || v >= 250) extremeCount++;
    }
    rgba[4 * j + 3] = 255;
  }
  return {
    rgba,
    saturationPct: (extremeCount / 3072) * 100,
  };
}

export async function sampleFourModes(models, initialNoise, targetClass, peakScale = 6.0, onStep = null) {
  const {config, ort, decoder} = models;
  if (!(initialNoise instanceof Float32Array) || initialNoise.length !== 1024) {
    throw Error('初始噪声维度必须为 1×4×16×16（1024 个 float32）。');
  }
  if (!Number.isInteger(targetClass) || targetClass < 0 || targetClass > 9) {
    throw Error('目标类别必须为 0–9 的整数。');
  }

  const modeConfigs = buildModeConfigs(peakScale);
  const modeKeys = ['s6', 'late_2to6', 'apg_x0', 'synergy'];
  const xs = modeKeys.map(() => initialNoise.slice());
  const labels8 = [
    config.null_label, targetClass,
    config.null_label, targetClass,
    config.null_label, targetClass,
    config.null_label, targetClass,
  ];
  const steps = config.steps;
  const batchBuf = new Float32Array(8 * 1024);

  for (let i = 0; i < steps; i++) {
    for (let m = 0; m < 4; m++) {
      batchBuf.set(xs[m], (2 * m) * 1024);
      batchBuf.set(xs[m], (2 * m + 1) * 1024);
    }
    const epsAll = await predictBatch(models, batchBuf, 8, config.ddim_indices[i], labels8);
    const at = config.alpha_bar[i];
    const hasNext = i + 1 < steps;
    const ap = hasNext ? config.alpha_bar[i + 1] : 1.0;

    for (let m = 0; m < 4; m++) {
      const mcfg = modeConfigs[modeKeys[m]];
      const epsU = epsAll.subarray((2 * m) * 1024, (2 * m + 1) * 1024);
      const epsC = epsAll.subarray((2 * m + 1) * 1024, (2 * m + 2) * 1024);
      xs[m] = ddimStepUpdate(
        xs[m], epsU, epsC, at, ap, hasNext,
        mcfg.schedule[i], mcfg.eta, mcfg.rescale_phi
      );
    }
    if (onStep) await onStep(i + 1, steps);
  }

  const invScale = 1 / config.latent_scale;
  const results = {};
  for (let m = 0; m < 4; m++) {
    const key = modeKeys[m];
    const zArr = new Float32Array(1024);
    for (let j = 0; j < 1024; j++) zArr[j] = xs[m][j] * invScale;
    const zTensor = new ort.Tensor('float32', zArr, [1, 4, 16, 16]);
    let rgbTensor;
    let rgb;
    try {
      const out = await decoder.run({z: zTensor});
      rgbTensor = out.rgb;
      rgb = rgbTensor.data.slice();
    } finally {
      if (rgbTensor) rgbTensor.dispose();
      zTensor.dispose();
    }
    const {rgba, saturationPct} = rgbFloatToRgbaAndStats(rgb);
    results[key] = {z: zArr, rgb, rgba, saturationPct};
  }
  return results;
}

export function drawRgba(canvas, rgba, perm16 = null) {
  const ctx = canvas.getContext('2d');
  if (!perm16) {
    ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), 32, 32), 0, 0);
    return;
  }
  const shuffled = new Uint8ClampedArray(32 * 32 * 4);
  for (let dstIdx = 0; dstIdx < 16; dstIdx++) {
    const srcIdx = perm16[dstIdx];
    const dstR = (dstIdx >> 2) * 8;
    const dstC = (dstIdx & 3) * 8;
    const srcR = (srcIdx >> 2) * 8;
    const srcC = (srcIdx & 3) * 8;
    for (let dy = 0; dy < 8; dy++) {
      for (let dx = 0; dx < 8; dx++) {
        const sOff = ((srcR + dy) * 32 + (srcC + dx)) * 4;
        const dOff = ((dstR + dy) * 32 + (dstC + dx)) * 4;
        shuffled[dOff] = rgba[sOff];
        shuffled[dOff + 1] = rgba[sOff + 1];
        shuffled[dOff + 2] = rgba[sOff + 2];
        shuffled[dOff + 3] = 255;
      }
    }
  }
  ctx.putImageData(new ImageData(shuffled, 32, 32), 0, 0);
}
