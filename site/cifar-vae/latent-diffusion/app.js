import {
  drawRgba,
  loadModels,
  noise1024,
  patchPermutation16,
  sampleFourModes,
} from './engine.js?v=task678-2';

const MODE_KEYS = ['s6', 'late_2to6', 'apg_x0', 'synergy'];
const CLASS_NAMES = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '蛙', '马', '船', '卡车'];

const form = document.querySelector('#lab-form');
const targetSelect = document.querySelector('#target-class');
const seedInput = document.querySelector('#seed-input');
const scaleSelect = document.querySelector('#peak-scale');
const runBtn = document.querySelector('#run-btn');
const randomSeedBtn = document.querySelector('#random-seed-btn');
const shuffleBtn = document.querySelector('#shuffle-btn');
const presetBtns = Array.from(document.querySelectorAll('.preset-btn'));
const progressEl = document.querySelector('#lab-progress');
const statusEl = document.querySelector('#lab-status');
const timingEl = document.querySelector('#lab-timing');

const canvases = {};
const badges = {};
const overlays = {};
for (const key of MODE_KEYS) {
  canvases[key] = document.querySelector(`#canvas-${key}`);
  badges[key] = document.querySelector(`#sat-${key}`);
  overlays[key] = document.querySelector(`#overlay-${key}`);
}

let currentFrames = {};
let currentSeed = 46182;
let isShuffled = false;
let hasLoadedOnce = false;
let hasUserRun = false;
let busy = false;

function formatScale(s) {
  return Number.isInteger(s) ? `${s}.0` : `${s}`;
}

function setControlsDisabled(disabled) {
  runBtn.disabled = disabled;
  randomSeedBtn.disabled = disabled;
  targetSelect.disabled = disabled;
  seedInput.disabled = disabled;
  scaleSelect.disabled = disabled;
  presetBtns.forEach(btn => { btn.disabled = disabled; });
}

function updateModeTitles(peakScale) {
  const s = Number(peakScale);
  const low = Math.min(2, s);
  const sStr = formatScale(s);
  document.querySelector('#title-s6').textContent = `恒定引导 s = ${sStr}`;
  document.querySelector('#title-late_2to6').textContent = `前弱后强 ${low}(8)→${s}(12)`;
  document.querySelector('#title-apg_x0').textContent = `APG + x̂₀ (s = ${sStr})`;
  document.querySelector('#title-synergy').textContent = `${low}→${s} + APG + x̂₀`;
}

function updateBadge(key, satPct) {
  const el = badges[key];
  el.textContent = `饱和 ${satPct.toFixed(1)}%`;
  el.classList.toggle('sat-high', satPct >= 10.0);
  el.classList.toggle('sat-ok', satPct < 10.0);
}

function redrawAll() {
  const perm = isShuffled ? patchPermutation16(currentSeed) : null;
  for (const key of MODE_KEYS) {
    const frame = currentFrames[key];
    if (frame) {
      drawRgba(canvases[key], frame.rgba, perm);
      updateBadge(key, frame.saturationPct);
    }
    if (overlays[key]) overlays[key].hidden = !isShuffled;
  }
}

async function decodePreviewImage(url) {
  const img = new Image();
  img.src = url;
  await img.decode();
  const off = document.createElement('canvas');
  off.width = 32;
  off.height = 32;
  const ctx = off.getContext('2d');
  ctx.drawImage(img, 0, 0, 32, 32);
  const rgba = ctx.getImageData(0, 0, 32, 32).data;
  let extreme = 0;
  for (let j = 0; j < 1024; j++) {
    for (let c = 0; c < 3; c++) {
      const v = rgba[4 * j + c];
      if (v <= 5 || v >= 250) extreme++;
    }
  }
  return {
    rgba: new Uint8ClampedArray(rgba),
    saturationPct: (extreme / 3072) * 100,
  };
}

async function initDefaultPreviews() {
  try {
    const entries = await Promise.all(
      MODE_KEYS.map(async key => [key, await decodePreviewImage(`./assets/preview-${key}.png`)])
    );
    if (hasUserRun) return;
    for (const [key, frame] of entries) currentFrames[key] = frame;
    currentSeed = 46182;
    redrawAll();
  } catch (err) {
    if (!hasUserRun) {
      statusEl.textContent = '默认预览载入失败，可直接点击按钮在浏览器内生成。';
    }
  }
}

function parseSeed() {
  const raw = seedInput.value.trim();
  if (raw === '') throw Error('请输入 0 至 4294967295 的整数作为随机种子。');
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0 || value > 4294967295) {
    throw Error('随机种子需为 0 至 4294967295 的整数。');
  }
  return value;
}

async function runLiveComparison() {
  if (busy) return;
  busy = true;
  hasUserRun = true;
  setControlsDisabled(true);
  timingEl.textContent = '';

  try {
    const seed = parseSeed();
    const target = Number(targetSelect.value);
    const peakScale = Number(scaleSelect.value);

    if (!hasLoadedOnce) {
      statusEl.textContent = '正在加载 16×16 条件扩散模型（3.16 MB）与冻结 VAE 解码器…';
    }
    const models = await loadModels();
    const firstLoad = !hasLoadedOnce;
    hasLoadedOnce = true;

    progressEl.max = models.config.steps;
    progressEl.value = 0;
    const t0 = performance.now();
    const initNoise = noise1024(seed);

    const outputs = await sampleFourModes(models, initNoise, target, peakScale, async (step, total) => {
      progressEl.value = step;
      statusEl.textContent = `同种子四路并行 DDIM 去噪 ${step}/${total}（类别：${target} · ${CLASS_NAMES[target]}，种子：${seed}）`;
      await new Promise(resolve => setTimeout(resolve, 0));
    });

    const elapsedMs = performance.now() - t0;
    currentFrames = outputs;
    currentSeed = seed;
    updateModeTitles(peakScale);
    redrawAll();

    const s6Sat = outputs.s6.saturationPct.toFixed(1);
    const synSat = outputs.synergy.saturationPct.toFixed(1);
    statusEl.textContent =
      `已完成：${target} · ${CLASS_NAMES[target]}（页面种子 ${seed}，峰值 s = ${formatScale(peakScale)}）——恒定引导饱和率 ${s6Sat}% → 协同干预 ${synSat}%。`;
    timingEl.textContent =
      (firstLoad ? `模型加载 ${Math.round(models.loadMs)} ms · ` : '') +
      `四路 20 步推理 + 解码 ${Math.round(elapsedMs)} ms（WASM）`;
  } catch (error) {
    statusEl.textContent = error?.message || String(error);
  } finally {
    busy = false;
    setControlsDisabled(false);
  }
}

form.addEventListener('submit', event => {
  event.preventDefault();
  runLiveComparison();
});

randomSeedBtn.addEventListener('click', () => {
  if (busy) return;
  const rand = (Math.floor(Math.random() * 900000) + 10000) >>> 0;
  seedInput.value = String(rand);
  runLiveComparison();
});

shuffleBtn.addEventListener('click', () => {
  isShuffled = !isShuffled;
  shuffleBtn.setAttribute('aria-pressed', String(isShuffled));
  shuffleBtn.textContent = isShuffled ? '4×4 拼图打乱视角：开' : '4×4 拼图打乱视角：关';
  redrawAll();
});

presetBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    if (busy) return;
    targetSelect.value = btn.dataset.cls;
    seedInput.value = btn.dataset.seed;
    scaleSelect.value = btn.dataset.scale || '6';
    runLiveComparison();
  });
});

// Accessible tab switching for Tasks 6 & 7
const tabButtons = Array.from(document.querySelectorAll('[role="tab"]'));
function activateTab(btn) {
  const targetPanelId = btn.getAttribute('aria-controls');
  tabButtons.forEach(b => b.setAttribute('aria-selected', String(b === btn)));
  document.querySelectorAll('[role="tabpanel"]').forEach(panel => {
    panel.hidden = panel.id !== targetPanelId;
  });
}
tabButtons.forEach((btn, idx) => {
  btn.addEventListener('click', () => activateTab(btn));
  btn.addEventListener('keydown', event => {
    if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
      event.preventDefault();
      const next = tabButtons[(idx + (event.key === 'ArrowRight' ? 1 : -1) + tabButtons.length) % tabButtons.length];
      activateTab(next);
      next.focus();
    }
  });
});

initDefaultPreviews();
