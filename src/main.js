import {
  createSector,
  randomSeed,
  surfaceUnderCircle,
  isWall,
  moveCircle,
  getPortalInfo,
  TILE,
  WORLD_W,
  WORLD_H,
} from './map.js';
import { AudioEngine } from './audio.js';
import { SonarSystem } from './sonar.js';
import { HunterAI } from './ai.js';
import { HunterBayesAI } from './hunter-bayes.js';
import { renderScene } from './render.js';
import { BotController, createRandomGenome, validateChampion } from './bot.js';
import { RawBotController, validateRawChampion } from './raw-bot.js';
import { RnnBotController, validateRnnChampion } from './rnn-bot.js';
import { SlamBotController, validateSlamChampion } from './slam-bot.js';

const BEST_DEPTH_KEY = 'blind-sonar-best-depth';

const canvas = document.getElementById('game');
const ctx = canvas.getContext('2d');
const sectorLbl = document.getElementById('sector-lbl');
const seedLbl = document.getElementById('seed-lbl');
const bestLbl = document.getElementById('best-lbl');
const objLbl = document.getElementById('obj-lbl');
const boltsLbl = document.getElementById('bolts-lbl');
const timeLbl = document.getElementById('time-lbl');
const statusLbl = document.getElementById('status-lbl');
const botBtn = document.getElementById('bot-btn');
const hunterBtn = document.getElementById('hunter-btn');
const sndBtn = document.getElementById('snd-btn');
const resetBtn = document.getElementById('reset-btn');

const keyMove = document.getElementById('key-move');
const keyPing = document.getElementById('key-ping');
const keyBolt = document.getElementById('key-bolt');
const keyUse = document.getElementById('key-use');
const keyBrain = document.getElementById('key-brain');

const overlay = document.getElementById('overlay');
const ovTag = document.getElementById('ov-tag');
const ovTitle = document.getElementById('ov-title');
const ovSub = document.getElementById('ov-sub');
const ovStats = document.getElementById('ov-stats');
const ovBtn = document.getElementById('ov-btn');
const ovRetryBtn = document.getElementById('ov-retry-btn');
const ovRevealBtn = document.getElementById('ov-reveal-btn');
const ovCopyBtn = document.getElementById('ov-copy-btn');

const audio = new AudioEngine();
const sonar = new SonarSystem();

// Trained neuroevolution bot (loaded from src/bot-weights.json)
let botEnabled = false;
let botWeights = createRandomGenome();
let bot = new BotController(botWeights);
let botMeta = '';
// Prefer trained SLAM + Leaky RNN champion (honest FogMap + Dial Dijkstra + OpenAI-ES!)
// Fallback: RNN V2 -> live-evolved RAW MLP -> BotController
let slamWeights = null;
let rnnWeights = null;
fetch('./src/slam-weights.json')
  .then((r) => (r.ok ? r.json() : null))
  .then((data) => {
    if (validateSlamChampion(data)) {
      slamWeights = data.weights;
      const pct = data.all150Pct ?? data.holdoutPct;
      bot = new SlamBotController(slamWeights);
      botMeta = `SLAM ${pct}%`;
      if (botEnabled) {
        bot.observeSpawnWave(map, player.x, player.y);
        botBtn.textContent = `Бот: вкл (${botMeta})`;
      }
    }
  })
  .catch(() => {});

fetch('./src/rnn-weights.json')
  .then((r) => (r.ok ? r.json() : null))
  .then((data) => {
    if (validateRnnChampion(data)) {
      rnnWeights = data.weights;
      if (!slamWeights) {
        bot = new RnnBotController(rnnWeights);
        botMeta = `RNN ${data.holdoutPct}%`;
        if (botEnabled) botBtn.textContent = `Бот: вкл (${botMeta})`;
      }
    }
  })
  .catch(() => {});

try {
  const savedRaw = JSON.parse(localStorage.getItem('blind-sonar-raw-champion') || 'null');
  if (!botMeta && validateRawChampion(savedRaw)) {
    bot = new RawBotController(savedRaw.weights);
    botMeta = `RAW Gen ${savedRaw.gen}`;
  } else {
    const savedChamp = JSON.parse(localStorage.getItem('blind-sonar-champion') || 'null');
    if (!botMeta && validateChampion(savedChamp)) {
      botWeights = savedChamp.weights;
      bot = new BotController(botWeights);
      botMeta = `Gen ${savedChamp.gen}`;
    }
  }
} catch {}
fetch('./src/bot-weights.json')
  .then((r) => (r.ok ? r.json() : null))
  .then((data) => {
    if (!botMeta && data && Array.isArray(data.weights)) {
      botWeights = data.weights;
      bot = new BotController(botWeights);
      botMeta = `MLP ${data.bestWinRate}%`;
      if (botEnabled) botBtn.textContent = `Бот: вкл (${botMeta})`;
    }
  })
  .catch(() => {});

let runSeed = randomSeed();
let bestDepth = Number(localStorage.getItem(BEST_DEPTH_KEY) || '0');
let sectorIdx = 0;
let hunterMode = localStorage.getItem('blind-sonar-hunter-mode') || 'bayes';
let showHunterBrain = false;
let map = createSector(0, runSeed);
let hunter = hunterMode === 'bayes' ? new HunterBayesAI(map) : new HunterAI(map);
let mode = 'idle';

const player = { x: map.playerStart.x, y: map.playerStart.y, r: 9.5, stepDist: 0 };
let boltsLeft = 3;
let flyingBolts = [];
let droppedBolts = [];
let keys = {};
let mouseWorld = { x: WORLD_W * 0.5, y: WORLD_H * 0.5 };
let startTime = 0;
let elapsed = 0;
let pingCd = 0;
let pingCount = 0;
let cocoonBlasts = 0;
let hbTimer = 0;
let sirenTimer = 0;
let jamTimer = 0;
let shake = 0;
let switchTickTimer = 0;
let flashPing = 0;
let flashBolt = 0;
let overlayLock = 0; // Prevents accidental Space/click from skipping win/death replay!
let lastReport = '';
let runLog = [];       // Chronological event log across Sectors 1 -> current!
let sectorLog = [];    // Events in current sector
let lastGlassLogTs = -10;
let prevHunterState = 'patrol';

function cellStr(x, y) {
  return `(${Math.floor(x / TILE)},${Math.floor(y / TILE)})`;
}

function logEvent(msg) {
  const t = elapsed.toFixed(1).padStart(5, ' ');
  sectorLog.push(`[${t}s] ${msg}`);
}

function buildFullReport(outcomeLine) {
  const header = [
    `=== СЛЕПОЙ СОНАР v4.3 · ОТЧЁТ ЗАБЕГА ===`,
    outcomeLine,
    `Сектор ${sectorIdx + 1} | SEED: ${map.seed} | Рекорд: ${bestDepth}`,
    `Время: ${elapsed.toFixed(1)}с | Пингов: ${pingCount} | Тревог: ${hunter.alarms} | Коконов: ${cocoonBlasts} | Обманов: ${hunter.boltsFooled} | Болтов ост: ${boltsLeft}`,
    ``,
    `--- Хронология текущего сектора ---`,
    ...sectorLog,
  ];
  if (runLog.length > 0) {
    header.push('', '--- Предыдущие сектора этого забега ---', ...runLog);
  }
  return header.join('\n');
}

let replay = { active: false, revealFull: false, progress: 0, playerPath: [], hunterPath: [], events: [], sampleTimer: 0 };
let cw = 1040, ch = 560, scale = 1, offX = 0, offY = 0;

function resize() {
  cw = window.innerWidth;
  ch = window.innerHeight;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(cw * dpr);
  canvas.height = Math.round(ch * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  scale = Math.min(cw / WORLD_W, ch / WORLD_H);
  offX = (cw - WORLD_W * scale) * 0.5;
  offY = (ch - WORLD_H * scale) * 0.5;
}

function updateHud() {
  sectorLbl.textContent = map.name;
  seedLbl.textContent = `SEED: ${map.seed}`;
  bestLbl.textContent = bestDepth > 0 ? `Рекорд: ${bestDepth}` : 'Рекорд: —';
  boltsLbl.textContent = String(boltsLeft);
  timeLbl.textContent = `${elapsed.toFixed(1)}с`;

  const remaining = map.switches.filter((s) => !s.active).length;
  if (remaining > 0) {
    objLbl.textContent = `Рубильники: ${map.switches.length - remaining}/${map.switches.length}`;
    objLbl.style.color = '#fbbf24';
  } else if (map.exit.opening) {
    objLbl.textContent = `ГОН! Дверь: ${Math.round(map.exit.openProgress * 100)}%`;
    objLbl.style.color = '#ff2a4b';
  } else {
    objLbl.textContent = 'ВЫХОД ОТКРЫТ';
    objLbl.style.color = '#34d399';
  }

  // Highlight active key badges
  const moving = !!(keys['KeyW'] || keys['KeyA'] || keys['KeyS'] || keys['KeyD'] || keys['ArrowUp'] || keys['ArrowDown'] || keys['ArrowLeft'] || keys['ArrowRight']);
  keyMove.classList.toggle('active', moving);
  keyPing.classList.toggle('active', flashPing > 0);
  keyBolt.classList.toggle('active', flashBolt > 0);
  keyUse.classList.toggle('active', !!keys['KeyE']);
  if (keyBrain) keyBrain.classList.toggle('active', showHunterBrain);
  if (hunterBtn) {
    hunterBtn.textContent = hunterMode === 'bayes' ? 'Охотник: ИИ' : 'Охотник: Скрипт';
    hunterBtn.style.borderColor = hunterMode === 'bayes' ? 'rgba(255, 42, 75, 0.72)' : 'rgba(148, 163, 184, 0.25)';
    hunterBtn.style.color = hunterMode === 'bayes' ? '#fda4af' : '#e2e8f0';
  }
}

// Rank S no longer punishes pings! Rewards speed, zero alarms, zero cocoon blasts.
function computeRank() {
  if (hunter.alarms === 0 && cocoonBlasts === 0 && elapsed <= 55) return 'S';
  if (hunter.alarms <= 1 && cocoonBlasts === 0) return 'A';
  if (hunter.alarms <= 2) return 'B';
  return 'C';
}

function startReplay(revealFull) {
  replay.active = true;
  replay.revealFull = !!revealFull;
  replay.progress = 0;
}

function showOverlay(tag, title, sub, btnText, titleColor = '#f1f5f9', statsHtml = '', showRetry = false, showReveal = false, showCopy = false) {
  overlay.classList.remove('hidden');
  ovTag.textContent = tag;
  ovTitle.textContent = title;
  ovTitle.style.color = titleColor;
  ovSub.textContent = sub;
  ovStats.innerHTML = statsHtml;
  ovStats.style.display = statsHtml ? 'flex' : 'none';
  ovBtn.textContent = btnText;
  ovRetryBtn.style.display = showRetry ? 'inline-block' : 'none';
  ovRevealBtn.style.display = showReveal ? 'inline-block' : 'none';
  ovCopyBtn.style.display = showCopy ? 'inline-block' : 'none';
  ovCopyBtn.textContent = 'Скопировать отчёт';
  if (showCopy) overlayLock = 0.85;
}

function loadSector(idx, autoStart = true, seedOverride = null) {
  if (seedOverride) runSeed = seedOverride;
  sectorIdx = idx;
  map = createSector(sectorIdx, runSeed);
  hunter = hunterMode === 'bayes' ? new HunterBayesAI(map) : new HunterAI(map);
  sonar.clear();

  player.x = map.playerStart.x;
  player.y = map.playerStart.y;
  player.stepDist = 0;
  boltsLeft = map.startBolts;
  flyingBolts = [];
  droppedBolts = [];
  keys = {}; // Always clear held keys on sector start (fixes sticky Shift/run!)
  sectorLog = [];
  lastGlassLogTs = -10;
  prevHunterState = 'patrol';
  if (idx === 0) runLog = [];
  pingCd = 0;
  pingCount = 0;
  cocoonBlasts = 0;
  hbTimer = 0;
  sirenTimer = 0;
  jamTimer = 0;
  shake = 0;
  elapsed = 0;
  startTime = performance.now();

  replay = {
    active: false,
    revealFull: false,
    progress: 0,
    playerPath: [{ x: player.x, y: player.y }],
    hunterPath: [{ x: hunter.x, y: hunter.y }],
    hunterBeliefs: hunter.bel ? [] : null,
    events: [],
    sampleTimer: 0,
  };

  updateHud();
  statusLbl.textContent = '';

  if (autoStart) {
    mode = 'playing';
    overlay.classList.add('hidden');
    if (bot.resetMemory) bot.resetMemory();
    if (bot.observeSpawnWave) bot.observeSpawnWave(map, player.x, player.y);
    else {
      const g0 = map.switches[0] || map.exit;
      if (bot.notifyGoal) bot.notifyGoal(player.x, player.y, g0.x, g0.y, 1.0);
    }
    logEvent(`СТАРТ С${sectorIdx + 1} (${map.seed}) | охотник: ${hunterMode === 'bayes' ? 'ИИ Bayes' : 'Скрипт FSM'} | игрок ${cellStr(player.x, player.y)} | охотник ${cellStr(hunter.x, hunter.y)} | рубильников: ${map.switches.length} | коконов: ${map.cocoons.length}`);
    sonar.emit(map, player.x, player.y, {
      rays: 110, maxDist: 185, speed: 360, r: 92, g: 225, b: 230, strength: 0.85,
    });
  } else {
    mode = 'idle';
    overlay.style.background = 'rgba(4, 5, 8, 0.78)';
    showOverlay('СТЕЛС НА ЭХОЛОКАЦИИ · V4', 'СЛЕПОЙ СОНАР', map.subtitle, 'Начать (Пробел)', '#f1f5f9', '', false);
  }
}

function triggerCocoon(cc, fromBolt = false, cause = '') {
  if (cc.state !== 'idle') return;
  cc.state = 'charging';
  cc.timer = 0.65;
  cc.fromBolt = fromBolt;
  logEvent(`КОКОН ${cellStr(cc.x, cc.y)} активирован (${cause || (fromBolt ? 'болт' : 'рядом')}) | охотник в ${hunter.lastPortal.bfsTiles} кл.`);
  const info = getPortalInfo(map, player.x, player.y, cc.x, cc.y);
  audio.cocoonCharge(player.x, info.portalX);
  replay.events.push({ idx: replay.playerPath.length - 1, x: cc.x, y: cc.y, color: '#eaff00' });
}

function doPing() {
  if (mode !== 'playing' || pingCd > 0) return;
  if (jamTimer > 0) {
    statusLbl.textContent = 'СОНАР ЗАГЛУШЕН!';
    statusLbl.style.color = '#eaff00';
    return;
  }
  pingCd = 0.5;
  pingCount++;
  flashPing = 0.25;
  logEvent(`ПИНГ #${pingCount} ${cellStr(player.x, player.y)} | охотник в ${hunter.lastPortal.bfsTiles} кл. (${hunter.state})`);
  audio.pingClap();
  sonar.emit(map, player.x, player.y, {
    rays: 168, maxDist: 420, speed: 440, r: 92, g: 225, b: 230, strength: 1.0,
  });
  hunter.hear(player.x, player.y, 17, false);
  if (bot.observePing) bot.observePing(map, player.x, player.y, 420);

  // Ping resonance hints for objectives outside ping radius!
  const allSwActive = map.switches.every((s) => s.active);
  if (!allSwActive) {
    for (let i = 0; i < map.switches.length; i++) {
      const sw = map.switches[i];
      if (!sw.active) {
        if (!bot.observePing && bot.notifyGoal) bot.notifyGoal(player.x, player.y, sw.x, sw.y, 1.0);
        const d = Math.hypot(sw.x - player.x, sw.y - player.y);
        if (d <= 410) sw.resonance = 2.0;
        else sw.edgeHint = 1.65;
        break;
      }
    }
    for (let i = 0; i < map.switches.length; i++) {
      const sw = map.switches[i];
      if (!sw.active) {
        const d = Math.hypot(sw.x - player.x, sw.y - player.y);
        if (d <= 410) sw.resonance = 2.0;
        else sw.edgeHint = 1.65;
      }
    }
  } else {
    if (!bot.observePing && bot.notifyGoal) bot.notifyGoal(player.x, player.y, map.exit.x, map.exit.y, 1.0);
    const de = Math.hypot(map.exit.x - player.x, map.exit.y - player.y);
    if (de <= 410) map.exit.resonance = 2.0;
    else map.exit.edgeHint = 1.65;
  }

  // Loud ping within 3.5 tiles triggers echo-cocoons!
  for (let i = 0; i < map.cocoons.length; i++) {
    const cc = map.cocoons[i];
    if (cc.state === 'idle' && Math.hypot(player.x - cc.x, player.y - cc.y) < 3.5 * TILE) {
      triggerCocoon(cc, false, 'пинг');
    }
  }
}

function throwBolt() {
  if (mode !== 'playing' || boltsLeft <= 0) return;
  boltsLeft--;
  flashBolt = 0.25;
  updateHud();
  audio.boltThrow();
  const dx = mouseWorld.x - player.x;
  const dy = mouseWorld.y - player.y;
  const l = Math.hypot(dx, dy) || 1;
  flyingBolts.push({
    x: player.x,
    y: player.y,
    throwX: player.x,
    throwY: player.y,
    vx: (dx / l) * 440,
    vy: (dy / l) * 440,
    life: 1.6,
  });
}

function update(dt, now) {
  if (flashPing > 0) flashPing = Math.max(0, flashPing - dt);
  if (flashBolt > 0) flashBolt = Math.max(0, flashBolt - dt);
  if (overlayLock > 0) overlayLock = Math.max(0, overlayLock - dt);

  if (replay.active && mode !== 'playing') {
    replay.progress = Math.min(1, replay.progress + dt / 4.0);
    return;
  }
  if (mode !== 'playing') return;

  elapsed = (performance.now() - startTime) / 1000;
  shake *= 0.85;
  if (shake < 0.2) shake = 0;
  if (pingCd > 0) pingCd -= dt;
  if (jamTimer > 0) jamTimer = Math.max(0, jamTimer - dt);

  replay.sampleTimer -= dt;
  if (replay.sampleTimer <= 0) {
    replay.sampleTimer = 0.12;
    replay.playerPath.push({ x: player.x, y: player.y });
    replay.hunterPath.push({ x: hunter.x, y: hunter.y });
    if (replay.hunterBeliefs && hunter.bel) {
      let maxB = 1e-6;
      for (let i = 0; i < hunter.bel.length; i++) if (hunter.bel[i] > maxB) maxB = hunter.bel[i];
      const q = new Uint8Array(hunter.bel.length);
      const inv = 255 / maxB;
      for (let i = 0; i < hunter.bel.length; i++) {
        const v = (hunter.bel[i] * inv) | 0;
        if (v > 6) q[i] = v > 255 ? 255 : v;
      }
      replay.hunterBeliefs.push({ b: q, c: hunter.cutoffCell });
    }
  }

  let ix = 0, iy = 0;
  let running = !!(keys['ShiftLeft'] || keys['ShiftRight']);
  let holdingUse = !!keys['KeyE'];

  if (botEnabled) {
    const act = bot.decide(dt, map, player, hunter, boltsLeft, jamTimer);
    ix = act.ix;
    iy = act.iy;
    running = act.running;
    holdingUse = act.use;
    if (act.ping) doPing();
    if (act.bolt && act.boltAim) {
      mouseWorld.x = act.boltAim.x;
      mouseWorld.y = act.boltAim.y;
      throwBolt();
    }
  } else {
    if (keys['KeyW'] || keys['ArrowUp']) iy -= 1;
    if (keys['KeyS'] || keys['ArrowDown']) iy += 1;
    if (keys['KeyA'] || keys['ArrowLeft']) ix -= 1;
    if (keys['KeyD'] || keys['ArrowRight']) ix += 1;
  }
  const moving = ix !== 0 || iy !== 0;

  let usingSwitch = null;
  for (let i = 0; i < map.switches.length; i++) {
    const sw = map.switches[i];
    if (!sw.active && Math.hypot(player.x - sw.x, player.y - sw.y) < 34) {
      usingSwitch = sw;
      break;
    }
  }

  if (usingSwitch && holdingUse) {
    usingSwitch.progress = Math.min(1, usingSwitch.progress + dt / 1.8);
    switchTickTimer -= dt;
    if (switchTickTimer <= 0) {
      switchTickTimer = 0.22;
      audio.switchTick(usingSwitch.progress);
      sonar.emit(map, usingSwitch.x, usingSwitch.y, {
        rays: 52, maxDist: 165, speed: 340, r: 255, g: 183, b: 3, strength: 0.65, bounce: false,
      });
      hunter.hear(usingSwitch.x, usingSwitch.y, 13, false);
    }
    statusLbl.textContent = `Включаю рубильник… ${Math.round(usingSwitch.progress * 100)}%`;
    statusLbl.style.color = '#ffb703';

    if (usingSwitch.progress >= 1) {
      usingSwitch.active = true;
      if (bot.observeSwitchDone) bot.observeSwitchDone(usingSwitch.x, usingSwitch.y);
      audio.switchDone();
      shake = 6;
      logEvent(`РУБИЛЬНИК #${usingSwitch.id + 1} ВКЛ ${cellStr(usingSwitch.x, usingSwitch.y)} | охотник в ${hunter.lastPortal.bfsTiles} кл.`);
      replay.events.push({ idx: replay.playerPath.length - 1, x: usingSwitch.x, y: usingSwitch.y, color: '#34d399' });
      sonar.emit(map, usingSwitch.x, usingSwitch.y, {
        rays: 120, maxDist: 340, speed: 420, r: 255, g: 183, b: 3, strength: 1.0,
      });
      hunter.hear(usingSwitch.x, usingSwitch.y, 20, false);

      if (map.switches.every((s) => s.active)) {
        map.exit.opening = true;
        hunter.frenzy = true;
        logEvent(`ГЕРМОДВЕРЬ ОТКРЫВАЕТСЯ (ГОН 3.4с) ${cellStr(map.exit.x, map.exit.y)}`);
        audio.doorOpen();
        sonar.emit(map, map.exit.x, map.exit.y, {
          rays: 130, maxDist: 360, speed: 400, r: 52, g: 211, b: 153, strength: 1.0,
        });
        hunter.hear(map.exit.x, map.exit.y, 26, false);
      }
      updateHud();
    }
  } else {
    for (let i = 0; i < map.switches.length; i++) {
      if (!map.switches[i].active) map.switches[i].progress = Math.max(0, map.switches[i].progress - dt * 0.6);
    }
    if (jamTimer > 0) {
      statusLbl.textContent = `СОНАР ЗАГЛУШЕН (${jamTimer.toFixed(1)}с)`;
      statusLbl.style.color = '#eaff00';
    } else if (usingSwitch) {
      statusLbl.textContent = 'Удерживай E — включить рубильник';
      statusLbl.style.color = '#ffb703';
    } else if (hunter.frenzy && map.exit.opening) {
      statusLbl.textContent = 'СИРЕНА · ОН НЕ ВЕДЁТСЯ НА БОЛТЫ!';
      statusLbl.style.color = '#ff2a4b';
    } else if (hunter.state === 'listen') {
      statusLbl.textContent = 'ПРОСЛУШКА · НЕ ШУМИ!';
      statusLbl.style.color = '#fb923c';
    } else if (hunter.state === 'pause') {
      statusLbl.textContent = 'ОН РАСКУСИЛ БОЛТ! БЕГИ!';
      statusLbl.style.color = '#fb923c';
    } else if (hunter.state === 'chase') {
      statusLbl.textContent = 'ПОГОНЯ!';
      statusLbl.style.color = '#ff2a4b';
    } else if (hunter.state === 'recover') {
      statusLbl.textContent = 'ОН ПРОМАЗАЛ! УХОДИ ТИХО!';
      statusLbl.style.color = '#34d399';
    } else if (hunter.state === 'windup') {
      statusLbl.textContent = 'РЫВОК! В СТОРОНУ!';
      statusLbl.style.color = '#ff2a4b';
    } else if (hunter.state === 'search') {
      statusLbl.textContent = (map.counterPing || hunter.falseAlarms >= 1) ? 'СКАН — ЗАМРИ!' : 'он ищет рядом…';
      statusLbl.style.color = '#ff2a4b';
    } else if (hunter.state === 'investigate') {
      statusLbl.textContent = 'он услышал шум';
      statusLbl.style.color = '#ffb703';
    } else {
      statusLbl.textContent = botEnabled ? `ИИ: ${bot.thought}` : '';
      statusLbl.style.color = botEnabled ? '#5ce1e6' : '#64748b';
    }
  }

  // Exit door opening + siren (3.4s intense run to the exit!)
  if (map.exit.opening && !map.exit.open) {
    map.exit.openProgress = Math.min(1, map.exit.openProgress + dt / 3.4);
    sirenTimer -= dt;
    if (sirenTimer <= 0) {
      sirenTimer = 0.72;
      audio.sirenPulse();
    }
    if (map.exit.openProgress >= 1) {
      map.exit.opening = false;
      map.exit.open = true;
      hunter.frenzy = false;
      audio.doorOpen();
      sonar.emit(map, map.exit.x, map.exit.y, {
        rays: 100, maxDist: 280, speed: 380, r: 52, g: 211, b: 153, strength: 0.9,
      });
      updateHud();
    }
  }

  // Echo-cocoons: ONE-SHOT! Once triggered, burned out permanently for this sector.
  for (let i = 0; i < map.cocoons.length; i++) {
    const cc = map.cocoons[i];
    if (cc.state === 'idle') {
      const dp = Math.hypot(player.x - cc.x, player.y - cc.y);
      if (dp < 1.4 * TILE || (moving && running && dp < 2.2 * TILE)) {
        triggerCocoon(cc, false, running ? 'бег' : 'столкнулся вслепую');
      }
    } else if (cc.state === 'charging') {
      cc.timer -= dt;
      if (cc.timer <= 0) {
        cc.state = 'spent';
        if (bot.observeCocoonSpent) bot.observeCocoonSpent(cc.x, cc.y);
        const dp = Math.hypot(player.x - cc.x, player.y - cc.y);
        if (dp <= 5 * TILE) {
          jamTimer = 2.5;
          cocoonBlasts++;
          shake = 10;
        } else {
          shake = 4;
          statusLbl.textContent = 'КОКОН ВЗОРВАН — ХИЩНИК УШЁЛ ТУДА!';
          statusLbl.style.color = '#d9f99d';
        }
        audio.cocoonBoom();
        sonar.emit(map, cc.x, cc.y, {
          rays: 120, maxDist: 360, speed: 460, r: 234, g: 255, b: 0, strength: 1.0,
        });
        hunter.hearCocoonBlast(cc.x, cc.y);
      }
    }
  }

  // Player walk/run physics + floor detection
  if (moving) {
    const l = Math.hypot(ix, iy);
    const speed = running ? 176 : 86;
    const dx = (ix / l) * speed * dt;
    const dy = (iy / l) * speed * dt;
    moveCircle(map, player, dx, dy, player.r);
    player.stepDist += Math.hypot(dx, dy);

    const stepFreq = running ? 36 : 44;
    if (player.stepDist >= stepFreq) {
      player.stepDist = 0;
      const surface = surfaceUnderCircle(map, player.x, player.y, player.r);
      audio.playerStep(surface, running);

      if (surface === 3) {
        sonar.emit(map, player.x, player.y, {
          rays: 24, maxDist: 56, speed: 220, r: 74, g: 222, b: 128, strength: 0.28, bounce: false,
        });
      } else if (surface === 2) {
        if (elapsed - lastGlassLogTs > 1.2) {
          lastGlassLogTs = elapsed;
          logEvent(`СТЕКЛО ${cellStr(player.x, player.y)} (${running ? 'бег' : 'шаг'}) | охотник в ${hunter.lastPortal.bfsTiles} кл.`);
        }
        sonar.emit(map, player.x, player.y, {
          rays: 72, maxDist: running ? 260 : 195, speed: 400, r: 220, g: 210, b: 255, strength: 0.85,
        });
        hunter.hear(player.x, player.y, running ? 16 : 12, false);
      } else if (running) {
        sonar.emit(map, player.x, player.y, {
          rays: 56, maxDist: 210, speed: 380, r: 255, g: 183, b: 3, strength: 0.72,
        });
        hunter.hear(player.x, player.y, 13, false);
      } else {
        sonar.emit(map, player.x, player.y, {
          rays: 28, maxDist: 64, speed: 220, r: 92, g: 225, b: 230, strength: 0.3, bounce: false,
        });
        hunter.hear(player.x, player.y, 2.0, false);
      }
    }
  }

  // Pick up dropped bolts
  for (let i = droppedBolts.length - 1; i >= 0; i--) {
    const db = droppedBolts[i];
    if (Math.hypot(player.x - db.x, player.y - db.y) < 18) {
      droppedBolts.splice(i, 1);
      boltsLeft++;
      audio.boltPickup();
      updateHud();
    }
  }

  // Flying decoy bolts
  for (let i = flyingBolts.length - 1; i >= 0; i--) {
    const b = flyingBolts[i];
    const nx = b.x + b.vx * dt;
    const ny = b.y + b.vy * dt;
    b.life -= dt;

    let hitCocoon = false;
    for (let j = 0; j < map.cocoons.length; j++) {
      const cc = map.cocoons[j];
      if (cc.state === 'idle' && Math.hypot(nx - cc.x, ny - cc.y) < 18) {
        triggerCocoon(cc, true);
        hitCocoon = true;
        break;
      }
    }

    if (hitCocoon || isWall(map, Math.floor(nx / TILE), Math.floor(ny / TILE)) || b.life <= 0) {
      const bPortal = getPortalInfo(map, player.x, player.y, b.x, b.y);
      audio.boltClang(player.x, bPortal.portalX, bPortal.los, bPortal.bfsTiles);
      sonar.emit(map, b.x, b.y, {
        rays: 128, maxDist: 330, speed: 440, r: 255, g: 183, b: 3, strength: 1.0,
      });
      replay.events.push({ idx: replay.playerPath.length - 1, x: b.x, y: b.y, color: '#fbbf24' });
      droppedBolts.push({ x: b.x, y: b.y });
      if (bot.observeBoltImpact) bot.observeBoltImpact(map, b.x, b.y);
      if (!hitCocoon) {
        const reaction = hunter.hearBolt(b.x, b.y, b.throwX, b.throwY, player, audio, sonar);
        if (bot.notifyBoltReaction) bot.notifyBoltReaction(reaction, b.x, b.y);
        logEvent(`БОЛТ ${cellStr(b.throwX, b.throwY)}→${cellStr(b.x, b.y)} | реакция: ${reaction}`);
        if (reaction === 'adapted') {
          statusLbl.textContent = 'ОН ВЫЧИСЛИЛ, ОТКУДА БРОШЕН БОЛТ!';
          statusLbl.style.color = '#fb923c';
        } else if (reaction === 'ignored') {
          statusLbl.textContent = 'БОЛТ НЕ СРАБОТАЛ — СИРЕНА!';
          statusLbl.style.color = '#ff2a4b';
        }
      }
      flyingBolts.splice(i, 1);
    } else {
      b.x = nx;
      b.y = ny;
    }
  }

  // Escape check
  if (map.exit.open && Math.hypot(player.x - map.exit.x, player.y - map.exit.y) < 22) {
    mode = 'sector_clear';
    const clearedDepth = sectorIdx + 1;
    if (clearedDepth > bestDepth) {
      bestDepth = clearedDepth;
      localStorage.setItem(BEST_DEPTH_KEY, String(bestDepth));
    }
    const rank = computeRank();
    overlay.style.background = 'rgba(4, 5, 8, 0.42)';
    startReplay(true); // Full map revealed on WIN!
    const statsHtml = `
      <span>Ранг: <strong style="color:#5ce1e6">${rank}</strong></span>
      <span>Время: <strong>${elapsed.toFixed(1)}с</strong></span>
      <span>Пингов: <strong>${pingCount}</strong></span>
      <span>Тревог: <strong>${hunter.alarms}</strong></span>
      <span>Коконов: <strong>${cocoonBlasts}</strong></span>
      <span>Обманов: <strong>${hunter.boltsFooled}</strong></span>
    `;
    logEvent(`ВЫХОД! Сектор ${clearedDepth} пройден за ${elapsed.toFixed(1)}с | Ранг ${rank}`);
    lastReport = buildFullReport(`ПОБЕДА | Сектор ${clearedDepth} | Ранг: ${rank}`);
    runLog = [...runLog, `--- Сектор ${clearedDepth} (${map.seed}) · ${elapsed.toFixed(1)}с · Ранг ${rank} ---`, ...sectorLog];
    showOverlay(
      `SEED: ${map.seed} · РЕПЛЕЙ МАРШРУТА`,
      `СЕКТОР ${clearedDepth} ПРОЙДЕН`,
      `Следующий этаж сгенерируется заново с новым маршрутом хищника.`,
      `Спуститься ниже →`,
      '#34d399',
      statsHtml,
      true,
      false,
      true
    );
    return;
  }

  sonar.update(dt, now, map, player, moving, hunter, () => {
    logEvent(`КОНТР-ПИНГ ЗАСЁК ИГРОКА ${cellStr(player.x, player.y)}!`);
    hunter.hear(player.x, player.y, 99, true);
    shake = 7;
  });

  hunter.update(dt, player, audio, sonar, now, () => {
    mode = 'lose';
    shake = 14;
    overlay.style.background = 'rgba(4, 5, 8, 0.42)';
    startReplay(false); // NO map spoilers on death!
    const statsHtml = `
      <span>Глубина: <strong>${sectorIdx + 1}</strong></span>
      <span>Время: <strong>${elapsed.toFixed(1)}с</strong></span>
      <span>Пингов: <strong>${pingCount}</strong></span>
      <span>Тревог: <strong>${hunter.alarms}</strong></span>
      <span>Коконов: <strong>${cocoonBlasts}</strong></span>
    `;
    logEvent(`ПОЙМАН на ${cellStr(player.x, player.y)} | охотник ${cellStr(hunter.x, hunter.y)} (${hunter.state})`);
    lastReport = buildFullReport(`ПОРАЖЕНИЕ | Сектор ${sectorIdx + 1} | Рубильники: ${map.switches.filter((s) => s.active).length}/${map.switches.length}`);
    showOverlay(
      `SEED: ${map.seed} · ТОЛЬКО РАЗВЕДАННАЯ КАРТА`,
      'ПОЙМАН',
      'Болт бросай на ПКМ или F (цель — кольцо курсора). E — только рубильник.',
      'Повторить этот сектор',
      '#ff2a4b',
      statsHtml,
      false,
      true,
      true
    );
  });

  if (hunter.state !== prevHunterState) {
    if (hunter.state === 'windup') {
      logEvent(`ЗАМАХ охотника! (дистанция ${Math.round(Math.hypot(hunter.x - player.x, hunter.y - player.y))}px)`);
      if (bot.notifyHunterSound) bot.notifyHunterSound(player.x, player.y, hunter.lastPortal.portalX, hunter.lastPortal.portalY, 1, 'windup');
    } else if (hunter.state === 'recover') {
      logEvent(`ПРОМАХ охотника! Игрок увернулся`);
    } else if (hunter.state === 'listen') {
      logEvent(`ПРОСЛУШКА ${cellStr(hunter.x, hunter.y)} (${hunter.lastPortal.bfsTiles} кл. до тебя)`);
      if (bot.notifyHunterSound) bot.notifyHunterSound(player.x, player.y, hunter.lastPortal.portalX, hunter.lastPortal.portalY, hunter.lastPortal.bfsTiles, 'listen');
    } else if (hunter.state === 'pause') {
      logEvent(`ОХОТНИК РАСКУСИЛ БОЛТ!`);
    }
    prevHunterState = hunter.state;
  }
  // Feed continuous honest proximity step/counter-ping alerts to RNN auditory memory
  if (bot.notifyHunterSound && hunter.lastPortal.bfsTiles >= 0 && hunter.lastPortal.bfsTiles <= 14) {
    if (hunter.state === 'search') {
      bot.notifyHunterSound(player.x, player.y, hunter.lastPortal.portalX, hunter.lastPortal.portalY, hunter.lastPortal.bfsTiles, 'ping');
    } else if (Math.random() < dt * 2.2) {
      bot.notifyHunterSound(player.x, player.y, hunter.lastPortal.portalX, hunter.lastPortal.portalY, hunter.lastPortal.bfsTiles, 'step');
    }
  }

  if (hunter.lastPortal.bfsTiles >= 0 && hunter.lastPortal.bfsTiles <= 8) {
    const intensity = Math.max(0.15, 1 - hunter.lastPortal.bfsTiles / 8);
    hbTimer -= dt;
    if (hbTimer <= 0) {
      hbTimer = Math.max(0.32, 0.98 - intensity * 0.62);
      audio.heartbeat(intensity);
    }
  }

  updateHud();
}

function updateMouseWorld(e) {
  const rect = canvas.getBoundingClientRect();
  mouseWorld.x = (e.clientX - rect.left - offX) / scale;
  mouseWorld.y = (e.clientY - rect.top - offY) / scale;
}

// Global capture-phase contextmenu blocker (stops Edge Save Page / Screenshot menu completely!)
const blockContextMenu = (e) => {
  e.preventDefault();
  e.stopPropagation();
  keys = {}; // Prevent sticky Shift/WASD if browser ever steals focus
  return false;
};
window.addEventListener('contextmenu', blockContextMenu, true);
document.addEventListener('contextmenu', blockContextMenu, true);
window.addEventListener('blur', () => { keys = {}; });
document.addEventListener('visibilitychange', () => { if (document.hidden) keys = {}; });

canvas.addEventListener('pointermove', updateMouseWorld);
canvas.addEventListener('mousedown', (e) => {
  if (e.button === 2) e.preventDefault();
}, true);
canvas.addEventListener('pointerdown', (e) => {
  audio.unlock();
  updateMouseWorld(e);
  if (mode !== 'playing') return;
  if (e.button === 2) {
    e.preventDefault();
    throwBolt();
  } else {
    doPing();
  }
});

window.addEventListener('keydown', (e) => {
  keys[e.code] = true;
  if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code)) {
    e.preventDefault();
  }
  if (e.code === 'Space') {
    audio.unlock();
    if (mode === 'idle') loadSector(sectorIdx, true);
    else if (mode === 'lose' && overlayLock <= 0) loadSector(sectorIdx, true, replay.revealFull ? randomSeed() : null);
    else if (mode === 'sector_clear' && overlayLock <= 0) loadSector(sectorIdx + 1, true);
    else if (mode === 'playing') doPing();
  } else if (e.code === 'KeyF') {
    audio.unlock();
    throwBolt();
  } else if (e.code === 'KeyH') {
    showHunterBrain = !showHunterBrain;
    updateHud();
  } else if (e.code === 'KeyR') {
    audio.unlock();
    loadSector(sectorIdx, true, randomSeed());
  }
});
window.addEventListener('keyup', (e) => { keys[e.code] = false; });

ovCopyBtn.addEventListener('click', async () => {
  if (!lastReport) return;
  try {
    await navigator.clipboard.writeText(lastReport);
    ovCopyBtn.textContent = 'Скопировано ✓';
  } catch {
    prompt('Скопируй отчёт:', lastReport);
  }
});

ovBtn.addEventListener('click', () => {
  audio.unlock();
  if (mode === 'sector_clear') loadSector(sectorIdx + 1, true);
  else if (mode === 'lose' && replay.revealFull) loadSector(sectorIdx, true, randomSeed());
  else loadSector(sectorIdx, true);
});

ovRevealBtn.addEventListener('click', () => {
  replay.revealFull = true;
  ovRevealBtn.style.display = 'none';
  ovTag.textContent = `SEED: ${map.seed} · ПОЛНАЯ КАРТА РАСКРЫТА`;
  ovBtn.textContent = 'Новый сектор (другой сид)';
});

ovRetryBtn.addEventListener('click', () => {
  audio.unlock();
  loadSector(sectorIdx, true);
});

hunterBtn.addEventListener('click', () => {
  hunterMode = hunterMode === 'bayes' ? 'fsm' : 'bayes';
  localStorage.setItem('blind-sonar-hunter-mode', hunterMode);
  audio.unlock();
  loadSector(sectorIdx, mode === 'playing');
  updateHud();
});

botBtn.addEventListener('click', () => {
  botEnabled = !botEnabled;
  if (botEnabled) {
    if (slamWeights) {
      bot = new SlamBotController(slamWeights);
      if (bot.resetMemory) bot.resetMemory();
      if (bot.observeSpawnWave) bot.observeSpawnWave(map, player.x, player.y);
    } else if (rnnWeights) {
      bot = new RnnBotController(rnnWeights);
      if (bot.resetMemory) bot.resetMemory();
      const g0 = map.switches.find((s) => !s.active) || map.exit;
      bot.notifyGoal(player.x, player.y, g0.x, g0.y, 1.0);
    } else {
      try {
        const savedRaw = JSON.parse(localStorage.getItem('blind-sonar-raw-champion') || 'null');
        if (validateRawChampion(savedRaw)) {
          bot = new RawBotController(savedRaw.weights);
          botMeta = `RAW Gen ${savedRaw.gen}`;
        } else {
          bot = new BotController(botWeights);
        }
      } catch {
        bot = new BotController(botWeights);
      }
    }
  }
  botBtn.textContent = botEnabled ? `Бот: вкл${botMeta ? ` (${botMeta})` : ''}` : 'Бот: выкл';
  botBtn.style.borderColor = botEnabled ? 'rgba(92, 225, 230, 0.85)' : 'rgba(148, 163, 184, 0.25)';
  botBtn.style.color = botEnabled ? '#5ce1e6' : '#e2e8f0';
  if (botEnabled && mode !== 'playing') {
    audio.unlock();
    loadSector(sectorIdx, true);
  }
});

sndBtn.addEventListener('click', () => {
  audio.enabled = !audio.enabled;
  sndBtn.textContent = audio.enabled ? 'Звук: вкл' : 'Звук: выкл';
});

resetBtn.addEventListener('click', () => {
  audio.unlock();
  loadSector(sectorIdx, true, randomSeed());
});

window.addEventListener('resize', resize);
resize();
loadSector(0, false, randomSeed());

let lastTs = performance.now();
function loop(nowMs) {
  const dt = Math.min(0.05, (nowMs - lastTs) / 1000);
  lastTs = nowMs;
  const nowSec = nowMs / 1000;
  update(dt, nowSec);
  renderScene(ctx, cw, ch, {
    map, player, hunter, sonar, bolts: flyingBolts, droppedBolts,
    now: nowSec, shake, jamTimer, replay, mode, mouseWorld, boltsLeft,
    slamBot: botEnabled && bot && bot.fog ? bot : null,
    showHunterBrain,
  });
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
