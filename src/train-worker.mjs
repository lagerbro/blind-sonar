import { parentPort } from 'node:worker_threads';
import {
  createSector,
  surfaceUnderCircle,
  isWall,
  moveCircle,
  bfsDistance,
  TILE,
} from './map.js';
import { HunterAI } from './ai.js';
import { RnnBotController, RNN_PARAM_COUNT } from './rnn-bot.js';

const DT = 0.05;
const MAX_EP_SEC = 56;
const mapCache = new Map();

function getCachedMap(sectorIdx, seed) {
  const k = `${sectorIdx}:${seed}`;
  let m = mapCache.get(k);
  if (!m) {
    if (mapCache.size > 240) mapCache.clear();
    m = createSector(sectorIdx, seed, { headless: true });
    mapCache.set(k, m);
  }
  return m;
}

function cloneEpMap(src) {
  return {
    ...src,
    switches: src.switches.map((s) => ({ ...s, active: false, progress: 0 })),
    exit: { ...src.exit, openProgress: 0, open: false, opening: false },
    cocoons: src.cocoons.map((c) => ({ ...c, state: 'idle', timer: 0 })),
    patrolNodes: src.patrolNodes.map((n) => ({ ...n })),
  };
}

// Fast deterministic Box-Muller from seed (mirrors main thread identically!)
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function reconstructCand(baseTheta, noiseSeed, sign, sigma, out) {
  const rng = mulberry32(noiseSeed);
  for (let i = 0; i < RNN_PARAM_COUNT; i += 2) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const e0 = mag * Math.cos(2.0 * Math.PI * u2);
    const e1 = mag * Math.sin(2.0 * Math.PI * u2);
    out[i] = baseTheta[i] + sign * sigma * e0;
    if (i + 1 < RNN_PARAM_COUNT) out[i + 1] = baseTheta[i + 1] + sign * sigma * e1;
  }
}

function currentGoal(map) {
  for (let i = 0; i < map.switches.length; i++) {
    if (!map.switches[i].active) return map.switches[i];
  }
  return map.exit;
}

function simulateEpisode(weights, mapSrc, hunterMode) {
  const map = cloneEpMap(mapSrc);
  const hunter = new HunterAI(map);
  const bot = new RnnBotController(weights);
  const player = { x: map.playerStart.x, y: map.playerStart.y, r: 9.5, stepDist: 0 };

  const audioHooks = {
    hunterStep(px, info) { bot.notifyHunterSound(px, player.y, info.portalX, info.portalY, info.bfsTiles, false); },
    hunterPing(px, info) { bot.notifyHunterSound(px, player.y, info.portalX, info.portalY, info.bfsTiles, true); },
    hunterWindup(px, portX) { bot.notifyHunterSound(px, player.y, portX, hunter.y, 1, true); },
    hunterAnnoyed(px, info) { bot.notifyHunterSound(px, player.y, info.portalX, info.portalY, info.bfsTiles, false); },
    hunterListenClick(px, info) { bot.notifyHunterSound(px, player.y, info.portalX, info.portalY, info.bfsTiles, false); },
    playerStep() {}, pingClap() {}, boltClang() {},
  };
  const noopSonar = { emit() {} };

  if (hunterMode === 'slow') {
    hunter.map = {
      ...map,
      hunterSpeed: {
        patrol: map.hunterSpeed.patrol * 0.45,
        investigate: map.hunterSpeed.investigate * 0.45,
        chase: map.hunterSpeed.chase * 0.45,
      },
    };
  } else if (hunterMode === 'off') {
    hunter.x = -9999; hunter.y = -9999;
  }

  let bolts = map.startBolts;
  const flyingBolts = [];
  const droppedBolts = [];
  let jamTimer = 0;
  let elapsed = 0;
  let won = false;
  let caught = false;
  let fitness = 0;
  let swDone = 0;
  let stallTimer = 0;

  let gObj = currentGoal(map);
  let startBfs = Math.max(1, bfsDistance(map, player.x, player.y, gObj.x, gObj.y));
  let bestBfs = startBfs;
  let progressCredit = 0; // Capped at 100 per objective!

  bot.notifyGoal(player.x, player.y, gObj.x, gObj.y, 1.0);

  const maxSteps = Math.floor(MAX_EP_SEC / DT);
  for (let st = 0; st < maxSteps && !won && !caught; st++) {
    elapsed += DT;
    if (jamTimer > 0) jamTimer = Math.max(0, jamTimer - DT);

    const act = bot.decide(DT, map, player, hunter, bolts, jamTimer);
    if (bot.wastedBoltFlag) fitness -= 12;
    if (bot.pingedFreshFlag) fitness -= 3;

    if (act.ping) {
      bot.notifyGoal(player.x, player.y, gObj.x, gObj.y, 1.0);
      if (hunterMode !== 'off') hunter.hear(player.x, player.y, 17, false);
      for (let i = 0; i < map.cocoons.length; i++) {
        const cc = map.cocoons[i];
        if (cc.state === 'idle' && Math.hypot(player.x - cc.x, player.y - cc.y) < 3.5 * TILE) {
          cc.state = 'charging'; cc.timer = 0.65;
        }
      }
    }

    const nearSw = map.switches.find((s) => !s.active && Math.hypot(player.x - s.x, player.y - s.y) < 34);
    if (nearSw && act.use) {
      nearSw.progress = Math.min(1, nearSw.progress + DT / 1.8);
      if (hunterMode !== 'off' && st % 5 === 0) hunter.hear(nearSw.x, nearSw.y, 13, false);
      if (nearSw.progress >= 1) {
        nearSw.active = true;
        swDone++;
        fitness += 250; // Switch milestone (strict hierarchy!)
        progressCredit = 0;
        if (hunterMode !== 'off') hunter.hear(nearSw.x, nearSw.y, 20, false);
        if (map.switches.every((s) => s.active)) {
          map.exit.opening = true;
          hunter.frenzy = true;
          if (hunterMode !== 'off') hunter.hear(map.exit.x, map.exit.y, 26, false);
        }
        gObj = currentGoal(map);
        startBfs = Math.max(1, bfsDistance(map, player.x, player.y, gObj.x, gObj.y));
        bestBfs = startBfs;
        stallTimer = 0;
        bot.notifyGoal(player.x, player.y, gObj.x, gObj.y, 1.0);
      }
    }

    if (map.exit.opening && !map.exit.open) {
      map.exit.openProgress = Math.min(1, map.exit.openProgress + DT / 3.4);
      if (map.exit.openProgress >= 1) {
        map.exit.opening = false;
        map.exit.open = true;
        hunter.frenzy = false;
      }
    }

    if (act.bolt && bolts > 0 && act.boltAim) {
      bolts--;
      const dx = act.boltAim.x - player.x, dy = act.boltAim.y - player.y;
      const l = Math.hypot(dx, dy) || 1;
      flyingBolts.push({ x: player.x, y: player.y, tx: player.x, ty: player.y, vx: (dx / l) * 440, vy: (dy / l) * 440, life: 1.4 });
    }

    if (act.ix !== 0 || act.iy !== 0) {
      const l = Math.hypot(act.ix, act.iy);
      const sp = act.running ? 176 : 86;
      moveCircle(map, player, (act.ix / l) * sp * DT, (act.iy / l) * sp * DT, player.r);
      player.stepDist += sp * DT;
      if (hunterMode !== 'off' && player.stepDist >= (act.running ? 36 : 44)) {
        player.stepDist = 0;
        const sf = surfaceUnderCircle(map, player.x, player.y, player.r);
        if (sf === 2) hunter.hear(player.x, player.y, act.running ? 16 : 12, false);
        else if (act.running && sf !== 3) hunter.hear(player.x, player.y, 13, false);
        else if (sf !== 3) hunter.hear(player.x, player.y, 2.0, false);
      }
    }

    for (let i = 0; i < map.cocoons.length; i++) {
      const cc = map.cocoons[i];
      if (cc.state === 'idle') {
        const dp = Math.hypot(player.x - cc.x, player.y - cc.y);
        if (dp < 1.4 * TILE || (act.running && dp < 2.2 * TILE)) { cc.state = 'charging'; cc.timer = 0.65; }
      } else if (cc.state === 'charging') {
        cc.timer -= DT;
        if (cc.timer <= 0) {
          cc.state = 'spent';
          if (Math.hypot(player.x - cc.x, player.y - cc.y) <= 5 * TILE) { jamTimer = 2.5; fitness -= 30; }
          if (hunterMode !== 'off') hunter.hearCocoonBlast(cc.x, cc.y);
        }
      }
    }

    for (let i = flyingBolts.length - 1; i >= 0; i--) {
      const b = flyingBolts[i];
      const nx = b.x + b.vx * DT, ny = b.y + b.vy * DT;
      b.life -= DT;
      if (isWall(map, Math.floor(nx / TILE), Math.floor(ny / TILE)) || b.life <= 0) {
        droppedBolts.push({ x: b.x, y: b.y });
        if (hunterMode !== 'off') hunter.hearBolt(b.x, b.y, b.tx, b.ty, player, audioHooks, noopSonar);
        flyingBolts.splice(i, 1);
      } else { b.x = nx; b.y = ny; }
    }
    for (let i = droppedBolts.length - 1; i >= 0; i--) {
      if (Math.hypot(player.x - droppedBolts[i].x, player.y - droppedBolts[i].y) < 18) {
        droppedBolts.splice(i, 1); bolts++;
      }
    }

    if (map.exit.open && Math.hypot(player.x - map.exit.x, player.y - map.exit.y) < 22) {
      won = true;
      fitness += 700 + 4 * (MAX_EP_SEC - elapsed);
      break;
    }

    if (hunterMode !== 'off') {
      hunter.update(DT, player, audioHooks, noopSonar, elapsed, () => { caught = true; });
    }

    // Strict normalized monotonic BFS progress (MAX +100 per objective — ZERO reward-hacking!)
    const curBfs = bfsDistance(map, player.x, player.y, gObj.x, gObj.y);
    if (curBfs >= 0 && curBfs < bestBfs) {
      const delta = ((bestBfs - curBfs) / startBfs) * 100;
      const grant = Math.min(delta, 100 - progressCredit);
      if (grant > 0) {
        fitness += grant;
        progressCredit += grant;
      }
      bestBfs = curBfs;
      stallTimer = 0;
    } else if (!act.use && bot.counterPingWarn < 0.2) {
      stallTimer += DT;
    }

    if (stallTimer > 14.0) {
      fitness -= 40;
      break;
    }
  }

  if (caught) fitness -= 80;
  return { fitness, won: won ? 1 : 0, swDone };
}

const candBuf = new Float32Array(RNN_PARAM_COUNT);
let cachedTheta = null;

parentPort.on('message', (msg) => {
  if (msg.type === 'setTheta') {
    cachedTheta = new Float32Array(msg.theta);
    return;
  }
  if (msg.type === 'evalJob') {
    const { jobId, noiseSeed, sign, sigma, batchSpecs, hunterMode } = msg;
    const weights = noiseSeed === 0 ? cachedTheta : (reconstructCand(cachedTheta, noiseSeed, sign, sigma, candBuf), candBuf);
    let fitSum = 0, wins = 0, swSum = 0;
    for (let i = 0; i < batchSpecs.length; i++) {
      const [sec, sd] = batchSpecs[i];
      const r = simulateEpisode(weights, getCachedMap(sec, sd), hunterMode);
      fitSum += r.fitness;
      wins += r.won;
      swSum += r.swDone;
    }
    parentPort.postMessage({
      jobId,
      fitness: fitSum / batchSpecs.length,
      wins,
      swSum,
    });
  }
});
