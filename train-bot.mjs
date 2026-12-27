import fs from 'node:fs';
import path from 'node:path';
import {
  createSector,
  surfaceUnderCircle,
  isWall,
  moveCircle,
  getPortalInfo,
  computeBfsField,
  COLS,
  TILE,
} from './src/map.js';
import { HunterAI } from './src/ai.js';
import { BotController, createRandomGenome, GENOME_SIZE } from './src/bot.js';

// Silent stubs for headless simulation (exact same physics & AI!)
const noopAudio = {
  hunterStep() {}, hunterPing() {}, hunterWindup() {}, hunterAnnoyed() {},
  hunterListenClick() {}, playerStep() {}, pingClap() {}, boltClang() {},
};
const noopSonar = { emit() {} };

function simulateRun(weights, sectorIdx, seed, maxSec = 70) {
  const map = createSector(sectorIdx, seed);
  const hunter = new HunterAI(map);
  const bot = new BotController(weights);
  const player = { x: map.playerStart.x, y: map.playerStart.y, r: 9.5, stepDist: 0 };

  let boltsLeft = map.startBolts;
  let flyingBolts = [];
  let droppedBolts = [];
  let jamTimer = 0;
  let elapsed = 0;
  let won = false;
  let caught = false;
  let glassHits = 0;
  let cocoonSelfJams = 0;
  let prevState = hunter.state;
  let dodges = 0;
  let bestGoalDist = 999;

  const dt = 0.05; // 20 Hz fast exact headless sim
  let steps = 0;
  const maxSteps = Math.floor(maxSec / dt);

  while (steps < maxSteps && !won && !caught) {
    steps++;
    elapsed += dt;
    if (jamTimer > 0) jamTimer = Math.max(0, jamTimer - dt);

    const act = bot.decide(dt, map, player, hunter, boltsLeft, jamTimer);

    // Hold E near inactive switch
    const nearSw = map.switches.find((s) => !s.active && Math.hypot(player.x - s.x, player.y - s.y) < 34);
    if (nearSw && act.use) {
      nearSw.progress = Math.min(1, nearSw.progress + dt / 1.8);
      if (Math.floor(steps % 5) === 0) hunter.hear(nearSw.x, nearSw.y, 13, false);
      if (nearSw.progress >= 1) {
        nearSw.active = true;
        hunter.hear(nearSw.x, nearSw.y, 20, false);
        bestGoalDist = 999;
        if (map.switches.every((s) => s.active)) {
          map.exit.opening = true;
          hunter.frenzy = true;
          hunter.hear(map.exit.x, map.exit.y, 26, false);
        }
      }
    }

    // Door opening
    if (map.exit.opening && !map.exit.open) {
      map.exit.openProgress = Math.min(1, map.exit.openProgress + dt / 3.4);
      if (map.exit.openProgress >= 1) {
        map.exit.opening = false;
        map.exit.open = true;
        hunter.frenzy = false;
      }
    }

    // Ping
    if (act.ping) hunter.hear(player.x, player.y, 17, false);

    // Throw bolt
    if (act.bolt && boltsLeft > 0 && act.boltAim) {
      boltsLeft--;
      const dx = act.boltAim.x - player.x;
      const dy = act.boltAim.y - player.y;
      const l = Math.hypot(dx, dy) || 1;
      flyingBolts.push({
        x: player.x, y: player.y, throwX: player.x, throwY: player.y,
        vx: (dx / l) * 440, vy: (dy / l) * 440, life: 1.4,
      });
    }

    // Move
    if (act.ix !== 0 || act.iy !== 0) {
      const l = Math.hypot(act.ix, act.iy);
      const speed = act.running ? 176 : 86;
      const dx = (act.ix / l) * speed * dt;
      const dy = (act.iy / l) * speed * dt;
      moveCircle(map, player, dx, dy, player.r);
      player.stepDist += Math.hypot(dx, dy);
      if (player.stepDist >= (act.running ? 36 : 44)) {
        player.stepDist = 0;
        const surf = surfaceUnderCircle(map, player.x, player.y, player.r);
        if (surf === 2) {
          glassHits++;
          hunter.hear(player.x, player.y, act.running ? 16 : 12, false);
        } else if (act.running && surf !== 3) {
          hunter.hear(player.x, player.y, 13, false);
        } else if (surf !== 3) {
          hunter.hear(player.x, player.y, 2.0, false);
        }
      }
    }

    // Cocoons
    for (const cc of map.cocoons) {
      if (cc.state === 'idle') {
        const dp = Math.hypot(player.x - cc.x, player.y - cc.y);
        if (dp < 1.4 * TILE || (act.running && dp < 2.2 * TILE)) {
          cc.state = 'charging'; cc.timer = 0.65;
        }
      } else if (cc.state === 'charging') {
        cc.timer -= dt;
        if (cc.timer <= 0) {
          cc.state = 'spent';
          if (Math.hypot(player.x - cc.x, player.y - cc.y) <= 5 * TILE) {
            jamTimer = 2.5;
            cocoonSelfJams++;
          }
          hunter.hearCocoonBlast(cc.x, cc.y);
        }
      }
    }

    // Bolts
    for (let i = flyingBolts.length - 1; i >= 0; i--) {
      const b = flyingBolts[i];
      const nx = b.x + b.vx * dt;
      const ny = b.y + b.vy * dt;
      b.life -= dt;
      if (isWall(map, Math.floor(nx / TILE), Math.floor(ny / TILE)) || b.life <= 0) {
        droppedBolts.push({ x: b.x, y: b.y });
        hunter.hearBolt(b.x, b.y, b.throwX, b.throwY, player, noopAudio, noopSonar);
        flyingBolts.splice(i, 1);
      } else {
        b.x = nx; b.y = ny;
      }
    }
    for (let i = droppedBolts.length - 1; i >= 0; i--) {
      if (Math.hypot(player.x - droppedBolts[i].x, player.y - droppedBolts[i].y) < 18) {
        droppedBolts.splice(i, 1);
        boltsLeft++;
      }
    }

    // Escape check
    if (map.exit.open && Math.hypot(player.x - map.exit.x, player.y - map.exit.y) < 22) {
      won = true;
      break;
    }

    hunter.update(dt, player, noopAudio, noopSonar, elapsed, () => { caught = true; });
    if (hunter.state === 'recover' && prevState === 'windup') dodges++;
    prevState = hunter.state;

    // Progress tracking
    if (steps % 10 === 0) {
      const goal = map.switches.find((s) => !s.active) || map.exit;
      const gd = getPortalInfo(map, player.x, player.y, goal.x, goal.y).bfsTiles;
      if (gd >= 0 && gd < bestGoalDist) bestGoalDist = gd;
    }
  }

  const swDone = map.switches.filter((s) => s.active).length;
  let fitness = 0;
  if (won) fitness += 850 + (maxSec - elapsed) * 4;
  fitness += swDone * 320;
  if (bestGoalDist < 100) fitness += Math.max(0, 30 - bestGoalDist) * 8;
  fitness += dodges * 30;
  fitness += hunter.boltsFooled * 25;
  fitness += elapsed * 1.4;
  fitness -= glassHits * 8;
  fitness -= cocoonSelfJams * 45;
  if (caught) fitness -= 160;

  return { fitness, won, caught, elapsed, swDone, dodges, fooled: hunter.boltsFooled };
}

function mutate(parent, rate = 0.14, sigma = 0.28) {
  const child = new Array(GENOME_SIZE);
  for (let i = 0; i < GENOME_SIZE; i++) {
    let v = parent[i];
    if (Math.random() < rate) v += (Math.random() * 2 - 1) * sigma;
    child[i] = Math.max(-2.5, Math.min(2.5, v));
  }
  return child;
}

function crossover(a, b) {
  const child = new Array(GENOME_SIZE);
  for (let i = 0; i < GENOME_SIZE; i++) {
    child[i] = Math.random() < 0.5 ? a[i] : b[i];
  }
  return child;
}

const POP_SIZE = 28;
const GENERATIONS = 16;
const EVAL_SEEDS = [
  [0, 'TRN101'],
  [1, 'TRN202'],
  [2, 'TRN303'],
  [2, '4WKEJE'],
];

let pop = Array.from({ length: POP_SIZE }, () => createRandomGenome());
let bestOverall = null;
let bestFit = -1e9;
const history = [];

console.log(`=== ОБУЧЕНИЕ НЕЙРОСЕТИ (MLP 10→12→5, ${GENOME_SIZE} весов) ===`);
console.log(`Популяция: ${POP_SIZE} | Поколений: ${GENERATIONS} | Сценариев на особь: ${EVAL_SEEDS.length}`);

for (let gen = 1; gen <= GENERATIONS; gen++) {
  const scored = pop.map((genome) => {
    let fitSum = 0, wins = 0, dodges = 0, fooled = 0, timeSum = 0;
    for (const [sec, seed] of EVAL_SEEDS) {
      const res = simulateRun(genome, sec, seed, 68);
      fitSum += res.fitness;
      if (res.won) wins++;
      dodges += res.dodges;
      fooled += res.fooled;
      timeSum += res.elapsed;
    }
    return {
      genome,
      fitness: fitSum / EVAL_SEEDS.length,
      winRate: wins / EVAL_SEEDS.length,
      dodges,
      fooled,
      avgTime: timeSum / EVAL_SEEDS.length,
    };
  });

  scored.sort((a, b) => b.fitness - a.fitness);
  const top = scored[0];
  const avgFit = scored.reduce((s, x) => s + x.fitness, 0) / scored.length;

  if (top.fitness > bestFit) {
    bestFit = top.fitness;
    bestOverall = top;
  }

  history.push({
    gen,
    best: Math.round(top.fitness),
    avg: Math.round(avgFit),
    winRate: Math.round(top.winRate * 100),
  });

  console.log(
    `Gen ${String(gen).padStart(2, ' ')}/${GENERATIONS} | ` +
    `best=${Math.round(top.fitness).toString().padStart(4, ' ')} | ` +
    `avg=${Math.round(avgFit).toString().padStart(4, ' ')} | ` +
    `wins=${Math.round(top.winRate * 100)}% | ` +
    `dodges=${top.dodges} | fooled=${top.fooled} | t=${top.avgTime.toFixed(1)}s`
  );

  // Elitism + crossover + mutation
  const elites = scored.slice(0, 6).map((x) => x.genome);
  const nextPop = elites.slice(0, 3);
  while (nextPop.length < POP_SIZE) {
    const p1 = elites[Math.floor(Math.random() * elites.length)];
    const p2 = elites[Math.floor(Math.random() * elites.length)];
    nextPop.push(mutate(crossover(p1, p2), 0.16, 0.25));
  }
  pop = nextPop;
}

const outPath = path.resolve('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/bot-weights.json');
fs.writeFileSync(outPath, JSON.stringify({
  version: 'v4.3',
  arch: 'MLP 10→12→5',
  trainedGenerations: GENERATIONS,
  bestFitness: Math.round(bestOverall.fitness),
  bestWinRate: Math.round(bestOverall.winRate * 100),
  history,
  weights: bestOverall.genome.map((v) => Math.round(v * 1000) / 1000),
}, null, 2));

console.log(`\n=== ГОТОВО! Лучшие веса сохранены в src/bot-weights.json (winRate=${Math.round(bestOverall.winRate * 100)}%, fit=${Math.round(bestOverall.fitness)}) ===`);
