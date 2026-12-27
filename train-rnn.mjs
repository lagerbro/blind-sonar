import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import { RNN_PARAM_COUNT, packRnnChampion } from './src/rnn-bot.js';

const OUT_PATH = path.resolve('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/rnn-weights.json');
const WORKER_FILE = path.resolve('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/train-worker.mjs');

const NUM_WORKERS = Math.max(1, Math.min(16, os.availableParallelism() - 1));
const PAIRS = 32; // 64 mirror-evaluated agents per generation!
const GENERATIONS = 1200;
const LR = 0.035;
const BETA1 = 0.9, BETA2 = 0.999, EPS_ADAM = 1e-8;
const WEIGHT_DECAY = 0.003;

// Strict independent Holdout-30 (never used in fitness!)
const HOLDOUT_S1 = Array.from({ length: 10 }, (_, i) => [0, `H1_${i}Q`]);
const HOLDOUT_S2 = Array.from({ length: 10 }, (_, i) => [1, `H2_${i}W`]);
const HOLDOUT_S3 = Array.from({ length: 10 }, (_, i) => [2, `H3_${i}E`]);
const HOLDOUT_ALL = [...HOLDOUT_S1, ...HOLDOUT_S2, ...HOLDOUT_S3];

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function reconstructNoise(noiseSeed, out) {
  const rng = mulberry32(noiseSeed);
  for (let i = 0; i < RNN_PARAM_COUNT; i += 2) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    out[i] = mag * Math.cos(2.0 * Math.PI * u2);
    if (i + 1 < RNN_PARAM_COUNT) out[i + 1] = mag * Math.sin(2.0 * Math.PI * u2);
  }
}

function centeredRanks(values) {
  const n = values.length;
  const idx = values.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const out = new Float32Array(n);
  for (let r = 0; r < n; r++) out[idx[r].i] = r / (n - 1) - 0.5;
  return out;
}

// Spawn worker pool
const workers = Array.from({ length: NUM_WORKERS }, () => new Worker(WORKER_FILE));
let nextJobId = 1;
const pending = new Map();

for (const w of workers) {
  w.on('message', (msg) => {
    const cb = pending.get(msg.jobId);
    if (cb) {
      pending.delete(msg.jobId);
      cb(msg);
    }
  });
}

function broadcastTheta(thetaArr) {
  const buf = Array.from(thetaArr);
  for (const w of workers) w.postMessage({ type: 'setTheta', theta: buf });
}

function runJobs(jobs) {
  return Promise.all(
    jobs.map((job, idx) => new Promise((resolve) => {
      const jobId = nextJobId++;
      pending.set(jobId, resolve);
      workers[idx % NUM_WORKERS].postMessage({ type: 'evalJob', jobId, ...job });
    }))
  );
}

async function evaluateHoldout(thetaArr) {
  broadcastTheta(thetaArr);
  const jobs = HOLDOUT_ALL.map((spec) => ({
    noiseSeed: 0, sign: 0, sigma: 0, batchSpecs: [spec], hunterMode: 'normal',
  }));
  const res = await runJobs(jobs);
  let sWins = [0, 0, 0], swTot = 0, fitTot = 0;
  for (let i = 0; i < res.length; i++) {
    fitTot += res[i].fitness;
    swTot += res[i].swSum;
    if (res[i].wins > 0) sWins[HOLDOUT_ALL[i][0]]++;
  }
  const wins = sWins[0] + sWins[1] + sWins[2];
  return { wins, total: 30, pct: Math.round((wins / 30) * 100), sWins, swTot, avgFit: Math.round(fitTot / 30) };
}

// Initialize theta
const theta = new Float32Array(RNN_PARAM_COUNT);
const initRng = mulberry32(133742);
for (let i = 0; i < RNN_PARAM_COUNT; i++) theta[i] = (initRng() * 2 - 1) * 0.18;

const mAdam = new Float32Array(RNN_PARAM_COUNT);
const vAdam = new Float32Array(RNN_PARAM_COUNT);
const grad = new Float32Array(RNN_PARAM_COUNT);
const epsBuf = new Float32Array(RNN_PARAM_COUNT);

let stage = 0; // 0=NAV, 1=STL, 2=HRD (gated by Holdout performance!)
let stagePassStreak = 0;
let adamStep = 0;
let sigma = 0.14;
let bestPct = -1;
let bestAvgFit = -1e9;
const t0 = Date.now();

console.log(`=== MULTI-THREAD OpenAI-ES + Adam | ${NUM_WORKERS} workers | APSP+2D DDA | RNN 24→12→5 (${RNN_PARAM_COUNT} весов) ===`);
console.log(`Поколений: ${GENERATIONS} | Пар: ${PAIRS} (64 особи) | Чистый фитнес (БЕЗ бонуса исследования!)`);

const initH = await evaluateHoldout(theta);
console.log(`Gen   0 [NAV] (0.0s) | HOLDOUT=${initH.wins}/30 (${initH.pct}%) [S1:${initH.sWins[0]} S2:${initH.sWins[1]} S3:${initH.sWins[2]}] avgFit=${initH.avgFit} sw=${initH.swTot}`);

for (let gen = 1; gen <= GENERATIONS; gen++) {
  adamStep++;
  let batchSpecs, hunterMode;
  if (stage === 0) {
    hunterMode = 'slow';
    batchSpecs = [[0, `N${gen}_0`], [0, `N${gen}_1`], [0, `N${gen}_2`]];
  } else if (stage === 1) {
    hunterMode = 'normal';
    batchSpecs = [[0, `T${gen}_0`], [1, `T${gen}_1`], [1, `T${gen}_2`], [1, `T${gen}_3`]];
  } else {
    hunterMode = 'normal';
    batchSpecs = [[0, `H${gen}_0`], [1, `H${gen}_1`], [2, `H${gen}_2`], [2, `H${gen}_3`]];
  }

  broadcastTheta(theta);
  const seeds = [];
  const jobs = [];
  for (let p = 0; p < PAIRS; p++) {
    const ns = ((gen * 7919 + p * 104729 + 17) >>> 0) || 1;
    seeds.push(ns);
    jobs.push({ noiseSeed: ns, sign: +1, sigma, batchSpecs, hunterMode });
    jobs.push({ noiseSeed: ns, sign: -1, sigma, batchSpecs, hunterMode });
  }

  const results = await runJobs(jobs);
  const fits = results.map((r) => r.fitness);
  const ranks = centeredRanks(fits);

  grad.fill(0);
  const scaleG = 1 / (PAIRS * sigma);
  for (let p = 0; p < PAIRS; p++) {
    const adv = ranks[p * 2] - ranks[p * 2 + 1];
    reconstructNoise(seeds[p], epsBuf);
    for (let i = 0; i < RNN_PARAM_COUNT; i++) grad[i] += adv * epsBuf[i];
  }

  const bc1 = 1 - Math.pow(BETA1, adamStep);
  const bc2 = 1 - Math.pow(BETA2, adamStep);
  for (let i = 0; i < RNN_PARAM_COUNT; i++) {
    const g = grad[i] * scaleG - WEIGHT_DECAY * theta[i];
    mAdam[i] = BETA1 * mAdam[i] + (1 - BETA1) * g;
    vAdam[i] = BETA2 * vAdam[i] + (1 - BETA2) * g * g;
    const mHat = mAdam[i] / bc1;
    const vHat = vAdam[i] / bc2;
    theta[i] += (LR * mHat) / (Math.sqrt(vHat) + EPS_ADAM);
  }

  sigma = Math.max(0.065, sigma * 0.9985);

  if (gen % 60 === 0 || gen === GENERATIONS) {
    const h = await evaluateHoldout(theta);
    const secs = ((Date.now() - t0) / 1000).toFixed(1);
    const stName = stage === 0 ? 'NAV' : stage === 1 ? 'STL' : 'HRD';
    let note = '';

    if (h.pct > bestPct || (h.pct === bestPct && h.avgFit > bestAvgFit)) {
      bestPct = h.pct;
      bestAvgFit = h.avgFit;
      fs.writeFileSync(OUT_PATH, JSON.stringify(packRnnChampion(theta, {
        gen, stage: stName, holdoutPct: h.pct, holdoutWins: h.wins, holdoutTotal: 30, sWins: h.sWins, avgFit: h.avgFit,
      }), null, 2));
      note += ' ★ SAVED';
    }

    // Gated Curriculum transitions with Adam + sigma reset!
    if (stage === 0) {
      if (h.sWins[0] >= 7) { // >= 70% on Holdout-S1
        stagePassStreak++;
        if (stagePassStreak >= 2) {
          stage = 1; stagePassStreak = 0; adamStep = 0;
          mAdam.fill(0); vAdam.fill(0); sigma = 0.08;
          note += ' ➔ STAGE 1 (STL)';
        }
      } else stagePassStreak = 0;
    } else if (stage === 1) {
      if (h.sWins[0] + h.sWins[1] >= 12) { // >= 60% on Holdout S1+S2
        stagePassStreak++;
        if (stagePassStreak >= 2) {
          stage = 2; stagePassStreak = 0; adamStep = 0;
          mAdam.fill(0); vAdam.fill(0); sigma = 0.07;
          note += ' ➔ STAGE 2 (HRD)';
        }
      } else stagePassStreak = 0;
    }

    console.log(
      `Gen ${String(gen).padStart(3)} [${stName}] (${secs}s) | ` +
      `HOLDOUT=${h.wins}/30 (${h.pct}%) [S1:${h.sWins[0]} S2:${h.sWins[1]} S3:${h.sWins[2]}] ` +
      `avgFit=${h.avgFit} sw=${h.swTot}${note}`
    );
  }
}

for (const w of workers) await w.terminate();
console.log(`\n=== ГОТОВО за ${((Date.now() - t0) / 1000).toFixed(1)}s | Лучший Holdout: ${bestPct}% (avgFit=${bestAvgFit}) ===`);
