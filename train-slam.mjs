import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import {
  SLAM_IN, SLAM_H, SLAM_OUT,
  SLAM_W_REC_OFFSET, SLAM_B_H_OFFSET, SLAM_W_OUT_OFFSET, SLAM_B_OUT_OFFSET,
  SLAM_PARAM_COUNT, packSlamChampion,
} from './src/slam-bot.js';

const OUT_PATH = path.resolve('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/slam-weights.json');
const WORKER_FILE = path.resolve('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/slam-worker.mjs');

const NUM_WORKERS = Math.max(1, Math.min(16, os.availableParallelism() - 1));
const PAIRS = 32; // 64 mirror-evaluated agents per generation
const BETA1 = 0.9, BETA2 = 0.999, EPS_ADAM = 1e-8;
const WEIGHT_DECAY = 0.003;

// Stage curriculum per Neon's blueprint (cosine LR & sigma decay inside each stage!)
const STAGES = [
  { name: 'S0_NAV', budget: 90,  sigmaStart: 0.12, sigmaEnd: 0.040, lrStart: 0.045, lrEnd: 0.015, hunterMode: 'off',    evalEvery: 15 },
  { name: 'S1_STL', budget: 200, sigmaStart: 0.08, sigmaEnd: 0.025, lrStart: 0.030, lrEnd: 0.008, hunterMode: 'normal', evalEvery: 20 },
  { name: 'S2_HRD', budget: 320, sigmaStart: 0.06, sigmaEnd: 0.015, lrStart: 0.025, lrEnd: 0.004, hunterMode: 'normal', evalEvery: 25 },
];

// Larger, S2/S3-biased validation set (Val-90) to eliminate noisy selection overfitting!
// (Separate from both training batches AND independent Test-60 / Test-90!)
const VAL_S1 = Array.from({ length: 20 }, (_, i) => [0, `V1_${i}A`]);
const VAL_S2 = Array.from({ length: 35 }, (_, i) => [1, `V2_${i}B`]);
const VAL_S3 = Array.from({ length: 35 }, (_, i) => [2, `V3_${i}C`]);
const VAL_ALL = [...VAL_S1, ...VAL_S2, ...VAL_S3];
const VAL_TOTAL = VAL_ALL.length;

function cosineLerp(a, b, p) {
  const t = Math.max(0, Math.min(1, p));
  return b + 0.5 * (a - b) * (1 + Math.cos(Math.PI * t));
}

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
  for (let i = 0; i < SLAM_PARAM_COUNT; i += 2) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    out[i] = mag * Math.cos(2.0 * Math.PI * u2);
    if (i + 1 < SLAM_PARAM_COUNT) out[i + 1] = mag * Math.sin(2.0 * Math.PI * u2);
  }
}

function centeredRanks(values) {
  const n = values.length;
  const idx = values.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const out = new Float32Array(n);
  for (let r = 0; r < n; r++) out[idx[r].i] = r / (n - 1) - 0.5;
  return out;
}

const workers = Array.from({ length: NUM_WORKERS }, () => new Worker(WORKER_FILE));
let nextJobId = 1;
const pending = new Map();
for (const w of workers) {
  w.on('message', (msg) => {
    const cb = pending.get(msg.jobId);
    if (cb) { pending.delete(msg.jobId); cb(msg); }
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
  const jobs = VAL_ALL.map((spec) => ({
    noiseSeed: 0, sign: 0, sigma: 0, batchSpecs: [spec], hunterMode: 'normal',
  }));
  const res = await runJobs(jobs);
  let sWins = [0, 0, 0], swTot = 0, fitTot = 0, caughts = 0, ccTot = 0, boltsTot = 0, pingsTot = 0;
  for (let i = 0; i < res.length; i++) {
    fitTot += res[i].fitness;
    swTot += res[i].swSum;
    caughts += res[i].caughts;
    ccTot += res[i].ccSum;
    boltsTot += res[i].boltSum;
    pingsTot += res[i].pingSum;
    if (res[i].wins > 0) sWins[VAL_ALL[i][0]]++;
  }
  const wins = sWins[0] + sWins[1] + sWins[2];
  return {
    wins, total: VAL_TOTAL, pct: Math.round((wins / VAL_TOTAL) * 100),
    sWins, swTot, caughts, ccTot, boltsTot, pingsTot,
    avgFit: Math.round(fitTot / VAL_TOTAL),
  };
}

function makeBatch(stageIdx, gen) {
  if (stageIdx === 0) {
    return [[0, `N${gen}_0`], [0, `N${gen}_1`], [0, `N${gen}_2`], [0, `N${gen}_3`]];
  }
  if (stageIdx === 1) {
    return [[0, `T${gen}_0`], [0, `T${gen}_1`], [1, `T${gen}_2`], [1, `T${gen}_3`], [1, `T${gen}_4`], [1, `T${gen}_5`]];
  }
  return [[0, `H${gen}_0`], [1, `H${gen}_1`], [1, `H${gen}_2`], [2, `H${gen}_3`], [2, `H${gen}_4`], [2, `H${gen}_5`]];
}

const theta = new Float32Array(SLAM_PARAM_COUNT);
const initRng = mulberry32(20261227);
const gauss = () => {
  const u1 = Math.max(1e-7, initRng());
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * initRng());
};
// Proper Xavier init (std = 1 / sqrt(fanIn)) + slight ping bias (+0.05) so Gen 0 explores all actions!
const stdIn = 1 / Math.sqrt(SLAM_IN);
const stdH = 1 / Math.sqrt(SLAM_H);
for (let i = 0; i < SLAM_W_REC_OFFSET; i++) theta[i] = gauss() * stdIn;
for (let i = SLAM_W_REC_OFFSET; i < SLAM_B_H_OFFSET; i++) theta[i] = gauss() * stdH;
for (let i = SLAM_W_OUT_OFFSET; i < SLAM_B_OUT_OFFSET; i++) theta[i] = gauss() * stdH;
theta[SLAM_B_OUT_OFFSET + 2] = 0.05; // ping logit ~50% active on Gen 0
theta[SLAM_B_OUT_OFFSET + 3] = 0.0;  // bolt logit (~20-30% active vs >0.25)

const thetaEma = new Float32Array(theta);
const EMA_BETA = 0.88;
const mAdam = new Float32Array(SLAM_PARAM_COUNT);
const vAdam = new Float32Array(SLAM_PARAM_COUNT);
const grad = new Float32Array(SLAM_PARAM_COUNT);
const epsBuf = new Float32Array(SLAM_PARAM_COUNT);

let stageIdx = 0;
let stageGen = 0;
let stagePassStreak = 0;
let adamStep = 0;
let bestPct = -1;
let bestAvgFit = -1e9;
let bestMeta = null;
let totalGen = 0;
const MAX_TOTAL_GEN = STAGES.reduce((s, st) => s + st.budget, 0);
const t0 = Date.now();

console.log(`=== SLAM+RNN V4 (sharp evade switch, sw-abort, cocoon crackle+guard, Val-90, EMA) | ${NUM_WORKERS} workers | 18→16→5 (${SLAM_PARAM_COUNT} весов) ===`);
const h0 = await evaluateHoldout(thetaEma);
console.log(`Gen   0 [${STAGES[0].name}] (0.0s) | VAL90=${h0.wins}/${VAL_TOTAL} (${h0.pct}%) [S1:${h0.sWins[0]}/20 S2:${h0.sWins[1]}/35 S3:${h0.sWins[2]}/35] avgFit=${h0.avgFit} sw=${h0.swTot} caught=${h0.caughts} cc=${h0.ccTot}`);

while (totalGen < MAX_TOTAL_GEN) {
  totalGen++;
  stageGen++;
  adamStep++;
  const st = STAGES[stageIdx];
  const p = Math.min(1, stageGen / st.budget);
  const sigma = cosineLerp(st.sigmaStart, st.sigmaEnd, p);
  const lr = cosineLerp(st.lrStart, st.lrEnd, p);
  const batchSpecs = makeBatch(stageIdx, totalGen);

  broadcastTheta(theta);
  const seeds = [];
  const jobs = [];
  for (let i = 0; i < PAIRS; i++) {
    const ns = ((totalGen * 7919 + i * 104729 + 31) >>> 0) || 1;
    seeds.push(ns);
    jobs.push({ noiseSeed: ns, sign: +1, sigma, batchSpecs, hunterMode: st.hunterMode });
    jobs.push({ noiseSeed: ns, sign: -1, sigma, batchSpecs, hunterMode: st.hunterMode });
  }

  const results = await runJobs(jobs);
  const fits = results.map((r) => r.fitness);
  const ranks = centeredRanks(fits);

  grad.fill(0);
  const scaleG = 1 / (PAIRS * sigma);
  for (let i = 0; i < PAIRS; i++) {
    const adv = ranks[i * 2] - ranks[i * 2 + 1];
    reconstructNoise(seeds[i], epsBuf);
    for (let k = 0; k < SLAM_PARAM_COUNT; k++) grad[k] += adv * epsBuf[k];
  }

  const bc1 = 1 - Math.pow(BETA1, adamStep);
  const bc2 = 1 - Math.pow(BETA2, adamStep);
  for (let k = 0; k < SLAM_PARAM_COUNT; k++) {
    const g = grad[k] * scaleG - WEIGHT_DECAY * theta[k];
    mAdam[k] = BETA1 * mAdam[k] + (1 - BETA1) * g;
    vAdam[k] = BETA2 * vAdam[k] + (1 - BETA2) * g * g;
    const mHat = mAdam[k] / bc1;
    const vHat = vAdam[k] / bc2;
    theta[k] += (lr * mHat) / (Math.sqrt(vHat) + EPS_ADAM);
    thetaEma[k] = EMA_BETA * thetaEma[k] + (1 - EMA_BETA) * theta[k];
  }

  const stageDone = stageGen >= st.budget;
  if (stageGen % st.evalEvery === 0 || stageDone || totalGen === MAX_TOTAL_GEN) {
    // Evaluate smoothed EMA weights (reduces noisy generation spikes!)
    const h = await evaluateHoldout(thetaEma);
    const secs = ((Date.now() - t0) / 1000).toFixed(1);
    let note = '';

    if (h.pct > bestPct || (h.pct === bestPct && h.avgFit > bestAvgFit)) {
      bestPct = h.pct;
      bestAvgFit = h.avgFit;
      bestMeta = {
        gen: totalGen, stage: st.name,
        valPct: h.pct, valWins: h.wins, valTotal: VAL_TOTAL,
        holdoutPct: h.pct,
        sWins: h.sWins, avgFit: h.avgFit, caughts: h.caughts, ccTot: h.ccTot,
        boltsTot: h.boltsTot, pingsTot: h.pingsTot,
      };
      fs.writeFileSync(OUT_PATH, JSON.stringify(packSlamChampion(thetaEma, bestMeta), null, 2));
      note += ' ★ SAVED(EMA)';
    }

    // Curriculum promotion (2 consecutive Val-90 passes OR budget exhausted)
    const curStageIdx = stageIdx;
    let promoted = false;
    if (stageIdx === 0) {
      if (h.sWins[0] >= 10) { // >= 50% on Val-S1 (10/20)
        stagePassStreak++;
        if (stagePassStreak >= 2) promoted = true;
      } else stagePassStreak = 0;
      if (promoted || stageDone) {
        stageIdx = 1; stageGen = 0; stagePassStreak = 0; adamStep = 0;
        mAdam.fill(0); vAdam.fill(0);
        thetaEma.set(theta);
        note += promoted ? ' ➔ S1_STL (PASSED!)' : ' ➔ S1_STL (budget)';
      }
    } else if (stageIdx === 1) {
      if (h.sWins[0] + h.sWins[1] >= 40) { // >= 72% on S1+S2 (40/55)
        stagePassStreak++;
        if (stagePassStreak >= 2) promoted = true;
      } else stagePassStreak = 0;
      if (promoted || stageDone) {
        stageIdx = 2; stageGen = 0; stagePassStreak = 0; adamStep = 0;
        mAdam.fill(0); vAdam.fill(0);
        thetaEma.set(theta);
        note += promoted ? ' ➔ S2_HRD (PASSED!)' : ' ➔ S2_HRD (budget)';
      }
    }

    console.log(
      `Gen ${String(totalGen).padStart(3)} [${st.name}] (${secs}s) σ=${sigma.toFixed(3)} lr=${lr.toFixed(3)} | ` +
      `VAL90=${h.wins}/${VAL_TOTAL} (${h.pct}%) [S1:${h.sWins[0]}/20 S2:${h.sWins[1]}/35 S3:${h.sWins[2]}/35] ` +
      `fit=${h.avgFit} sw=${h.swTot} caught=${h.caughts} cc=${h.ccTot} p=${h.pingsTot} b=${h.boltsTot}${note}`
    );

    if (curStageIdx === 2 && stageDone) break;
  }
}

for (const w of workers) await w.terminate();
console.log(`\n=== ГОТОВО за ${((Date.now() - t0) / 1000).toFixed(1)}s | Лучший VAL-90 (EMA): ${bestMeta?.valWins}/${VAL_TOTAL} (${bestPct}%) [S1:${bestMeta?.sWins?.[0]}/20 S2:${bestMeta?.sWins?.[1]}/35 S3:${bestMeta?.sWins?.[2]}/35] fit=${bestAvgFit} ===`);
