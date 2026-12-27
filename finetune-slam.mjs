import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import { SLAM_PARAM_COUNT, packSlamChampion, validateSlamChampion } from './src/slam-bot.js';

const BASE_PATH = path.resolve('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/slam-weights.json');
const OUT_PATH = path.resolve('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/slam-weights-ft.json');
const WORKER_FILE = path.resolve('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/slam-ft-worker.mjs');

const NUM_WORKERS = Math.max(1, Math.min(16, os.availableParallelism() - 1));
const PAIRS = 32; // 64 mirror-evaluated agents
const GENS = 180;
const SIGMA_START = 0.030, SIGMA_END = 0.008;
const LR_START = 0.010, LR_END = 0.0025;
const BETA1 = 0.9, BETA2 = 0.999, EPS_ADAM = 1e-8;
const WEIGHT_DECAY = 0.003;
const EMA_BETA = 0.90;

// Val-125: 25 each of S1..S5 (strictly separate from training batches AND Q1..Q5 CRN-250 test!)
const VAL_125 = [];
for (let s = 0; s < 5; s++) {
  for (let i = 0; i < 25; i++) VAL_125.push([s, `FTV${s + 1}_${i}N`]);
}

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

const baseData = JSON.parse(fs.readFileSync(BASE_PATH, 'utf8'));
if (!validateSlamChampion(baseData)) throw new Error('Invalid base slam-weights.json');

const workers = Array.from({ length: NUM_WORKERS }, () => new Worker(WORKER_FILE));
let nextJobId = 1;
const pending = new Map();
for (const w of workers) {
  w.on('message', (msg) => {
    const cb = pending.get(msg.jobId);
    if (cb) { pending.delete(msg.jobId); cb(msg); }
  });
}
function broadcastTheta(arr) {
  const buf = Array.from(arr);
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

async function evalVal(thetaArr) {
  broadcastTheta(thetaArr);
  const jobs = VAL_125.map((spec) => ({ noiseSeed: 0, sign: 0, sigma: 0, batchSpecs: [spec] }));
  const res = await runJobs(jobs);
  const sWins = [0, 0, 0, 0, 0];
  let fit = 0, cc = 0, gl = 0, alm = 0, caught = 0;
  for (let i = 0; i < res.length; i++) {
    fit += res[i].fitness; cc += res[i].ccSum; gl += res[i].glSum; alm += res[i].almSum; caught += res[i].caughts;
    if (res[i].wins > 0) sWins[VAL_125[i][0]]++;
  }
  const wins = sWins.reduce((a, b) => a + b, 0);
  return { wins, total: VAL_125.length, pct: +(wins / VAL_125.length * 100).toFixed(1), sWins, fit: Math.round(fit / VAL_125.length), cc, gl: +(gl / VAL_125.length).toFixed(1), alm: +(alm / VAL_125.length).toFixed(2), caught };
}

const theta = new Float32Array(baseData.weights);
const thetaEma = new Float32Array(baseData.weights);
const mAdam = new Float32Array(SLAM_PARAM_COUNT);
const vAdam = new Float32Array(SLAM_PARAM_COUNT);
const grad = new Float32Array(SLAM_PARAM_COUNT);
const epsBuf = new Float32Array(SLAM_PARAM_COUNT);
const t0 = Date.now();

console.log(`=== STAGE 2 FINE-TUNE (S2-S5 + H3b glass + -25 windup / -15 glass / -80 cc) | Val-125 | EMA=0.90 | ${NUM_WORKERS} workers ===`);
const v0 = await evalVal(thetaEma);
console.log(`Gen   0 (0.0s) | VAL125=${v0.wins}/125 (${v0.pct}%) [${v0.sWins.map((w, i) => `S${i + 1}:${w}/25`).join(' ')}] fit=${v0.fit} cc=${v0.cc} gl=${v0.gl} alm=${v0.alm}`);
let bestPct = v0.pct, bestFit = v0.fit;
fs.writeFileSync(OUT_PATH, JSON.stringify(packSlamChampion(thetaEma, { gen: 0, val125Pct: v0.pct, sWins: v0.sWins, avgFit: v0.fit }), null, 2));

for (let gen = 1; gen <= GENS; gen++) {
  const p = gen / GENS;
  const sigma = cosineLerp(SIGMA_START, SIGMA_END, p);
  const lr = cosineLerp(LR_START, LR_END, p);
  // Batch CRN: 1×S2 + 2×S3 + 2×S4 + 3×S5 (Neon's recipe!)
  const batchSpecs = [
    [1, `FT${gen}_0`],
    [2, `FT${gen}_1`], [2, `FT${gen}_2`],
    [3, `FT${gen}_3`], [3, `FT${gen}_4`],
    [4, `FT${gen}_5`], [4, `FT${gen}_6`], [4, `FT${gen}_7`],
  ];

  broadcastTheta(theta);
  const seeds = [], jobs = [];
  for (let i = 0; i < PAIRS; i++) {
    const ns = ((gen * 7919 + i * 104729 + 77) >>> 0) || 1;
    seeds.push(ns);
    jobs.push({ noiseSeed: ns, sign: +1, sigma, batchSpecs });
    jobs.push({ noiseSeed: ns, sign: -1, sigma, batchSpecs });
  }
  const results = await runJobs(jobs);
  const ranks = centeredRanks(results.map((r) => r.fitness));
  grad.fill(0);
  const scaleG = 1 / (PAIRS * sigma);
  for (let i = 0; i < PAIRS; i++) {
    const adv = ranks[i * 2] - ranks[i * 2 + 1];
    reconstructNoise(seeds[i], epsBuf);
    for (let k = 0; k < SLAM_PARAM_COUNT; k++) grad[k] += adv * epsBuf[k];
  }
  const bc1 = 1 - Math.pow(BETA1, gen);
  const bc2 = 1 - Math.pow(BETA2, gen);
  for (let k = 0; k < SLAM_PARAM_COUNT; k++) {
    const g = grad[k] * scaleG - WEIGHT_DECAY * theta[k];
    mAdam[k] = BETA1 * mAdam[k] + (1 - BETA1) * g;
    vAdam[k] = BETA2 * vAdam[k] + (1 - BETA2) * g * g;
    theta[k] += (lr * (mAdam[k] / bc1)) / (Math.sqrt(vAdam[k] / bc2) + EPS_ADAM);
    thetaEma[k] = EMA_BETA * thetaEma[k] + (1 - EMA_BETA) * theta[k];
  }

  if (gen % 20 === 0 || gen === GENS) {
    const v = await evalVal(thetaEma);
    const secs = ((Date.now() - t0) / 1000).toFixed(1);
    let note = '';
    if (v.pct > bestPct || (v.pct === bestPct && v.fit > bestFit)) {
      bestPct = v.pct; bestFit = v.fit;
      fs.writeFileSync(OUT_PATH, JSON.stringify(packSlamChampion(thetaEma, {
        gen, stage: 'FT_S2_S5', val125Pct: v.pct, val125Wins: v.wins, sWins: v.sWins, avgFit: v.fit,
      }), null, 2));
      note = ' ★ SAVED(EMA)';
    }
    console.log(`Gen ${String(gen).padStart(3)} (${secs}s) σ=${sigma.toFixed(3)} lr=${lr.toFixed(4)} | VAL125=${v.wins}/125 (${v.pct}%) [${v.sWins.map((w, i) => `S${i + 1}:${w}/25`).join(' ')}] fit=${v.fit} cc=${v.cc} gl=${v.gl} alm=${v.alm}${note}`);
  }
}

for (const w of workers) await w.terminate();
console.log(`\n=== FINE-TUNE ГОТОВ за ${((Date.now() - t0) / 1000).toFixed(1)}s | Лучший VAL-125: ${bestPct}% (fit=${bestFit}) ===`);
