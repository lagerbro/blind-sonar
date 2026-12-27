import { COLS, ROWS, N_CELLS, TILE } from './map.js';

// Honest online scenario-based planner (micro-DESPOT) over HmmFilter bel[364].
// Runs ONLY on forks under close threat or during exit-door opening/open phase.
// Zero wallhack: uses strictly FogMap cells and bel[364] posterior!

const _partCells = new Int16Array(24);
const _partWeights = new Float32Array(24);
const _scores = new Float32Array(24);

// Select top-K (up to 20) highest-probability hunter cells from bel[364] (stratified deterministic!)
function sampleTopBeliefs(bel, fogCells, K = 20) {
  let count = 0;
  for (let k = 0; k < K; k++) {
    let bestI = -1, bestB = 0.004;
    for (let i = 0; i < N_CELLS; i++) {
      if (fogCells[i] === 2) continue;
      const b = bel[i];
      if (b <= bestB) continue;
      let used = false;
      for (let j = 0; j < count; j++) {
        if (_partCells[j] === i) { used = true; break; }
      }
      if (!used) { bestB = b; bestI = i; }
    }
    if (bestI < 0) break;
    _partCells[count] = bestI;
    _partWeights[count] = bestB;
    count++;
  }
  return count;
}

// Fast 4-neighbor greedy cell step toward targetCell over FogMap (walls blocked)
function stepTowardCell(fogCells, cur, targetCell) {
  if (cur === targetCell) return cur;
  const r = (cur / COLS) | 0, c = cur - r * COLS;
  const tr = (targetCell / COLS) | 0, tc = targetCell - tr * COLS;
  let best = cur, bestD = Math.abs(tc - c) + Math.abs(tr - r);
  const tryN = (nb, nc, nr) => {
    if (fogCells[nb] === 2) return;
    const d = Math.abs(tc - nc) + Math.abs(tr - nr);
    if (d < bestD) { bestD = d; best = nb; }
  };
  if (c + 1 < COLS) tryN(cur + 1, c + 1, r);
  if (c > 0) tryN(cur - 1, c - 1, r);
  if (r + 1 < ROWS) tryN(cur + COLS, c, r + 1);
  if (r > 0) tryN(cur - COLS, c, r - 1);
  return best;
}

// Evaluate one candidate first-step cell over K scenarios, 4s horizon (16 ticks x 0.25s).
// Returns CVaR (mean of worst 25% of scenarios) so the bot explicitly protects against tail deaths!
function evalCandidateCVaR(fogCells, planDist, pCell, firstNb, goalCell, K, doorOpening) {
  const stepDist = (a, b) => {
    const ar = (a / COLS) | 0, ac = a - ar * COLS;
    const br = (b / COLS) | 0, bc = b - br * COLS;
    return Math.abs(ac - bc) + Math.abs(ar - br);
  };

  for (let s = 0; s < K; s++) {
    let pc = firstNb;
    let hc = _partCells[s];
    let caught = false;
    let minGap = stepDist(pc, hc);

    // 16 coarse steps of 0.25s (~1.1 player tiles/step sprint, ~0.95 hunter tiles/step chase)
    for (let t = 0; t < 16; t++) {
      // Check contact
      const gap = stepDist(pc, hc);
      if (gap < minGap) minGap = gap;
      if (gap <= 1) { caught = true; break; }

      // Player advances along FogMap planDist steepest descent (after first step)
      if (t > 0 && pc !== goalCell) {
        const r = (pc / COLS) | 0, c = pc - r * COLS;
        let bn = pc, bd = planDist[pc];
        if (c + 1 < COLS && fogCells[pc + 1] !== 2 && planDist[pc + 1] < bd) { bd = planDist[pc + 1]; bn = pc + 1; }
        if (c > 0 && fogCells[pc - 1] !== 2 && planDist[pc - 1] < bd) { bd = planDist[pc - 1]; bn = pc - 1; }
        if (r + 1 < ROWS && fogCells[pc + COLS] !== 2 && planDist[pc + COLS] < bd) { bd = planDist[pc + COLS]; bn = pc + COLS; }
        if (r > 0 && fogCells[pc - COLS] !== 2 && planDist[pc - COLS] < bd) { bd = planDist[pc - COLS]; bn = pc - COLS; }
        pc = bn;
      }

      // Hunter greedily chases player (or rushes exit during siren!)
      const hTarget = doorOpening && t < 10 ? goalCell : pc;
      if (t % 5 !== 4) { // ~0.8x effective speed accounting for corner slip
        hc = stepTowardCell(fogCells, hc, hTarget);
      }
      if (stepDist(pc, hc) <= 1) { caught = true; break; }
    }

    // Balanced CVaR objective: strong survival penalty on caught (-100), clear progress reward toward goal!
    const distGoal = stepDist(pc, goalCell);
    const sc = caught ? -100 : (minGap * 1.4 - distGoal * 4.2 + (pc === goalCell ? 45 : 0));
    _scores[s] = sc;
  }

  // Compute CVaR: average of worst ceil(K * 0.25) scenarios (simple partial sort on tiny K<=20)
  const worstCount = Math.max(1, Math.ceil(K * 0.25));
  for (let i = 0; i < worstCount; i++) {
    let minIdx = i;
    for (let j = i + 1; j < K; j++) {
      if (_scores[j] < _scores[minIdx]) minIdx = j;
    }
    const tmp = _scores[i]; _scores[i] = _scores[minIdx]; _scores[minIdx] = tmp;
  }
  let sum = 0;
  for (let i = 0; i < worstCount; i++) sum += _scores[i];
  return sum / worstCount;
}

// Public entry: returns chosen neighbor cell index (or -1 to keep default bot decision)
export function microDespotPickNext(fog, hmm, planDist, pCell, goalCell, doorOpening) {
  if (!hmm || goalCell < 0 || pCell === goalCell) return -1;
  const cells = fog.cells;
  const pr = (pCell / COLS) | 0, pc = pCell - pr * COLS;

  // Collect open orthogonal neighbor candidates
  const cands = [];
  if (pc + 1 < COLS && cells[pCell + 1] !== 2) cands.push(pCell + 1);
  if (pc > 0 && cells[pCell - 1] !== 2) cands.push(pCell - 1);
  if (pr + 1 < ROWS && cells[pCell + COLS] !== 2) cands.push(pCell + COLS);
  if (pr > 0 && cells[pCell - COLS] !== 2) cands.push(pCell - COLS);
  if (cands.length < 2) return -1;

  // Don't bother deviating unless risk is actually concentrated near the player!
  const K = sampleTopBeliefs(hmm.bel, cells, 20);
  if (K < 2) return -1;
  let nearMass = 0;
  for (let i = 0; i < K; i++) {
    const rr = (_partCells[i] / COLS) | 0, cc = _partCells[i] - rr * COLS;
    if (Math.abs(cc - pc) + Math.abs(rr - pr) <= 7) nearMass += _partWeights[i];
  }
  if (nearMass < 0.25) return -1;

  // Compare best alternative against default steepest-descent plan cell (only switch if significantly safer!)
  let defaultNb = cands[0], defD = planDist[cands[0]];
  for (let i = 1; i < cands.length; i++) {
    if (planDist[cands[i]] < defD) { defD = planDist[cands[i]]; defaultNb = cands[i]; }
  }
  const defVal = evalCandidateCVaR(cells, planDist, pCell, defaultNb, goalCell, K, doorOpening);
  let bestNb = defaultNb;
  let bestVal = defVal + 8.0; // Hysteresis margin prevents oscillation!
  for (let i = 0; i < cands.length; i++) {
    if (cands[i] === defaultNb) continue;
    const val = evalCandidateCVaR(cells, planDist, pCell, cands[i], goalCell, K, doorOpening);
    if (val > bestVal) { bestVal = val; bestNb = cands[i]; }
  }
  return bestNb;
}
