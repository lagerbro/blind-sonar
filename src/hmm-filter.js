import { COLS, ROWS, N_CELLS, TILE } from './map.js';

const _bfsQ = new Int16Array(N_CELLS);
const _bfsD = new Int16Array(N_CELLS);

export class HunterBayesFilter {
  constructor(W = COLS, H = ROWS) {
    this.W = W;
    this.H = H;
    this.N = W * H;
    this.bel = new Float32Array(this.N);
    this.belNext = new Float32Array(this.N);
    this.risk = new Float32Array(this.N);
    this.stepTimer = 0;
    this.replanCd = 0;
    this.heardThisTick = false;
    this.baitCell = -1;
    this.baitTimer = 0;
    this.lastWallCount = 0;
  }

  _normalize(arr) {
    let sum = 0;
    for (let i = 0; i < this.N; i++) sum += arr[i];
    if (sum > 1e-12) {
      const inv = 1 / sum;
      for (let i = 0; i < this.N; i++) arr[i] *= inv;
    } else {
      // Emergency uniform reset if collapsed
      for (let i = 0; i < this.N; i++) arr[i] = 1 / this.N;
    }
  }

  _recomputeRisk() {
    const b = this.bel;
    const W = this.W, H = this.H;
    for (let r = 0; r < H; r++) {
      const row = r * W;
      for (let c = 0; c < W; c++) {
        const i = row + c;
        let ortho = 0, diag = 0;
        if (c + 1 < W) ortho += b[i + 1];
        if (c > 0) ortho += b[i - 1];
        if (r + 1 < H) ortho += b[i + W];
        if (r > 0) ortho += b[i - W];
        if (r > 0 && c > 0) diag += b[i - W - 1];
        if (r > 0 && c + 1 < W) diag += b[i - W + 1];
        if (r + 1 < H && c > 0) diag += b[i + W - 1];
        if (r + 1 < H && c + 1 < W) diag += b[i + W + 1];
        this.risk[i] = b[i] + 0.45 * ortho + 0.20 * diag;
      }
    }
  }

  // Honest start prior: uniform over interior non-wall cells >= 6 Manhattan tiles from spawn
  reset(fog, playerCell) {
    const pr = (playerCell / this.W) | 0;
    const pc = playerCell - pr * this.W;
    this.bel.fill(0);
    this.belNext.fill(0);
    this.stepTimer = 0.25;
    this.replanCd = 0;
    this.heardThisTick = false;
    this.baitCell = -1;
    this.baitTimer = 0;
    this.lastWallCount = fog.knownWallCount;

    for (let r = 1; r < this.H - 1; r++) {
      for (let c = 1; c < this.W - 1; c++) {
        const i = r * this.W + c;
        if (fog.cells[i] === 2) continue;
        if (Math.abs(c - pc) + Math.abs(r - pr) >= 6) {
          this.bel[i] = 1.0;
        }
      }
    }
    this._normalize(this.bel);
    this._recomputeRisk();
  }

  // Zero out any newly revealed walls strictly from FogMap
  syncWalls(fog) {
    if (fog.knownWallCount === this.lastWallCount) return;
    this.lastWallCount = fog.knownWallCount;
    let changed = false;
    for (let i = 0; i < this.N; i++) {
      if (fog.cells[i] === 2 && this.bel[i] > 0) {
        this.bel[i] = 0;
        changed = true;
      }
    }
    if (changed) {
      this._normalize(this.bel);
      this._recomputeRisk();
    }
  }

  onBait(cellIdx) {
    this.baitCell = cellIdx;
    this.baitTimer = 3.0;
  }

  // Positive Bayes update from honest heard sound event
  onSound(fog, estOriginCell, estTiles, kind = 'step') {
    this.heardThisTick = true;
    const or = (estOriginCell / this.W) | 0;
    const oc = estOriginCell - or * this.W;
    const sigma =
      kind === 'windup' || kind === 'breath' ? 1.0 :
      kind === 'listen' || kind === 'ping' ? 1.4 + 0.14 * estTiles :
      1.6 + 0.20 * estTiles;
    const inv2s2 = 1 / (2 * sigma * sigma);
    const cells = fog.cells;

    for (let r = 0; r < this.H; r++) {
      const dr = r - or;
      const dr2 = dr * dr;
      const row = r * this.W;
      for (let c = 0; c < this.W; c++) {
        const i = row + c;
        if (cells[i] === 2) { this.bel[i] = 0; continue; }
        const dc = c - oc;
        const d2 = dr2 + dc * dc;
        this.bel[i] *= (0.04 + 0.96 * Math.exp(-d2 * inv2s2));
      }
    }
    this._normalize(this.bel);
    this._recomputeRisk();
  }

  // 4 Hz prediction diffusion + negative silence observation
  tick(dt, fog, pCell, opts = {}) {
    this.syncWalls(fog);
    if (this.baitTimer > 0) this.baitTimer = Math.max(0, this.baitTimer - dt);
    if (this.replanCd > 0) this.replanCd -= dt;

    this.stepTimer -= dt;
    if (this.stepTimer > 0) return false;
    this.stepTimer = 0.25;

    const cells = fog.cells;
    const W = this.W, H = this.H;
    const pStay = (opts.doorFrenzy || opts.recentChase) ? 0.22 : 0.38;
    const pMove = 1.0 - pStay;
    const useBait = this.baitTimer > 0 && this.baitCell >= 0;
    const br = useBait ? ((this.baitCell / W) | 0) : -99;
    const bc = useBait ? (this.baitCell - br * W) : -99;

    // 1) Prediction step (diffusion along FogMap open edges)
    this.belNext.fill(0);
    for (let r = 0; r < H; r++) {
      const row = r * W;
      for (let c = 0; c < W; c++) {
        const u = row + c;
        if (cells[u] === 2) continue;
        const mass = this.bel[u];
        if (mass < 1e-8) continue;

        const curBaitDist = useBait ? Math.abs(c - bc) + Math.abs(r - br) : 0;
        let wR = 0, wL = 0, wD = 0, wU = 0;
        if (c + 1 < W && cells[u + 1] !== 2) {
          wR = cells[u + 1] === 1 ? 1.0 : 0.65;
          if (useBait && Math.abs(c + 1 - bc) + Math.abs(r - br) < curBaitDist) wR *= 1.8;
        }
        if (c > 0 && cells[u - 1] !== 2) {
          wL = cells[u - 1] === 1 ? 1.0 : 0.65;
          if (useBait && Math.abs(c - 1 - bc) + Math.abs(r - br) < curBaitDist) wL *= 1.8;
        }
        if (r + 1 < H && cells[u + W] !== 2) {
          wD = cells[u + W] === 1 ? 1.0 : 0.65;
          if (useBait && Math.abs(c - bc) + Math.abs(r + 1 - br) < curBaitDist) wD *= 1.8;
        }
        if (r > 0 && cells[u - W] !== 2) {
          wU = cells[u - W] === 1 ? 1.0 : 0.65;
          if (useBait && Math.abs(c - bc) + Math.abs(r - 1 - br) < curBaitDist) wU *= 1.8;
        }
        const sumW = wR + wL + wD + wU;
        if (sumW <= 0) {
          this.belNext[u] += mass;
        } else {
          this.belNext[u] += mass * pStay;
          const k = (mass * pMove) / sumW;
          if (wR > 0) this.belNext[u + 1] += k * wR;
          if (wL > 0) this.belNext[u - 1] += k * wL;
          if (wD > 0) this.belNext[u + W] += k * wD;
          if (wU > 0) this.belNext[u - W] += k * wU;
        }
      }
    }
    // Micro-leak prevents degeneracy
    for (let i = 0; i < this.N; i++) {
      this.bel[i] = cells[i] === 2 ? 0 : (this.belNext[i] + 1e-5);
    }

    // 2) Negative observation (silence) if no sound heard, not jammed, and hunter isn't in listen/search
    if (!this.heardThisTick && !opts.jammed && !opts.listenOrScan) {
      _bfsD.fill(-1);
      _bfsD[pCell] = 0;
      _bfsQ[0] = pCell;
      let head = 0, tail = 1;
      while (head < tail) {
        const u = _bfsQ[head++];
        const d = _bfsD[u];
        if (d <= 1) this.bel[u] *= 0.25;
        else if (d <= 4) this.bel[u] *= 0.80;
        else if (d === 5) this.bel[u] *= 0.92;
        if (d >= 5) continue;
        const r = (u / W) | 0;
        const c = u - r * W;
        const nd = d + 1;
        if (c + 1 < W && cells[u + 1] !== 2 && _bfsD[u + 1] === -1) { _bfsD[u + 1] = nd; _bfsQ[tail++] = u + 1; }
        if (c > 0 && cells[u - 1] !== 2 && _bfsD[u - 1] === -1) { _bfsD[u - 1] = nd; _bfsQ[tail++] = u - 1; }
        if (r + 1 < H && cells[u + W] !== 2 && _bfsD[u + W] === -1) { _bfsD[u + W] = nd; _bfsQ[tail++] = u + W; }
        if (r > 0 && cells[u - W] !== 2 && _bfsD[u - W] === -1) { _bfsD[u - W] = nd; _bfsQ[tail++] = u - W; }
      }
    }
    this.heardThisTick = false;
    this._normalize(this.bel);
    this._recomputeRisk();

    // Check if replan is warranted (max 2 Hz)
    if (this.replanCd <= 0 && opts.planCells && opts.planCells.length > 0) {
      for (let i = 0; i < opts.planCells.length; i++) {
        if (this.risk[opts.planCells[i]] > 0.05) {
          this.replanCd = 0.5;
          return true;
        }
      }
    }
    return false;
  }

  costOf(idx, K = 220, cap = 32) {
    const eff = this.risk[idx] - 0.015;
    return eff > 0 ? Math.min(cap, Math.round(K * eff)) : 0;
  }

  // Expected-risk neighbor selector for evadeDir
  pickEvadeNeighbor(fog, pCell, hazards) {
    const pr = (pCell / this.W) | 0;
    const pc = pCell - pr * this.W;
    const cells = fog.cells;
    const W = this.W, H = this.H;
    let bestNb = pCell;
    let bestThreat = 1e9;

    const evalNb = (nb) => {
      if (cells[nb] === 2) return;
      const nr = (nb / W) | 0;
      const nc = nb - nr * W;
      let threat = 0;
      const r0 = Math.max(0, nr - 5), r1 = Math.min(H - 1, nr + 5);
      const c0 = Math.max(0, nc - 5), c1 = Math.min(W - 1, nc + 5);
      for (let r = r0; r <= r1; r++) {
        const row = r * W;
        const dr = Math.abs(r - nr);
        for (let c = c0; c <= c1; c++) {
          const b = this.bel[row + c];
          if (b > 0.004) {
            threat += b / (dr + Math.abs(c - nc) + 0.6);
          }
        }
      }
      // Small soft penalty for dead-end (1 exit) & known cocoon/glass
      let deg = 0;
      if (nc + 1 < W && cells[nb + 1] !== 2) deg++;
      if (nc > 0 && cells[nb - 1] !== 2) deg++;
      if (nr + 1 < H && cells[nb + W] !== 2) deg++;
      if (nr > 0 && cells[nb - W] !== 2) deg++;
      if (deg <= 1) threat += 0.08;
      if (hazards[nb] & 4) threat += 0.05;
      if (hazards[nb] & 1) threat += 0.015;
      if (threat < bestThreat) { bestThreat = threat; bestNb = nb; }
    };
    if (pc + 1 < W) evalNb(pCell + 1);
    if (pc > 0) evalNb(pCell - 1);
    if (pr + 1 < H) evalNb(pCell + W);
    if (pr > 0) evalNb(pCell - W);
    return bestNb;
  }
}
