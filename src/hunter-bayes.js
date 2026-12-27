import { COLS, ROWS, N_CELLS, TILE, castRay, findNextStep, getPortalInfo, moveCircle } from './map.js';

const INF_DIST = 0xffff;

export const DEFAULT_BAYES_CFG = {
  pStay: 0.25,
  goalDrift: 1.45,
  silenceDamp: 0.84,
  silenceRadius: 9,
  cutoffPeak: 0.045,
  cutoffEnt: 0.86,
  listenMass: 0.28,
  listenEnt: 0.45,
  listenCd: 7.5,
  pingMass: 0.35,
  pingSilence: 2.0,
  campMaxDwell: 3.5,
  campPenaltyDur: 8.0,
  campRadius: 4,
  // Verified production config B_HOT12_FIX (74.7% vs 84.5% FSM, to=0, foo=68.6%, camp=1.8%)
  flushOnCutoffArrive: true,
  skipStaleSearch: false,
  smartBoltDist: 5,
  mobilePingCd: 0,
  cutoffSpeedChase: true,
  cutoffHorizon: 15,
  cutoffLock: 1.6,
  cutoffCd: 0.9,
  smartBoltAfterGrace: true,
  hotHearChaseTiles: 12,
  fastSearchDur: 0.9,
  boltFarOverride: 0.15,
  boltAdaptAt1IfFar: true,
  goalUrgencyOnSwitch: true,
};

const _dirs = [1, -1, COLS, -COLS];

export class HunterBayesAI {
  constructor(map, cfg = {}) {
    this.map = map;
    this.cfg = { ...DEFAULT_BAYES_CFG, ...cfg };
    this.mode = 'bayes';
    this.x = map.hunterStart.x;
    this.y = map.hunterStart.y;
    this.r = 12;
    this.state = 'patrol';
    this.activeNode = null;
    this.targetX = this.x;
    this.targetY = this.y;
    this.searchTimer = 0;
    this.windupTimer = 0;
    this.recoverTimer = 0;
    this.pauseTimer = 0;
    this.listenTimer = 0;
    this.initialGrace = 9.0;
    this.prevDirX = 0;
    this.prevDirY = 0;
    this.straightTime = 0;
    this.turnSlipTimer = 0;
    this.nextListenCd = 4.0;
    this.counterPingCd = 1.4;
    this.stepTimer = 0.4;
    this.lastPortal = { bfsTiles: 99, portalX: this.x, portalY: this.y, los: false };
    this.lungeDirX = 0;
    this.lungeDirY = 0;

    // Anti-cheese adaptation (honest origin estimation via bel!)
    this.falseAlarms = 0;
    this.falseAlarmDecay = 35;
    this.boltOverrideTimer = 0;
    this.investigatingBolt = false;
    this.pendingCutToThrow = false;
    this.frenzy = false;
    this.alarms = 0;
    this.boltsFooled = 0;

    // Discrete Reverse Bayes Filter (364 cells, exact map graph!)
    this.bel = new Float32Array(N_CELLS);
    this.belNext = new Float32Array(N_CELLS);
    this.goalDist = new Uint16Array(N_CELLS);
    this.cellDeg = new Uint8Array(N_CELLS);
    this.visitTime = new Float32Array(N_CELLS);
    this.walkableCount = 0;

    this.belTimer = 0.25;
    this.heardThisTick = false;
    this.silenceAge = 0;
    this.entropyNorm = 1.0;
    this.peakCell = -1;
    this.peakVal = 0;
    this.cutoffCell = -1;
    this.estThrowCell = -1;
    this.cutoffSoundCd = 0;
    this.cutoffLockTimer = 0;
    this.cutoffCdTimer = 0;
    this.mobilePingTimer = 2.0;
    this.nowTime = 0;

    // Anti-camping state per objective (switches + exit)
    const objCount = map.switches.length + 1;
    this.objCells = new Int16Array(objCount);
    this.objKnownActive = new Uint8Array(map.switches.length);
    this.campDwell = new Float32Array(objCount);
    this.campPenalty = new Float32Array(objCount);
    for (let i = 0; i < map.switches.length; i++) {
      const sw = map.switches[i];
      this.objCells[i] = this._cellAt(sw.x, sw.y);
      this.objKnownActive[i] = sw.active ? 1 : 0;
    }
    this.objCells[map.switches.length] = this._cellAt(map.exit.x, map.exit.y);

    // Precompute walkable degrees
    const g = map.gridU8;
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const i = r * COLS + c;
        if (g[i] === 1) continue;
        this.walkableCount++;
        let d = 0;
        if (c + 1 < COLS && g[i + 1] !== 1) d++;
        if (c > 0 && g[i - 1] !== 1) d++;
        if (r + 1 < ROWS && g[i + COLS] !== 1) d++;
        if (r > 0 && g[i - COLS] !== 1) d++;
        this.cellDeg[i] = d;
        this.visitTime[i] = -30;
      }
    }

    this._recomputeGoalDist();
    this._initPrior();
    this._pickSmartPatrol(0);
  }

  _cellAt(x, y) {
    const c = Math.max(0, Math.min(COLS - 1, Math.floor(x / TILE)));
    const r = Math.max(0, Math.min(ROWS - 1, Math.floor(y / TILE)));
    return r * COLS + c;
  }

  _cellCenterX(idx) {
    const r = (idx / COLS) | 0;
    return (idx - r * COLS) * TILE + TILE * 0.5;
  }

  _cellCenterY(idx) {
    return ((idx / COLS) | 0) * TILE + TILE * 0.5;
  }

  _normalizeAndStats() {
    const b = this.bel;
    const g = this.map.gridU8;
    let sum = 0;
    for (let i = 0; i < N_CELLS; i++) sum += b[i];
    if (sum > 1e-12) {
      const inv = 1 / sum;
      for (let i = 0; i < N_CELLS; i++) b[i] *= inv;
    } else {
      const u = 1 / Math.max(1, this.walkableCount);
      for (let i = 0; i < N_CELLS; i++) b[i] = g[i] === 1 ? 0 : u;
    }
    let ent = 0, peak = -1, pVal = 0;
    for (let i = 0; i < N_CELLS; i++) {
      const p = b[i];
      if (p > 1e-12) {
        ent -= p * Math.log(p);
        if (p > pVal) { pVal = p; peak = i; }
      }
    }
    const maxEnt = Math.log(Math.max(2, this.walkableCount));
    this.entropyNorm = ent / maxEnt;
    this.peakCell = peak;
    this.peakVal = pVal;
  }

  _initPrior() {
    const hCell = this._cellAt(this.x, this.y);
    const dt = this.map.distTable;
    const rowOff = hCell * N_CELLS;
    const g = this.map.gridU8;
    this.bel.fill(0);
    for (let i = 0; i < N_CELLS; i++) {
      if (g[i] === 1) continue;
      const d = dt[rowOff + i];
      if (d !== INF_DIST && d >= 10) this.bel[i] = 1.0;
    }
    this._normalizeAndStats();
  }

  _recomputeGoalDist() {
    const sws = this.map.switches;
    const activeGoals = [];
    for (let i = 0; i < sws.length; i++) {
      if (!sws[i].active) activeGoals.push(this.objCells[i]);
    }
    if (activeGoals.length === 0) activeGoals.push(this.objCells[sws.length]);
    const dt = this.map.distTable;
    for (let i = 0; i < N_CELLS; i++) {
      let best = INF_DIST;
      for (let k = 0; k < activeGoals.length; k++) {
        const d = dt[i * N_CELLS + activeGoals[k]];
        if (d < best) best = d;
      }
      this.goalDist[i] = best;
    }
  }

  _updateBellSound(srcCell, sigma, floor = 0.03) {
    const dt = this.map.distTable;
    const rowOff = srcCell * N_CELLS;
    const g = this.map.gridU8;
    const inv2s2 = 1 / (2 * sigma * sigma);
    const gain = 1 - floor;
    for (let i = 0; i < N_CELLS; i++) {
      if (g[i] === 1) { this.bel[i] = 0; continue; }
      const d = dt[rowOff + i];
      if (d === INF_DIST) { this.bel[i] *= floor; continue; }
      this.bel[i] *= (floor + gain * Math.exp(-(d * d) * inv2s2));
    }
    this._normalizeAndStats();
  }

  _estimateThrowOrigin(hitX, hitY) {
    const dt = this.map.distTable;
    const hitCell = this._cellAt(hitX, hitY);
    const hitOff = hitCell * N_CELLS;
    const g = this.map.gridU8;
    let bestCell = -1;
    let bestScore = -1;
    let fallbackCell = hitCell;
    let fallbackDist = -1;
    const rays = 16;
    const maxDist = 8 * TILE;
    for (let k = 0; k < rays; k++) {
      const ang = (k / rays) * Math.PI * 2;
      const dx = Math.cos(ang), dy = Math.sin(ang);
      const hit = castRay(this.map, hitX, hitY, dx, dy, maxDist);
      const steps = Math.max(1, Math.floor(hit.t / (TILE * 0.65)));
      for (let s = 2; s <= steps; s++) {
        const t = Math.min(hit.t - 4, s * TILE * 0.65);
        if (t <= 0) continue;
        const ci = this._cellAt(hitX + dx * t, hitY + dy * t);
        if (g[ci] === 1) continue;
        const d = dt[hitOff + ci];
        if (d === INF_DIST || d < 2) continue;
        if (d > fallbackDist) { fallbackDist = d; fallbackCell = ci; }
        const sc = this.bel[ci] * (1 + Math.min(6, d) * 0.04);
        if (sc > bestScore) { bestScore = sc; bestCell = ci; }
      }
    }
    return bestCell >= 0 && bestScore > 1e-6 ? bestCell : fallbackCell;
  }

  _isPenalizedCell(ci) {
    const dt = this.map.distTable;
    const rad = this.cfg.campRadius;
    const swLen = this.map.switches.length;
    for (let k = 0; k < this.objCells.length; k++) {
      if (this.campPenalty[k] <= 0) continue;
      if (k < swLen && this.map.switches[k].active) continue;
      if (k === swLen && this.map.exit.open) continue;
      const d = dt[ci * N_CELLS + this.objCells[k]];
      if (d !== INF_DIST && d <= rad) return true;
    }
    return false;
  }

  _computeCutoffCell(hCell) {
    if (this.initialGrace > 0) return -1;
    if (this.peakCell < 0) return -1;
    const concentrated = this.peakVal >= this.cfg.cutoffPeak || this.entropyNorm <= this.cfg.cutoffEnt;
    if (!concentrated) return -1;

    const pCell = this.peakCell;
    const dt = this.map.distTable;
    const nh = this.map.nextHop;
    const dHP = dt[hCell * N_CELLS + pCell];
    if (dHP === INF_DIST || dHP <= 4) return -1;

    // Infer most likely player target goal (nearest inactive switch to pCell, or exit)
    let goalCell = this.objCells[this.map.switches.length];
    let bestG = INF_DIST;
    let anyInactive = false;
    for (let i = 0; i < this.map.switches.length; i++) {
      if (!this.map.switches[i].active) {
        anyInactive = true;
        const d = dt[pCell * N_CELLS + this.objCells[i]];
        if (d < bestG) { bestG = d; goalCell = this.objCells[i]; }
      }
    }
    if (!anyInactive && !this.map.exit.open && !this.map.exit.opening) return -1;

    // Walk nextHop from pCell -> goalCell (max cutoffHorizon steps) to cut off player's escape/objective path!
    let cur = pCell;
    let chosen = -1;
    const maxSteps = this.cfg.cutoffHorizon || 15;
    for (let step = 0; step < maxSteps && cur !== goalCell; step++) {
      const nxt = nh[cur * N_CELLS + goalCell];
      if (nxt < 0 || nxt === cur) break;
      cur = nxt;
      const dH = dt[hCell * N_CELLS + cur];
      const dP = dt[pCell * N_CELLS + cur];
      if (dH !== INF_DIST && dP !== INF_DIST && dH <= dP + 1) {
        if (this._isPenalizedCell(cur) && this.silenceAge > 1.5) continue;
        chosen = cur;
        // Prefer a fork if the immediate next cell along the path is also reachable in time!
        if (this.cellDeg[cur] < 3 && cur !== goalCell) {
          const nxt2 = nh[cur * N_CELLS + goalCell];
          if (nxt2 >= 0 && nxt2 !== cur) {
            const dH2 = dt[hCell * N_CELLS + nxt2];
            const dP2 = dt[pCell * N_CELLS + nxt2];
            if (this.cellDeg[nxt2] >= 3 && dH2 !== INF_DIST && dP2 !== INF_DIST && dH2 <= dP2 + 1 && (!this._isPenalizedCell(nxt2) || this.silenceAge <= 1.5)) {
              chosen = nxt2;
            }
          }
        }
        break;
      }
    }
    return chosen;
  }

  _pickSmartPatrol(now) {
    const nodes = this.map.patrolNodes;
    if (!nodes || nodes.length === 0) return;
    const hCell = this._cellAt(this.x, this.y);
    const dt = this.map.distTable;
    let best = nodes[0];
    let bestScore = -1e9;
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      if (n === this.activeNode && nodes.length > 1) continue;
      const nCell = n.r * COLS + n.c;
      if (this.initialGrace > 0) {
        const dpStart = Math.hypot(n.x - this.map.playerStart.x, n.y - this.map.playerStart.y);
        if (dpStart < 300) continue;
      }
      const age = Math.min(45, now - n.lastVisited);
      // Sum local 3x3 belief mass around patrol node
      let mass = 0;
      for (let dr = -1; dr <= 1; dr++) {
        const rr = n.r + dr;
        if (rr < 0 || rr >= ROWS) continue;
        for (let dc = -1; dc <= 1; dc++) {
          const cc = n.c + dc;
          if (cc < 0 || cc >= COLS) continue;
          mass += this.bel[rr * COLS + cc];
        }
      }
      const d = dt[hCell * N_CELLS + nCell];
      const distNorm = (d === INF_DIST ? 20 : d) * 0.45;
      const campPen = this._isPenalizedCell(nCell) ? -28 : 0;
      const score = age * 0.55 + mass * 95 + campPen + Math.random() * 8 - distNorm;
      if (score > bestScore) {
        bestScore = score;
        best = n;
      }
    }
    this.activeNode = best;
    this.targetX = best.x;
    this.targetY = best.y;
  }

  _tickBelief(dt, player, losP) {
    this.belTimer -= dt;
    if (this.belTimer > 0) return;
    this.belTimer = 0.25;

    const g = this.map.gridU8;
    const b = this.bel;
    const bn = this.belNext;
    const gd = this.goalDist;
    const pStay = this.cfg.pStay;
    const pMove = 1 - pStay;
    const drift = this.cfg.goalDrift;

    // 1) Prediction step with goal drift along exact maze graph
    bn.fill(0);
    for (let r = 0; r < ROWS; r++) {
      const row = r * COLS;
      for (let c = 0; c < COLS; c++) {
        const u = row + c;
        if (g[u] === 1) continue;
        const m = b[u];
        if (m < 1e-8) continue;
        const gu = gd[u];
        let wR = 0, wL = 0, wD = 0, wU = 0;
        if (c + 1 < COLS && g[u + 1] !== 1) wR = gd[u + 1] < gu ? drift : 1.0;
        if (c > 0 && g[u - 1] !== 1) wL = gd[u - 1] < gu ? drift : 1.0;
        if (r + 1 < ROWS && g[u + COLS] !== 1) wD = gd[u + COLS] < gu ? drift : 1.0;
        if (r > 0 && g[u - COLS] !== 1) wU = gd[u - COLS] < gu ? drift : 1.0;
        const sumW = wR + wL + wD + wU;
        if (sumW <= 0) {
          bn[u] += m;
        } else {
          bn[u] += m * pStay;
          const k = (m * pMove) / sumW;
          if (wR > 0) bn[u + 1] += k * wR;
          if (wL > 0) bn[u - 1] += k * wL;
          if (wD > 0) bn[u + COLS] += k * wD;
          if (wU > 0) bn[u - COLS] += k * wU;
        }
      }
    }
    for (let i = 0; i < N_CELLS; i++) b[i] = g[i] === 1 ? 0 : (bn[i] + 1e-6);

    // 2) Negative observation (silence)
    if (!this.heardThisTick) {
      const hCell = this._cellAt(this.x, this.y);
      const rowOff = hCell * N_CELLS;
      const distTab = this.map.distTable;
      const damp = this.cfg.silenceDamp;
      const sRad = this.cfg.silenceRadius;
      for (let i = 0; i < N_CELLS; i++) {
        if (g[i] === 1) continue;
        const d = distTab[rowOff + i];
        if (d !== INF_DIST && d <= sRad) {
          b[i] *= damp;
        }
      }
      // Hard zero near breathing range if empty (strictly LOS < 52px!)
      if (!losP || Math.hypot(this.x - player.x, this.y - player.y) >= 52) {
        const pr = (hCell / COLS) | 0;
        const pc = hCell - pr * COLS;
        const r0 = Math.max(0, pr - 1), r1 = Math.min(ROWS - 1, pr + 1);
        const c0 = Math.max(0, pc - 1), c1 = Math.min(COLS - 1, pc + 1);
        for (let r = r0; r <= r1; r++) {
          for (let c = c0; c <= c1; c++) {
            const ci = r * COLS + c;
            if (g[ci] !== 1) {
              const cx = c * TILE + 20, cy = r * TILE + 20;
              if (Math.hypot(cx - this.x, cy - this.y) < 52) b[ci] *= 0.05;
            }
          }
        }
      }
    }
    this.heardThisTick = false;
    this._normalizeAndStats();
  }

  _ringMass(hCell, minD, maxD) {
    const dt = this.map.distTable;
    const rowOff = hCell * N_CELLS;
    let m = 0;
    for (let i = 0; i < N_CELLS; i++) {
      const d = dt[rowOff + i];
      if (d !== INF_DIST && d >= minD && d <= maxD) m += this.bel[i];
    }
    return m;
  }

  hear(x, y, hearTiles, forceChase = false) {
    if (this.state === 'windup' || this.state === 'recover') return;
    if (this.boltOverrideTimer > 0 && !forceChase && hearTiles < 15) return;

    const boosted = this.state === 'listen' ? hearTiles * 1.4 : hearTiles;
    const info = getPortalInfo(this.map, this.x, this.y, x, y);
    if (forceChase || (info.bfsTiles >= 0 && info.bfsTiles <= boosted)) {
      const heardCell = this._cellAt(x, y);
      const sigma = forceChase ? 0.8 : (hearTiles >= 12 ? 1.0 : 2.2);
      this._updateBellSound(heardCell, sigma, 0.03);
      this.heardThisTick = true;
      this.silenceAge = 0;
      this.pendingCutToThrow = false;

      this.targetX = x;
      this.targetY = y;
      this.investigatingBolt = false;
      this.boltOverrideTimer = 0;
      const hotChase = this.cfg.hotHearChaseTiles > 0 &&
        this.initialGrace <= 0 &&
        hearTiles >= 12 &&
        info.bfsTiles >= 0 &&
        info.bfsTiles <= this.cfg.hotHearChaseTiles;
      this.state = (forceChase || hotChase) ? 'chase' : 'investigate';
      if (forceChase) this.falseAlarms = 0;
      this.searchTimer = this.cfg.fastSearchDur;
      this.counterPingCd = Math.min(this.counterPingCd, 1.0);
    }
  }

  hearCocoonBlast(x, y) {
    const cCell = this._cellAt(x, y);
    this._updateBellSound(cCell, 1.2, 0.04);
    this.heardThisTick = true;
    this.silenceAge = 0;
    this.pendingCutToThrow = false;
    this.targetX = x;
    this.targetY = y;
    this.investigatingBolt = false;
    if (this.state !== 'windup' && this.state !== 'recover') this.state = 'investigate';
    this.searchTimer = 3.0;
  }

  // HONEST bolt hearing: NEVER reads throwX/throwY! Estimates throw origin via bel + 16 DDA rays!
  hearBolt(hitX, hitY, _throwX, _throwY, player, audio, sonar) {
    if (this.frenzy) return 'ignored';
    const info = getPortalInfo(this.map, this.x, this.y, hitX, hitY);
    if (info.bfsTiles < 0 || info.bfsTiles > 24) return 'far';

    const impactCell = this._cellAt(hitX, hitY);
    const estThrow = this._estimateThrowOrigin(hitX, hitY);
    this.estThrowCell = estThrow;
    this.heardThisTick = true;

    // Check bolt plausibility against current belief (honest! never reads throwX/throwY!)
    const dt = this.map.distTable;
    const g = this.map.gridU8;
    const hotTrail = this.silenceAge < 3.0 && this.peakCell >= 0 && this.peakVal >= 0.05;
    const graceOk = !this.cfg.smartBoltAfterGrace || this.initialGrace <= 0;
    const boltFarFromPeak = graceOk && this.cfg.smartBoltDist > 0 && hotTrail &&
      dt[impactCell * N_CELLS + this.peakCell] > this.cfg.smartBoltDist;

    if (this.falseAlarms >= 2 || (boltFarFromPeak && this.falseAlarms >= 1)) {
      // Honest anger: heads to ESTIMATED throw origin from bel[], NOT real throwX/throwY!
      this.state = 'pause';
      this.pauseTimer = boltFarFromPeak ? 0.28 : 0.5;
      this.targetX = this._cellCenterX(estThrow);
      this.targetY = this._cellCenterY(estThrow);
      this.investigatingBolt = false;
      this.pendingCutToThrow = false;
      this.cutoffCell = -1;
      this._updateBellSound(estThrow, 1.8, 0.05);
      audio.hunterAnnoyed(player.x, this.lastPortal);
      sonar.emit(this.map, this.x, this.y, {
        rays: 52, maxDist: 165, speed: 380,
        r: 255, g: 80, b: 30, strength: 0.9,
      });
      return 'adapted';
    }

    // Bimodal update: 65% impact / 35% estThrow (or 45/55 if implausibly far from a hot trail!)
    const wImp = boltFarFromPeak ? 0.45 : 0.65;
    const wThr = boltFarFromPeak ? 0.55 : 0.35;
    const iOff = impactCell * N_CELLS;
    const tOff = estThrow * N_CELLS;
    for (let i = 0; i < N_CELLS; i++) {
      if (g[i] === 1) { this.bel[i] = 0; continue; }
      const di = dt[iOff + i];
      const de = dt[tOff + i];
      const gi = di === INF_DIST ? 0 : Math.exp(-(di * di) / 2.2);
      const ge = de === INF_DIST ? 0 : Math.exp(-(de * de) / 6.0);
      this.bel[i] *= (0.04 + wImp * gi + wThr * ge);
    }
    this._normalizeAndStats();

    this.targetX = boltFarFromPeak ? this._cellCenterX(estThrow) : hitX;
    this.targetY = boltFarFromPeak ? this._cellCenterY(estThrow) : hitY;
    this.cutoffCell = -1;
    this.investigatingBolt = !boltFarFromPeak;
    this.pendingCutToThrow = !boltFarFromPeak && this.falseAlarms === 1;
    this.boltOverrideTimer = boltFarFromPeak ? this.cfg.boltFarOverride : 1.5;
    this.falseAlarmDecay = 35;
    if (!boltFarFromPeak) this.boltsFooled++;
    if (this.state !== 'windup' && this.state !== 'recover') {
      this.state = (boltFarFromPeak && this.cfg.boltAdaptAt1IfFar) ? 'chase' : 'investigate';
    }
    this.searchTimer = this.cfg.fastSearchDur;
    if (boltFarFromPeak) return 'ping_trap';
    return this.falseAlarms === 1 ? 'ping_trap' : 'fooled';
  }

  update(dt, player, audio, sonar, now, onKillPlayer) {
    this.nowTime = now;
    this.lastPortal = getPortalInfo(this.map, player.x, player.y, this.x, this.y);
    const distP = Math.hypot(this.x - player.x, this.y - player.y);
    const losP = this.lastPortal.los;
    const frenzyMul = this.frenzy ? 1.15 : 1.0;

    // Detect switch clicks (loudest sector-wide event -> snap bel around switch + update goalDist!)
    let swFlipped = false;
    for (let i = 0; i < this.map.switches.length; i++) {
      const sw = this.map.switches[i];
      if (sw.active && !this.objKnownActive[i]) {
        this.objKnownActive[i] = 1;
        this._updateBellSound(this.objCells[i], 1.5, 0.03);
        this.silenceAge = 0;
        swFlipped = true;
        if (this.cfg.goalUrgencyOnSwitch && this.initialGrace <= 0 && this.state !== 'windup' && this.state !== 'recover') {
          this.targetX = sw.x;
          this.targetY = sw.y;
          this.cutoffCell = -1;
          this.state = 'chase';
        }
      }
    }
    if (swFlipped) this._recomputeGoalDist();

    // Decay timers
    if (this.initialGrace > 0) this.initialGrace = Math.max(0, this.initialGrace - dt);
    if (this.turnSlipTimer > 0) this.turnSlipTimer = Math.max(0, this.turnSlipTimer - dt);
    if (this.boltOverrideTimer > 0) this.boltOverrideTimer = Math.max(0, this.boltOverrideTimer - dt);
    if (this.cutoffSoundCd > 0) this.cutoffSoundCd = Math.max(0, this.cutoffSoundCd - dt);
    if (this.cutoffLockTimer > 0) this.cutoffLockTimer = Math.max(0, this.cutoffLockTimer - dt);
    if (this.cutoffCdTimer > 0) this.cutoffCdTimer = Math.max(0, this.cutoffCdTimer - dt);
    if (this.nextListenCd > 0) this.nextListenCd = Math.max(0, this.nextListenCd - dt);
    if (this.mobilePingTimer > 0) this.mobilePingTimer = Math.max(0, this.mobilePingTimer - dt);
    this.silenceAge += dt;
    if (this.falseAlarms > 0) {
      this.falseAlarmDecay -= dt;
      if (this.falseAlarmDecay <= 0) {
        this.falseAlarms = Math.max(0, this.falseAlarms - 1);
        this.falseAlarmDecay = 35;
      }
    }

    const hCell = this._cellAt(this.x, this.y);
    this.visitTime[hCell] = now;

    // Anti-camping dwell & penalty timers
    const swLen = this.map.switches.length;
    for (let k = 0; k < this.objCells.length; k++) {
      if (this.campPenalty[k] > 0) this.campPenalty[k] = Math.max(0, this.campPenalty[k] - dt);
      const isActiveObj = k < swLen ? !this.map.switches[k].active : (!this.map.exit.open && !this.map.exit.opening);
      if (isActiveObj && this.silenceAge > 1.5 && this.campPenalty[k] <= 0) {
        const dObj = this.map.distTable[hCell * N_CELLS + this.objCells[k]];
        if (dObj !== INF_DIST && dObj < this.cfg.campRadius) {
          this.campDwell[k] += dt;
          if (this.campDwell[k] >= this.cfg.campMaxDwell) {
            this.campDwell[k] = 0;
            this.campPenalty[k] = this.cfg.campPenaltyDur;
            this.cutoffCell = -1;
            if (this.state === 'patrol' || this.state === 'search') this._pickSmartPatrol(now);
          }
        } else {
          this.campDwell[k] = Math.max(0, this.campDwell[k] - dt * 0.5);
        }
      } else {
        this.campDwell[k] = 0;
      }
    }

    // 4 Hz Bayes belief update
    this._tickBelief(dt, player, losP);

    // Close-quarters breathing/contact detection (exact same rule as FSM!)
    if (this.state !== 'windup' && this.state !== 'recover' && distP < 52 && losP) {
      this.state = 'windup';
      this.windupTimer = 0.38;
      this.falseAlarms = 0;
      this.straightTime = 0;
      this.cutoffCell = -1;
      this.alarms++;
      this._updateBellSound(this._cellAt(player.x, player.y), 0.7, 0.01);
      this.silenceAge = 0;
      const len = distP || 1;
      this.lungeDirX = (player.x - this.x) / len;
      this.lungeDirY = (player.y - this.y) / len;
      audio.hunterWindup(player.x, this.lastPortal.portalX);
      sonar.emit(this.map, this.x, this.y, {
        rays: 72, maxDist: 170, speed: 520,
        r: 255, g: 42, b: 75, strength: 1.0,
      });
      return;
    }

    if (this.state === 'windup') {
      this.windupTimer -= dt;
      if (this.windupTimer <= 0) {
        moveCircle(this.map, this, this.lungeDirX * 52, this.lungeDirY * 52, this.r);
        if (Math.hypot(this.x - player.x, this.y - player.y) < this.r + player.r + 12) {
          onKillPlayer();
          return;
        }
        this.state = 'recover';
        this.recoverTimer = 0.85;
        this.targetX = this.x;
        this.targetY = this.y;
      }
      return;
    }

    if (this.state === 'recover') {
      this.recoverTimer -= dt;
      if (this.recoverTimer <= 0) {
        this.state = 'search';
        this.searchTimer = 1.9;
        this.counterPingCd = 1.45;
      }
      return;
    }

    if (this.state === 'pause') {
      this.pauseTimer -= dt;
      if (this.pauseTimer <= 0) {
        this.state = 'chase';
      }
      return;
    }

    if (this.state === 'listen') {
      this.listenTimer -= dt;
      if (this.listenTimer <= 0) {
        this.state = 'patrol';
        this.nextListenCd = this.cfg.listenCd;
        this._pickSmartPatrol(now);
      }
      return;
    }

    let speed = this.map.hunterSpeed.patrol * frenzyMul;

    if (this.state === 'patrol') {
      if (this.frenzy) {
        this.targetX = this.map.exit.x;
        this.targetY = this.map.exit.y;
        this.cutoffCell = -1;
        speed = this.map.hunterSpeed.investigate * frenzyMul;
      } else {
        // Active Info-Gain listen at forks when entropy is medium/high and outer ring holds mass!
        if (
          this.initialGrace <= 0 &&
          this.nextListenCd <= 0 &&
          this.cellDeg[hCell] >= 3 &&
          this.entropyNorm >= this.cfg.listenEnt &&
          this._ringMass(hCell, 9, 14) >= this.cfg.listenMass
        ) {
          this.state = 'listen';
          this.listenTimer = 1.35;
          this.nextListenCd = this.cfg.listenCd;
          audio.hunterListenClick(player.x, this.lastPortal);
          sonar.emit(this.map, this.x, this.y, {
            rays: 42, maxDist: 130, speed: 240,
            r: 255, g: 42, b: 75, strength: 0.45, bounce: false,
          });
          return;
        }

        // Rolling active counter-ping while sweeping/investigating (when enabled!)
        if (
          this.cfg.mobilePingCd > 0 &&
          this.initialGrace <= 0 &&
          (this.map.counterPing || this.falseAlarms >= 1) &&
          this.mobilePingTimer <= 0 &&
          this.silenceAge >= this.cfg.pingSilence &&
          this._ringMass(hCell, 3, 7) >= this.cfg.pingMass
        ) {
          this.mobilePingTimer = this.cfg.mobilePingCd;
          audio.hunterPing(player.x, this.lastPortal);
          sonar.emit(this.map, this.x, this.y, {
            rays: 96, maxDist: 280, speed: 340,
            r: 255, g: 42, b: 75, strength: 0.9, isHunterPing: true,
          });
        }

        // Dynamic graph cut-off even from patrol when belief concentrates!
        const newCut = this.cutoffCdTimer > 0 ? -1 :
          (this.cutoffLockTimer > 0 && this.cutoffCell >= 0 ? this.cutoffCell : this._computeCutoffCell(hCell));
        if (newCut >= 0) {
          const cx = this._cellCenterX(newCut);
          const cy = this._cellCenterY(newCut);
          const nearCut = Math.hypot(this.x - cx, this.y - cy) < 22;
          if (this.cfg.flushOnCutoffArrive && nearCut && this.peakCell >= 0) {
            this.cutoffCell = -1;
            this.cutoffLockTimer = 0;
            this.cutoffCdTimer = this.cfg.cutoffCd || 0;
            this.targetX = this._cellCenterX(this.peakCell);
            this.targetY = this._cellCenterY(this.peakCell);
            this.state = 'investigate';
            speed = this.map.hunterSpeed.investigate * frenzyMul;
          } else {
            if (this.cutoffCell !== newCut) {
              if (this.cutoffSoundCd <= 0) {
                this.cutoffSoundCd = 6.0;
                if (audio.hunterCutoff) audio.hunterCutoff(player.x, this.lastPortal);
              }
              if (this.cfg.cutoffLock > 0) this.cutoffLockTimer = this.cfg.cutoffLock;
            }
            this.cutoffCell = newCut;
            this.targetX = cx;
            this.targetY = cy;
            speed = (this.cfg.cutoffSpeedChase ? this.map.hunterSpeed.chase : this.map.hunterSpeed.investigate) * frenzyMul;
          }
        } else {
          this.cutoffCell = -1;
          if (Math.hypot(this.x - this.targetX, this.y - this.targetY) < 22) {
            if (this.activeNode) this.activeNode.lastVisited = now;
            this._pickSmartPatrol(now);
          }
        }
      }
    } else if (this.state === 'investigate') {
      speed = this.map.hunterSpeed.investigate * frenzyMul;
      // When NOT locked by a decoy bolt, cut off the predicted path with hysteresis!
      if (!this.investigatingBolt && !this.frenzy) {
        const dHP = this.peakCell >= 0 ? this.map.distTable[hCell * N_CELLS + this.peakCell] : 99;
        const canCut = this.cutoffCdTimer <= 0 && dHP > 4;
        const newCut = !canCut ? -1 :
          (this.cutoffLockTimer > 0 && this.cutoffCell >= 0 ? this.cutoffCell : this._computeCutoffCell(hCell));
        if (newCut >= 0) {
          const cx = this._cellCenterX(newCut);
          const cy = this._cellCenterY(newCut);
          if (this.cfg.flushOnCutoffArrive && Math.hypot(this.x - cx, this.y - cy) < 22 && this.peakCell >= 0) {
            this.cutoffCell = -1;
            this.cutoffLockTimer = 0;
            this.cutoffCdTimer = this.cfg.cutoffCd || 0;
            this.targetX = this._cellCenterX(this.peakCell);
            this.targetY = this._cellCenterY(this.peakCell);
          } else {
            if (this.cutoffCell !== newCut) {
              if (this.cutoffSoundCd <= 0) {
                this.cutoffSoundCd = 6.0;
                if (audio.hunterCutoff) audio.hunterCutoff(player.x, this.lastPortal);
              }
              if (this.cfg.cutoffLock > 0) this.cutoffLockTimer = this.cfg.cutoffLock;
            }
            this.cutoffCell = newCut;
            this.targetX = cx;
            this.targetY = cy;
            if (this.cfg.cutoffSpeedChase) speed = this.map.hunterSpeed.chase * frenzyMul;
          }
        } else {
          this.cutoffCell = -1;
        }
      }
      if (Math.hypot(this.x - this.targetX, this.y - this.targetY) < 22) {
        const wasBolt = this.investigatingBolt;
        const cutThrow = this.pendingCutToThrow;
        this.investigatingBolt = false;
        this.pendingCutToThrow = false;
        if (wasBolt) {
          this.falseAlarms++;
          if (cutThrow && this.estThrowCell >= 0) {
            if (this.map.counterPing || this.falseAlarms >= 1) {
              audio.hunterPing(player.x, this.lastPortal);
              sonar.emit(this.map, this.x, this.y, {
                rays: 96, maxDist: 280, speed: 340,
                r: 255, g: 42, b: 75, strength: 0.9, isHunterPing: true,
              });
            }
            this.targetX = this._cellCenterX(this.estThrowCell);
            this.targetY = this._cellCenterY(this.estThrowCell);
            this.state = 'investigate';
            this.searchTimer = 2.0;
            this.counterPingCd = 1.6;
          } else {
            this.state = 'search';
            this.searchTimer = 2.2;
            this.counterPingCd = this.falseAlarms >= 1 ? 0.1 : 0.8;
          }
        } else if (
          this.cfg.skipStaleSearch &&
          this.peakCell >= 0 &&
          this.peakVal >= this.cfg.cutoffPeak &&
          this.map.distTable[hCell * N_CELLS + this.peakCell] >= 4
        ) {
          // Peak belief already drifted away -> don't waste 2.0s staring at empty floor!
          this.targetX = this._cellCenterX(this.peakCell);
          this.targetY = this._cellCenterY(this.peakCell);
          this.state = 'investigate';
          this.searchTimer = 1.8;
        } else {
          this.state = 'search';
          this.searchTimer = this.cfg.fastSearchDur;
          this.counterPingCd = Math.min(0.55, this.cfg.fastSearchDur * 0.35);
        }
      }
    } else if (this.state === 'search') {
      speed = 0;
      this.searchTimer -= dt;
      if (this.map.counterPing || this.falseAlarms >= 1) {
        this.counterPingCd -= dt;
        const ringM = this._ringMass(hCell, 3, 7);
        if (this.counterPingCd <= 0 && (ringM >= this.cfg.pingMass || this.silenceAge >= this.cfg.pingSilence)) {
          this.counterPingCd = 1.85;
          audio.hunterPing(player.x, this.lastPortal);
          sonar.emit(this.map, this.x, this.y, {
            rays: 96, maxDist: 280, speed: 340,
            r: 255, g: 42, b: 75, strength: 0.9, isHunterPing: true,
          });
        }
      }
      if (this.searchTimer <= 0) {
        this.state = 'patrol';
        this.cutoffCell = -1;
        this._pickSmartPatrol(now);
      }
    } else if (this.state === 'chase') {
      speed = this.map.hunterSpeed.chase * frenzyMul;
      if (losP && distP < 48) {
        this.targetX = player.x;
        this.targetY = player.y;
        this.cutoffCell = -1;
        this.cutoffLockTimer = 0;
      } else {
        const dHP = this.peakCell >= 0 ? this.map.distTable[hCell * N_CELLS + this.peakCell] : 99;
        const canCut = this.cutoffCdTimer <= 0 && dHP > 4;
        const newCut = !canCut ? -1 :
          (this.cutoffLockTimer > 0 && this.cutoffCell >= 0 ? this.cutoffCell : this._computeCutoffCell(hCell));
        if (newCut >= 0) {
          const cx = this._cellCenterX(newCut);
          const cy = this._cellCenterY(newCut);
          if (this.cfg.flushOnCutoffArrive && Math.hypot(this.x - cx, this.y - cy) < 22 && this.peakCell >= 0) {
            this.cutoffCell = -1;
            this.cutoffLockTimer = 0;
            this.cutoffCdTimer = this.cfg.cutoffCd || 0;
            this.targetX = this._cellCenterX(this.peakCell);
            this.targetY = this._cellCenterY(this.peakCell);
          } else {
            if (this.cutoffCell !== newCut) {
              if (this.cutoffSoundCd <= 0) {
                this.cutoffSoundCd = 6.0;
                if (audio.hunterCutoff) audio.hunterCutoff(player.x, this.lastPortal);
              }
              if (this.cfg.cutoffLock > 0) this.cutoffLockTimer = this.cfg.cutoffLock;
            }
            this.cutoffCell = newCut;
            this.targetX = cx;
            this.targetY = cy;
          }
        } else {
          this.cutoffCell = -1;
          if (Math.hypot(this.x - this.targetX, this.y - this.targetY) < 18) {
            this.state = 'search';
            this.searchTimer = this.cfg.fastSearchDur;
            this.counterPingCd = Math.min(0.5, this.cfg.fastSearchDur * 0.35);
          }
        }
      }
    }

    if (speed > 0) {
      const next = findNextStep(this.map, this.x, this.y, this.targetX, this.targetY);
      const dx = next.x - this.x;
      const dy = next.y - this.y;
      const l = Math.hypot(dx, dy) || 1;
      const ndx = dx / l;
      const ndy = dy / l;

      if (this.prevDirX !== 0 || this.prevDirY !== 0) {
        const dot = ndx * this.prevDirX + ndy * this.prevDirY;
        if (dot < 0.55) {
          this.turnSlipTimer = 0.25;
          this.straightTime = 0;
        } else if (this.state === 'chase') {
          this.straightTime = Math.min(2.4, this.straightTime + dt);
        }
      }
      this.prevDirX = ndx;
      this.prevDirY = ndy;

      let effSpeed = speed;
      if (this.state === 'chase') effSpeed += this.straightTime * 13.5;
      if (this.turnSlipTimer > 0) effSpeed *= 0.62;
      moveCircle(this.map, this, ndx * effSpeed * dt, ndy * effSpeed * dt, this.r);
    } else {
      this.straightTime = 0;
    }

    if (Math.hypot(this.x - player.x, this.y - player.y) < this.r + player.r - 1) {
      onKillPlayer();
      return;
    }

    this.stepTimer -= dt * (speed > 105 ? 1.55 : speed > 0 ? 1.0 : 0);
    if (speed > 0 && this.stepTimer <= 0) {
      this.stepTimer = 0.52;
      audio.hunterStep(player.x, this.lastPortal, this.state === 'chase' || this.frenzy);
      sonar.emit(this.map, this.x, this.y, {
        rays: 36,
        maxDist: this.state === 'chase' ? 148 : 108,
        speed: 280,
        r: 255, g: 42, b: 75,
        strength: this.state === 'chase' ? 0.72 : 0.44,
        bounce: false,
      });
    }
  }
}
