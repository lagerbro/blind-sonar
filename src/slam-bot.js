import { castRay, hasLineOfSight, COLS, ROWS, N_CELLS, TILE } from './map.js';
import { HunterBayesFilter } from './hmm-filter.js';

export const SLAM_IN = 18;
export const SLAM_H = 16;
export const SLAM_OUT = 5; // [planVsEvade, tempo, ping, bolt, boltMode]
export const SLAM_ALPHA = 0.4;

export const SLAM_W_IN_OFFSET = 0;
export const SLAM_W_REC_OFFSET = SLAM_IN * SLAM_H; // 288
export const SLAM_B_H_OFFSET = SLAM_W_REC_OFFSET + SLAM_H * SLAM_H; // 544
export const SLAM_W_OUT_OFFSET = SLAM_B_H_OFFSET + SLAM_H; // 560
export const SLAM_B_OUT_OFFSET = SLAM_W_OUT_OFFSET + SLAM_H * SLAM_OUT; // 640
export const SLAM_PARAM_COUNT = SLAM_B_OUT_OFFSET + SLAM_OUT; // 645

export const SLAM_SCHEMA_HASH = 'SLAM_RNN_V3:18->16(leaky0.4)->5:fog+dial8cc+switchSafe+cocoonDist|planVsEvade,tempo,ping,bolt,boltMode';

// Hazard bitmask inside FogMap.hazards
export const HZ_GLASS = 1;
export const HZ_MOSS = 2;
export const HZ_COCOON = 4;

// Precomputed unit direction tables (zero allocation per scan)
function makeDirs(n) {
  const xs = new Float32Array(n);
  const ys = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    xs[i] = Math.cos(a);
    ys[i] = Math.sin(a);
  }
  return { xs, ys, n };
}
const DIRS_16 = makeDirs(16);
const DIRS_24 = makeDirs(24);
const DIRS_48 = makeDirs(48);
const DIRS_12 = makeDirs(12);

// Fast zero-allocation Dial's bucket queue for integer Dijkstra on 364 cells
const INF_COST = 0x3fffffff;
const MAX_BUCKETS = 512; // max cell step cost <= 240 + 44 + 55 = 339 < 512
const BUCKET_MASK = MAX_BUCKETS - 1;
const _bHead = new Int16Array(MAX_BUCKETS);
const _bNext = new Int16Array(N_CELLS);
const _bPrev = new Int16Array(N_CELLS);
const _bPos = new Int16Array(N_CELLS); // current bucket index or -1
const _inCost = new Int16Array(N_CELLS);
const _visited = new Uint8Array(N_CELLS);
const _bfsQ = new Int16Array(N_CELLS);
const _bfsDist = new Int16Array(N_CELLS);

export function packSlamChampion(weights, meta = {}) {
  return {
    schemaHash: SLAM_SCHEMA_HASH,
    arch: 'Fog-of-War SLAM + Leaky RNN 18→16→5',
    paramCount: SLAM_PARAM_COUNT,
    weights: Array.from(weights, (v) => Math.round(v * 10000) / 10000),
    ...meta,
  };
}

export function validateSlamChampion(payload) {
  return !!(
    payload &&
    payload.schemaHash === SLAM_SCHEMA_HASH &&
    Array.isArray(payload.weights) &&
    payload.weights.length === SLAM_PARAM_COUNT
  );
}

export class FogMap {
  constructor(W = COLS, H = ROWS) {
    this.W = W;
    this.H = H;
    this.N = W * H;
    this.cells = new Uint8Array(this.N);   // 0=UNKNOWN, 1=FREE, 2=WALL
    this.hazards = new Uint8Array(this.N); // 1=GLASS, 2=MOSS, 4=COCOON
    this.dirty = true;
    this.knownFreeCount = 0;
    this.knownWallCount = 0;
  }

  reset() {
    this.cells.fill(0);
    this.hazards.fill(0);
    this.dirty = true;
    this.knownFreeCount = 0;
    this.knownWallCount = 0;
  }

  revealFree(idx, hazardMask) {
    if (this.cells[idx] === 0) {
      this.cells[idx] = 1; // 0 -> 1 does NOT set dirty (optimistic planner!)
      this.knownFreeCount++;
    }
    if (this.hazards[idx] !== hazardMask) {
      this.hazards[idx] = hazardMask;
      this.dirty = true;
    }
  }

  revealWall(idx) {
    if (this.cells[idx] !== 2) {
      if (this.cells[idx] === 1) this.knownFreeCount--;
      this.cells[idx] = 2;
      this.knownWallCount++;
      this.dirty = true;
    }
  }

  clearCocoon(idx) {
    if (this.hazards[idx] & HZ_COCOON) {
      this.hazards[idx] &= ~HZ_COCOON;
      this.dirty = true;
    }
  }

  // Exact 2D DDA trace that reveals every traversed free cell and the hit wall cell
  traceRay(map, ox, oy, dx, dy, maxDist, cocoonCells) {
    const gridU8 = map.gridU8;
    let c = Math.floor(ox / TILE);
    let r = Math.floor(oy / TILE);
    if (c < 0 || c >= this.W || r < 0 || r >= this.H) return maxDist;

    // Reveal starting cell
    const sIdx = r * this.W + c;
    if (gridU8[sIdx] === 1) {
      this.revealWall(sIdx);
      return 0;
    }
    this.revealFree(sIdx, cellHazardMask(gridU8[sIdx], cocoonCells[sIdx]));

    const stepX = dx > 0 ? 1 : (dx < 0 ? -1 : 0);
    const stepY = dy > 0 ? 1 : (dy < 0 ? -1 : 0);
    const invDx = stepX !== 0 ? 1 / dx : 0;
    const invDy = stepY !== 0 ? 1 / dy : 0;
    const tDeltaX = stepX !== 0 ? Math.abs(TILE * invDx) : 1e30;
    const tDeltaY = stepY !== 0 ? Math.abs(TILE * invDy) : 1e30;
    let tMaxX = stepX > 0 ? ((c + 1) * TILE - ox) * invDx : (stepX < 0 ? (c * TILE - ox) * invDx : 1e30);
    let tMaxY = stepY > 0 ? ((r + 1) * TILE - oy) * invDy : (stepY < 0 ? (r * TILE - oy) * invDy : 1e30);

    let t = 0;
    for (let iter = 0; iter < 48; iter++) {
      if (tMaxX < tMaxY) {
        t = tMaxX;
        if (t > maxDist) return maxDist;
        c += stepX;
        tMaxX += tDeltaX;
      } else {
        t = tMaxY;
        if (t > maxDist) return maxDist;
        r += stepY;
        tMaxY += tDeltaY;
      }
      if (c < 0 || c >= this.W || r < 0 || r >= this.H) return t;
      const idx = r * this.W + c;
      if (gridU8[idx] === 1) {
        this.revealWall(idx);
        return t;
      }
      this.revealFree(idx, cellHazardMask(gridU8[idx], cocoonCells[idx]));
    }
    return maxDist;
  }
}

function cellHazardMask(tileVal, hasLiveCocoon) {
  let m = 0;
  if (tileVal === 2) m |= HZ_GLASS;
  else if (tileVal === 3) m |= HZ_MOSS;
  if (hasLiveCocoon) m |= HZ_COCOON;
  return m;
}

function cellIdxAt(x, y) {
  const c = Math.max(0, Math.min(COLS - 1, Math.floor(x / TILE)));
  const r = Math.max(0, Math.min(ROWS - 1, Math.floor(y / TILE)));
  return r * COLS + c;
}

export class SlamBotController {
  constructor(weights, opts = {}) {
    this.weights = weights;
    this.opts = opts;
    this.fog = new FogMap(COLS, ROWS);
    this.hmm = new HunterBayesFilter(COLS, ROWS);
    this.planDist = new Int32Array(N_CELLS);
    this.evadeDist = new Int16Array(N_CELLS);
    this.dangerHeat = new Float32Array(N_CELLS); // memory of recent windups & hunter steps
    this.cocoonLive = new Uint8Array(N_CELLS); // scratched from map.cocoons ONLY for ray hits
    this.h = new Float32Array(SLAM_H);
    this.inputs = new Float32Array(SLAM_IN);
    this.resetMemory();
  }

  resetMemory() {
    this.fog.reset();
    this.hmmInitialized = false;
    this.planDist.fill(INF_COST);
    this.evadeDist.fill(-1);
    this.dangerHeat.fill(0);
    this.cocoonLive.fill(0);
    this.h.fill(0);
    this.lastCoolCell = -1;
    this.waitingCool = false;

    // Honest goal belief
    this.knownGoalCells = [];   // discovered inactive switch cells (indices)
    this.exitKnownCell = -1;    // discovered exit cell index (when pinged or siren roaring)
    this.arcDx = 0;
    this.arcDy = 0;
    this.goalFresh = 0;         // decays 1 -> 0 over 10s after ping
    this.lastGoalCell = -1;
    this.lastTargetCell = -1;

    // Honest sound belief
    this.soundCell = -1;
    this.lastPlannedSoundCell = -1;
    this.lastPlannedSoundActive = false;
    this.soundFresh = 0;
    this.soundIntensity = 0;
    this.prevSoundIntensity = 0;
    this.soundSampleTimer = 0;
    this.closingIn = false;
    this.timeSincePing = 0;
    this.lastPlanPathLen = 0;
    this.counterPingWarn = 0;
    this.listenWarn = 0;
    this.imminentDanger = 0;
    this.falseAlarmsEst = 0;
    this.falseAlarmDecay = 35;

    // Plan cache
    this.planDx = 0;
    this.planDy = 0;
    this.evadeDx = 0;
    this.evadeDy = 0;
    this.nextPlanCell = -1;
    this.replanCd = 0;
    this.lastPlayerCell = -1;

    // Action cooldowns / RNN rate (20 Hz)
    this.thinkTimer = 0;
    this.boltCd = 0;
    this.pingCd = 0;
    this.lastOut = new Float32Array(SLAM_OUT);
    this.thought = 'Разведка';

    // Trainer diagnostics flags
    this.wastedBoltFlag = false;
    this.pingedFreshFlag = false;
    this.discoveredGoalCount = 0; // monotonic count of unique objectives revealed by ping!
    this.discoveredGoals = new Set();
    this.needsInitialScan = true;
    this.skippedFrontiers = new Uint8Array(N_CELLS);
  }

  _syncCocoonLookup(map) {
    this.cocoonLive.fill(0);
    for (let i = 0; i < map.cocoons.length; i++) {
      const cc = map.cocoons[i];
      if (cc.state === 'idle' || cc.state === 'charging') {
        this.cocoonLive[cellIdxAt(cc.x, cc.y)] = 1;
      }
    }
  }

  _scanDirs(map, ox, oy, dirs, maxDist) {
    this._syncCocoonLookup(map);
    for (let i = 0; i < dirs.n; i++) {
      this.fog.traceRay(map, ox, oy, dirs.xs[i], dirs.ys[i], maxDist, this.cocoonLive);
    }
  }

  // Honest initial spawn wave (185px) — identical to what the human player sees at 0.0s!
  observeSpawnWave(map, px, py) {
    this._scanDirs(map, px, py, DIRS_48, 185);
    this.hmm.reset(this.fog, cellIdxAt(px, py));
    this.hmmInitialized = true;
    this.fog.dirty = true;
  }

  // Called by game loop/trainer when the player actually emits a ping
  observePing(map, px, py, maxDist = 420) {
    this._scanDirs(map, px, py, DIRS_48, maxDist);

    // Check honest resonance on inactive switches or exit
    const allSwActive = map.switches.every((s) => s.active);
    let bestArcDist = 1e9;
    let arcFound = false;
    let exactFound = false;

    if (!allSwActive) {
      for (let i = 0; i < map.switches.length; i++) {
        const sw = map.switches[i];
        if (sw.active) continue;
        const d = Math.hypot(sw.x - px, sw.y - py);
        if (d <= maxDist - 10) {
          const ci = cellIdxAt(sw.x, sw.y);
          if (!this.knownGoalCells.includes(ci)) this.knownGoalCells.push(ci);
          const dk = `S:${ci}`;
          if (!this.discoveredGoals.has(dk)) {
            this.discoveredGoals.add(dk);
            this.discoveredGoalCount++;
          }
          exactFound = true;
        } else if (d < bestArcDist) {
          bestArcDist = d;
          this.arcDx = (sw.x - px) / (d || 1);
          this.arcDy = (sw.y - py) / (d || 1);
          arcFound = true;
        }
      }
    } else {
      const ex = map.exit;
      const d = Math.hypot(ex.x - px, ex.y - py);
      if (d <= maxDist - 10) {
        this.exitKnownCell = cellIdxAt(ex.x, ex.y);
        const dk = `E:${this.exitKnownCell}`;
        if (!this.discoveredGoals.has(dk)) {
          this.discoveredGoals.add(dk);
          this.discoveredGoalCount++;
        }
        exactFound = true;
      } else {
        this.arcDx = (ex.x - px) / (d || 1);
        this.arcDy = (ex.y - py) / (d || 1);
        arcFound = true;
      }
    }

    if (exactFound || arcFound) this.goalFresh = 1.0;
    this.fog.dirty = true;
  }

  // Called by game loop/trainer when a thrown bolt impacts
  observeBoltImpact(map, bx, by) {
    this._scanDirs(map, bx, by, DIRS_24, 180);
  }

  // Called when a cocoon finishes exploding
  observeCocoonSpent(cx, cy) {
    const ci = cellIdxAt(cx, cy);
    this.fog.clearCocoon(ci);
    this.hmm.onBait(ci);
  }

  // Called when a switch finishes activating
  observeSwitchDone(sx, sy) {
    const ci = cellIdxAt(sx, sy);
    this.knownGoalCells = this.knownGoalCells.filter((c) => c !== ci);
    this.lastTargetCell = -1;
    this.fog.dirty = true;
  }

  // Legacy-compatible notification hook (honest goal ping / exit siren)
  notifyGoal(px, py, gx, gy, freshness = 1.0, isExactExit = false) {
    const d = Math.hypot(gx - px, gy - py);
    if (d > 1) {
      this.arcDx = (gx - px) / d;
      this.arcDy = (gy - py) / d;
    }
    this.goalFresh = Math.max(this.goalFresh, freshness);
    if (isExactExit) {
      this.exitKnownCell = cellIdxAt(gx, gy);
      this.fog.dirty = true;
    }
  }

  _paintHeat(centerCell, radius, amount) {
    if (centerCell < 0 || centerCell >= N_CELLS) return;
    const cr = (centerCell / COLS) | 0;
    const cc = centerCell - cr * COLS;
    const rCeil = Math.ceil(radius);
    for (let dr = -rCeil; dr <= rCeil; dr++) {
      const r = cr + dr;
      if (r < 0 || r >= ROWS) continue;
      for (let dc = -rCeil; dc <= rCeil; dc++) {
        const c = cc + dc;
        if (c < 0 || c >= COLS) continue;
        const d = Math.hypot(dc, dr);
        if (d > radius) continue;
        const idx = r * COLS + c;
        const v = amount * (1 - d / (radius + 1.0));
        if (v > this.dangerHeat[idx]) this.dangerHeat[idx] = Math.min(1.0, v);
      }
    }
    this.fog.dirty = true;
  }

  // Honest auditory threat update (called ONLY when hunter emits a sound)
  notifyHunterSound(px, py, portalX, portalY, bfsTiles, kind = 'step') {
    if (bfsTiles < 0 || bfsTiles > 16) return;
    // Estimate sound cell in player's direction toward the portal/sound source
    // (capped within heard distance so we don't leak exact coordinates behind multiple walls!)
    const dx = portalX - px;
    const dy = portalY - py;
    const l = Math.hypot(dx, dy) || 1;
    const estPx = Math.min(bfsTiles * TILE, 5.5 * TILE);
    const estX = Math.max(TILE * 0.5, Math.min(COLS * TILE - TILE * 0.5, px + (dx / l) * (l > estPx ? estPx : l)));
    const estY = Math.max(TILE * 0.5, Math.min(ROWS * TILE - TILE * 0.5, py + (dy / l) * (l > estPx ? estPx : l)));
    this.soundCell = cellIdxAt(estX, estY);
    this.soundFresh = 1.0;
    this.soundIntensity = Math.max(0.12, 1 - bfsTiles / 16);

    const hKind = (kind === 'ping' || kind === true) ? 'ping' : (kind === 'listen' ? 'listen' : (kind === 'windup' ? 'windup' : 'step'));
    this.hmm.onSound(this.fog, this.soundCell, bfsTiles, hKind);

    if (hKind === 'ping') {
      this.counterPingWarn = 1.0;
    } else if (hKind === 'listen') {
      this.listenWarn = 1.0;
    } else if (hKind === 'windup') {
      this.imminentDanger = 1.0;
      this.falseAlarmsEst = 0;
      this.falseAlarmDecay = 35;
      // Paint danger zone ONLY on actual lunge/windup so bot flanks away instead of looping 10x!
      this._paintHeat(cellIdxAt(px, py), 3.2, 0.9);
      this._paintHeat(this.soundCell, 3.0, 0.9);
    }
    this.lastCoolCell = this.soundCell;
  }

  notifyBoltReaction(reaction, bx, by) {
    if (reaction === 'fooled' || reaction === 'ping_trap') {
      this.falseAlarmsEst = Math.min(2, this.falseAlarmsEst + 1);
      this.falseAlarmDecay = 35;
      if (bx !== undefined && by !== undefined) this.hmm.onBait(cellIdxAt(bx, by));
    } else if (reaction === 'adapted') {
      this.falseAlarmsEst = 2;
      this.falseAlarmDecay = 35;
    }
  }

  _pickTargetCell(map, pCell, px, py) {
    const allSwActive = map.switches.every((s) => s.active);

    this.waitingCool = false;
    if (allSwActive) {
      if (this.exitKnownCell >= 0) return this.exitKnownCell;
    } else {
      // Drop any known switch cell if it's already active (edge safety)
      if (this.knownGoalCells.length > 0) {
        const soundActive = this.soundFresh >= 0.15 && this.soundCell >= 0;
        const scR = soundActive ? ((this.soundCell / COLS) | 0) : -99;
        const scC = soundActive ? (this.soundCell - scR * COLS) : -99;
        const scX = scC * TILE + TILE * 0.5;
        const scY = scR * TILE + TILE * 0.5;

        // CRN-1000 WINNER (84.2%): Macro-HMM switch ordering (alpha=80) when >= 2 switches are known!
        // Never distorts graph weights on S1-S2; picks the safer wing on S3-S5.
        if (this.knownGoalCells.length >= 2) {
          let bestCell = this.knownGoalCells[0];
          let bestScore = 1e9;
          for (let i = 0; i < this.knownGoalCells.length; i++) {
            const ci = this.knownGoalCells[i];
            const cr = (ci / COLS) | 0;
            const cc = ci - cr * COLS;
            const tx = cc * TILE + TILE * 0.5;
            const ty = cr * TILE + TILE * 0.5;
            let sumBel = 0;
            for (let k = 1; k <= 5; k++) {
              const t = k / 5;
              const sc = cellIdxAt(px + (tx - px) * t, py + (ty - py) * t);
              const sr = (sc / COLS) | 0;
              const scc = sc - sr * COLS;
              for (let dr = -1; dr <= 1; dr++) {
                const rr = sr + dr;
                if (rr < 0 || rr >= ROWS) continue;
                for (let dc = -1; dc <= 1; dc++) {
                  const cc2 = scc + dc;
                  if (cc2 < 0 || cc2 >= COLS) continue;
                  sumBel += this.hmm.bel[rr * COLS + cc2];
                }
              }
            }
            const score = Math.hypot(tx - px, ty - py) / TILE + 80 * sumBel;
            if (score < bestScore) { bestScore = score; bestCell = ci; }
          }
          return bestCell;
        }

        let bestCell = this.knownGoalCells[0];
        let bestScore = 1e9;
        for (let i = 0; i < this.knownGoalCells.length; i++) {
          const ci = this.knownGoalCells[i];
          const cr = (ci / COLS) | 0;
          const cc = ci - cr * COLS;
          const tx = cc * TILE + TILE * 0.5;
          const ty = cr * TILE + TILE * 0.5;
          const dTiles = Math.hypot(tx - px, ty - py) / TILE;
          let score = dTiles + this.dangerHeat[ci] * 18;

          // S3 smart routing: prefer the switch whose path avoids last heard hunter sound!
          if (soundActive && this.knownGoalCells.length > 1) {
            const dSwitchToSound = Math.hypot(tx - scX, ty - scY) / TILE;
            if (dSwitchToSound < 6) {
              score += 14 * this.soundFresh * (1 - dSwitchToSound / 6);
            }
            const vx = tx - px, vy = ty - py;
            const vLen2 = vx * vx + vy * vy;
            if (vLen2 > 1) {
              const tProj = Math.max(0, Math.min(1, ((scX - px) * vx + (scY - py) * vy) / vLen2));
              const projX = px + vx * tProj, projY = py + vy * tProj;
              const segDist = Math.hypot(scX - projX, scY - projY) / TILE;
              if (segDist < 4.5 && tProj > 0.12 && tProj < 0.98) {
                score += 12 * this.soundFresh * (1 - segDist / 4.5);
              }
            }
          }

          if (score < bestScore) { bestScore = score; bestCell = ci; }
        }

        // If the best remaining switch is STILL HOT (hunter just lunged there!),
        // pick a quiet staging cell 4-6 tiles away (bot keeps moving to flank — never freezes in a corner!)
        if (this.dangerHeat[bestCell] > 0.5) {
          const br = (bestCell / COLS) | 0;
          const bc = bestCell - br * COLS;
          let quietCell = -1;
          let quietScore = 1e9;
          for (let i = 0; i < N_CELLS; i++) {
            if (this.fog.cells[i] !== 1) continue;
            if (this.dangerHeat[i] > 0.25) continue;
            if (this.fog.hazards[i] & HZ_COCOON) continue;
            const r = (i / COLS) | 0;
            const c = i - r * COLS;
            const dToSw = Math.hypot(c - bc, r - br);
            if (dToSw < 4.0 || dToSw > 7.5) continue;
            const dToP = Math.hypot(c * TILE + 20 - px, r * TILE + 20 - py) / TILE;
            const qs = Math.abs(dToSw - 5.2) * 2.0 + dToP * 0.4 + this.dangerHeat[i] * 30;
            if (qs < quietScore) { quietScore = qs; quietCell = i; }
          }
          if (quietCell >= 0) {
            this.waitingCool = true;
            return quietCell;
          }
        }
        return bestCell;
      }
    }

    // Have an arc direction from last ping -> pick best UNKNOWN frontier aligned with arc
    const pR = (pCell / COLS) | 0;
    const pC = pCell - pR * COLS;
    const useArc = this.goalFresh > 0.08 && (this.arcDx !== 0 || this.arcDy !== 0);
    let bestCell = -1;
    let bestScore = -1e9;

    const cells = this.fog.cells;
    for (let i = 0; i < N_CELLS; i++) {
      if (cells[i] !== 0 || this.skippedFrontiers[i]) continue;
      const r = (i / COLS) | 0;
      const c = i - r * COLS;
      // Ignore border outer wall ring as frontier preference unless nothing else exists
      if (c === 0 || c === COLS - 1 || r === 0 || r === ROWS - 1) continue;
      // Check if adjacent to at least one known FREE cell (true frontier)
      const isFrontier =
        (c + 1 < COLS && cells[i + 1] === 1) ||
        (c > 0 && cells[i - 1] === 1) ||
        (r + 1 < ROWS && cells[i + COLS] === 1) ||
        (r > 0 && cells[i - COLS] === 1);
      if (!isFrontier) continue;

      const dx = c - pC;
      const dy = r - pR;
      const dist = Math.hypot(dx, dy) || 1;
      if (useArc) {
        const align = (dx / dist) * this.arcDx + (dy / dist) * this.arcDy;
        const score = align * 14 - dist * 0.45;
        if (score > bestScore) { bestScore = score; bestCell = i; }
      } else {
        const score = -dist;
        if (score > bestScore) { bestScore = score; bestCell = i; }
      }
    }

    if (bestCell >= 0) return bestCell;
    // Fallback: any interior non-wall UNKNOWN cell
    for (let i = 0; i < N_CELLS; i++) {
      if (cells[i] === 0 && !this.skippedFrontiers[i]) {
        const r = (i / COLS) | 0;
        const c = i - r * COLS;
        if (c > 0 && c < COLS - 1 && r > 0 && r < ROWS - 1) return i;
      }
    }
    this.skippedFrontiers.fill(0);
    return pCell;
  }

  _buildCellCosts(soundActive) {
    const cells = this.fog.cells;
    const hazards = this.fog.hazards;
    const scR = soundActive ? ((this.soundCell / COLS) | 0) : -99;
    const scC = soundActive ? (this.soundCell - scR * COLS) : -99;

    // CRN-1000 WINNER (84.2%): fast direct routing without cocoon/glass detour penalties!
    // (One-shot cocoons act as free decoys & glass detours slow escape into the hunter.
    //  Only the proven +18 soundPenalty is kept — removing it crashes CRN-1000 to 68.5%!)
    const o = this.opts;
    for (let i = 0; i < N_CELLS; i++) {
      const st = cells[i];
      if (st === 2) { _inCost[i] = -1; continue; }
      if (st === 0) _inCost[i] = 3;
      else if (o.h3GlassCost && (hazards[i] & HZ_GLASS)) _inCost[i] = soundActive ? 44 : 24;
      else _inCost[i] = (hazards[i] & HZ_MOSS) ? 1 : 2;
    }
    if (o.h1CcGraph) {
      for (let i = 0; i < N_CELLS; i++) {
        if (_inCost[i] >= 0 && (hazards[i] & HZ_COCOON)) _inCost[i] = 240;
      }
    }
    // Apply honest sound penalty radius 3 (CRN-1000 proved +55 dangerHeat routing detours hurt -1.2% overall,
    // while keeping dangerHeat strictly for _pickTargetCell's waitingCool anti-loop keeps U32R63 clean!)
    if (soundActive) {
      for (let dr = -3; dr <= 3; dr++) {
        const r = scR + dr;
        if (r < 0 || r >= ROWS) continue;
        for (let dc = -3; dc <= 3; dc++) {
          const c = scC + dc;
          if (c < 0 || c >= COLS) continue;
          const d = Math.hypot(dc, dr);
          if (d > 3.01) continue;
          const idx = r * COLS + c;
          if (_inCost[idx] >= 0) {
            _inCost[idx] += Math.round(18 * this.soundFresh * (1 - d / 4));
          }
        }
      }
    }
  }

  _runDialDijkstra(targetCell) {
    const dist = this.planDist;
    dist.fill(INF_COST);
    _visited.fill(0);
    _bHead.fill(-1);
    _bNext.fill(-1);
    _bPrev.fill(-1);
    _bPos.fill(-1);

    if (targetCell < 0 || targetCell >= N_CELLS || _inCost[targetCell] < 0) return;

    const pushBucket = (v, b) => {
      const old = _bHead[b];
      _bPrev[v] = -1;
      _bNext[v] = old;
      if (old !== -1) _bPrev[old] = v;
      _bHead[b] = v;
      _bPos[v] = b;
    };
    const unlinkBucket = (v) => {
      const b = _bPos[v];
      if (b === -1) return;
      const pv = _bPrev[v];
      const nv = _bNext[v];
      if (pv !== -1) _bNext[pv] = nv;
      else _bHead[b] = nv;
      if (nv !== -1) _bPrev[nv] = pv;
      _bPrev[v] = -1;
      _bNext[v] = -1;
      _bPos[v] = -1;
    };

    dist[targetCell] = 0;
    let curBucket = 0;
    pushBucket(targetCell, 0);
    let remaining = 1;

    while (remaining > 0) {
      let u = -1;
      for (let guard = 0; guard < MAX_BUCKETS; guard++) {
        const b = curBucket & BUCKET_MASK;
        if (_bHead[b] !== -1) {
          u = _bHead[b];
          unlinkBucket(u);
          break;
        }
        curBucket++;
      }
      if (u === -1) break;
      remaining--;
      if (_visited[u]) continue;
      _visited[u] = 1;

      const du = dist[u];
      const r = (u / COLS) | 0;
      const c = u - r * COLS;
      const stepCost = _inCost[u] >= 0 ? _inCost[u] : 2;
      const nd = du + stepCost;

      const relax = (v) => {
        if (_inCost[v] < 0 || _visited[v] || nd >= dist[v]) return;
        const wasQueued = _bPos[v] !== -1;
        if (wasQueued) unlinkBucket(v);
        else remaining++;
        dist[v] = nd;
        pushBucket(v, nd & BUCKET_MASK);
      };

      if (c + 1 < COLS) relax(u + 1);
      if (c > 0) relax(u - 1);
      if (r + 1 < ROWS) relax(u + COLS);
      if (r > 0) relax(u - COLS);
    }
  }

  _runEvadeBfs(soundCell) {
    const dist = this.evadeDist;
    dist.fill(-1);
    if (soundCell < 0 || this.fog.cells[soundCell] === 2) return;
    dist[soundCell] = 0;
    _bfsQ[0] = soundCell;
    let head = 0, tail = 1;
    const cells = this.fog.cells;
    while (head < tail) {
      const u = _bfsQ[head++];
      const nd = dist[u] + 1;
      const r = (u / COLS) | 0;
      const c = u - r * COLS;
      if (c + 1 < COLS && cells[u + 1] !== 2 && dist[u + 1] === -1) { dist[u + 1] = nd; _bfsQ[tail++] = u + 1; }
      if (c > 0 && cells[u - 1] !== 2 && dist[u - 1] === -1) { dist[u - 1] = nd; _bfsQ[tail++] = u - 1; }
      if (r + 1 < ROWS && cells[u + COLS] !== 2 && dist[u + COLS] === -1) { dist[u + COLS] = nd; _bfsQ[tail++] = u + COLS; }
      if (r > 0 && cells[u - COLS] !== 2 && dist[u - COLS] === -1) { dist[u - COLS] = nd; _bfsQ[tail++] = u - COLS; }
    }
  }

  _updateSteerVectors(px, py, pCell, soundActive) {
    const pR = (pCell / COLS) | 0;
    const pC = pCell - pR * COLS;
    const cells = this.fog.cells;
    const hazards = this.fog.hazards;

    // 1) Plan vector via steepest descent of planDist
    let bestPlan = pCell;
    let bestPD = this.planDist[pCell];
    const checkP = (nb) => {
      if (cells[nb] === 2) return;
      if (this.planDist[nb] < bestPD) { bestPD = this.planDist[nb]; bestPlan = nb; }
    };
    if (pC + 1 < COLS) checkP(pCell + 1);
    if (pC > 0) checkP(pCell - 1);
    if (pR + 1 < ROWS) checkP(pCell + COLS);
    if (pR > 0) checkP(pCell - COLS);

    this.nextPlanCell = bestPlan;
    if (bestPlan !== pCell) {
      const nr = (bestPlan / COLS) | 0;
      const nc = bestPlan - nr * COLS;
      const tx = nc * TILE + TILE * 0.5;
      const ty = nr * TILE + TILE * 0.5;
      const dx = tx - px, dy = ty - py;
      const l = Math.hypot(dx, dy) || 1;
      this.planDx = dx / l;
      this.planDy = dy / l;
    } else if (this.lastTargetCell === pCell && this.goalFresh > 0.05) {
      this.planDx = 0; this.planDy = 0;
    } else {
      this.planDx = this.arcDx; this.planDy = this.arcDy;
    }

    // 2) Evade vector via steepest ascent of evadeDist
    if (soundActive && this.evadeDist[pCell] >= 0) {
      let bestEv = pCell;
      let bestEScore = this.evadeDist[pCell] * 10;
      const checkE = (nb) => {
        if (cells[nb] === 2 || this.evadeDist[nb] < 0) return;
        let sc = this.evadeDist[nb] * 10;
        if (hazards[nb] & HZ_COCOON) sc -= (this.opts.h1EvadeCcWall ? 60 : 6);
        if (hazards[nb] & HZ_GLASS) sc -= (this.opts.h3GlassCost ? 6 : 2);
        const nr = (nb / COLS) | 0;
        const nc = nb - nr * COLS;
        let openDeg = 0;
        if (nc + 1 < COLS && cells[nb + 1] !== 2) openDeg++;
        if (nc > 0 && cells[nb - 1] !== 2) openDeg++;
        if (nr + 1 < ROWS && cells[nb + COLS] !== 2) openDeg++;
        if (nr > 0 && cells[nb - COLS] !== 2) openDeg++;
        if (openDeg <= 1) sc -= 14;
        // H1: Treat Chebyshev <= 1 from any known cocoon as soft-wall in evade!
        if (this.opts.h1EvadeCcWall) {
          let adjCc = false;
          for (let dr = -1; dr <= 1 && !adjCc; dr++) {
            const rr = nr + dr;
            if (rr < 0 || rr >= ROWS) continue;
            for (let dc = -1; dc <= 1; dc++) {
              const cc = nc + dc;
              if (cc < 0 || cc >= COLS) continue;
              if (hazards[rr * COLS + cc] & HZ_COCOON) { adjCc = true; break; }
            }
          }
          if (adjCc) sc -= 45;
        }
        if (sc > bestEScore) { bestEScore = sc; bestEv = nb; }
      };
      if (pC + 1 < COLS) checkE(pCell + 1);
      if (pC > 0) checkE(pCell - 1);
      if (pR + 1 < ROWS) checkE(pCell + COLS);
      if (pR > 0) checkE(pCell - COLS);
      if (bestEv !== pCell) {
        const er = (bestEv / COLS) | 0;
        const ec = bestEv - er * COLS;
        const dx = ec * TILE + TILE * 0.5 - px;
        const dy = er * TILE + TILE * 0.5 - py;
        const l = Math.hypot(dx, dy) || 1;
        this.evadeDx = dx / l;
        this.evadeDy = dy / l;
      } else {
        this.evadeDx = 0; this.evadeDy = 0;
      }
    } else {
      this.evadeDx = 0; this.evadeDy = 0;
    }
  }

  _forward(inp) {
    const w = this.weights;
    const hPrev = this.h;
    for (let i = 0; i < SLAM_H; i++) {
      let sum = w[SLAM_B_H_OFFSET + i];
      const inBase = i * SLAM_IN;
      for (let j = 0; j < SLAM_IN; j++) sum += w[inBase + j] * inp[j];
      const recBase = SLAM_W_REC_OFFSET + i * SLAM_H;
      for (let j = 0; j < SLAM_H; j++) sum += w[recBase + j] * hPrev[j];
      // Compute inline into temp? hNew needed after loop; use small local array or double-buffer
      _hNext[i] = (1 - SLAM_ALPHA) * hPrev[i] + SLAM_ALPHA * Math.tanh(sum);
    }
    for (let i = 0; i < SLAM_H; i++) hPrev[i] = _hNext[i];

    for (let i = 0; i < SLAM_OUT; i++) {
      let sum = w[SLAM_B_OUT_OFFSET + i];
      const oBase = SLAM_W_OUT_OFFSET + i * SLAM_H;
      for (let j = 0; j < SLAM_H; j++) sum += w[oBase + j] * hPrev[j];
      // Raw logits for binary heads (ping/bolt), tanh for continuous (planVsEvade/tempo/boltMode)
      this.lastOut[i] = (i === 2 || i === 3) ? sum : Math.tanh(sum);
    }
  }

  _selectBoltAim(map, px, py, boltMode, moveDx = 0, moveDy = 0) {
    // 1) If boltMode > 0.3, check known live cocoon > 5 tiles away in LOS
    if (boltMode > 0.3) {
      let bestCc = null;
      let bestD = 0;
      for (let i = 0; i < N_CELLS; i++) {
        if (!(this.fog.hazards[i] & HZ_COCOON)) continue;
        const r = (i / COLS) | 0;
        const c = i - r * COLS;
        const cx = c * TILE + TILE * 0.5;
        const cy = r * TILE + TILE * 0.5;
        const d = Math.hypot(cx - px, cy - py);
        if (d > 5 * TILE && d > bestD && hasLineOfSight(map, px, py, cx, cy)) {
          bestD = d;
          bestCc = { x: cx, y: cy };
        }
      }
      if (bestCc) return bestCc;
    }

    // 2) Otherwise pick farthest free ray strictly AWAY from our actual escape/movement vector
    // (and secondary penalty for planDir so we never pull the hunter onto our escape lane OR our goal!)
    let bestAim = null;
    let bestScore = -1e9;
    const mLen = Math.hypot(moveDx, moveDy);
    const mdx = mLen > 0.01 ? moveDx / mLen : 0;
    const mdy = mLen > 0.01 ? moveDy / mLen : 0;
    const pLen = Math.hypot(this.planDx, this.planDy);
    const pdx = pLen > 0.01 ? this.planDx / pLen : 0;
    const pdy = pLen > 0.01 ? this.planDy / pLen : 0;

    for (let i = 0; i < DIRS_12.n; i++) {
      const dx = DIRS_12.xs[i];
      const dy = DIRS_12.ys[i];
      const hit = castRay(map, px, py, dx, dy, 340);
      if (hit.t < 3.2 * TILE) continue;
      // Avoid throwing along a ray that clips a known live cocoon within 5 tiles (prevents self-jam!)
      const throwDist = Math.min(hit.t - 10, 260);
      let hitsNearCocoon = false;
      for (let cIdx = 0; cIdx < N_CELLS; cIdx++) {
        if (!(this.fog.hazards[cIdx] & HZ_COCOON)) continue;
        const cr = (cIdx / COLS) | 0;
        const cc = cIdx - cr * COLS;
        const cx = cc * TILE + TILE * 0.5 - px;
        const cy = cr * TILE + TILE * 0.5 - py;
        const proj = cx * dx + cy * dy;
        if (proj > 0 && proj < Math.min(throwDist + 18, 5 * TILE)) {
          const perp = Math.abs(cx * (-dy) + cy * dx);
          if (perp < 26) { hitsNearCocoon = true; break; }
        }
      }
      if (hitsNearCocoon) continue;
      // Strong penalty for throwing into our actual escape direction (prefer dot(boltDir, moveDir) <= 0!)
      const alignMove = mLen > 0.01 ? (dx * mdx + dy * mdy) : 0;
      const alignPlan = pLen > 0.01 ? (dx * pdx + dy * pdy) : 0;
      const fwdPen = alignMove > 0 ? alignMove * 6.5 : alignMove * 1.0;
      const score = hit.t * 0.025 - fwdPen - alignPlan * 1.4;
      if (score > bestScore) {
        bestScore = score;
        bestAim = { x: px + dx * throwDist, y: py + dy * throwDist };
      }
    }
    return bestAim;
  }

  decide(dt, map, player, hunter, boltsLeft, jamTimer) {
    this.wastedBoltFlag = false;
    this.pingedFreshFlag = false;

    if (this.boltCd > 0) this.boltCd -= dt;
    if (this.pingCd > 0) this.pingCd -= dt;
    if (this.replanCd > 0) this.replanCd -= dt;

    // Decay honest timers
    this.goalFresh = Math.max(0, this.goalFresh - dt * 0.1); // 10s decay
    this.soundFresh = Math.max(0, this.soundFresh - dt * 0.22); // ~4.5s
    this.timeSincePing += dt;
    this.soundSampleTimer -= dt;
    if (this.soundSampleTimer <= 0) {
      this.soundSampleTimer = 0.35;
      this.closingIn = (this.soundIntensity - this.prevSoundIntensity) > 0.03;
      this.prevSoundIntensity = this.soundIntensity;
    }
    this.counterPingWarn = Math.max(0, this.counterPingWarn - dt * 0.65);
    this.listenWarn = Math.max(0, this.listenWarn - dt * 0.75);
    this.imminentDanger = Math.max(0, this.imminentDanger - dt * 1.4);

    // Decay dangerHeat (~10s base after windup, 3x faster when hunter heard >7 tiles away!)
    const coolActive = this.soundFresh > 0.25 && this.lastCoolCell >= 0;
    const coolR = coolActive ? ((this.lastCoolCell / COLS) | 0) : -99;
    const coolC = coolActive ? (this.lastCoolCell - coolR * COLS) : -99;
    const baseDecay = dt / 10.0;
    let heatCrossed = false;
    for (let i = 0; i < N_CELLS; i++) {
      const hv = this.dangerHeat[i];
      if (hv <= 0) continue;
      let dAmt = baseDecay;
      if (coolActive) {
        const r = (i / COLS) | 0;
        const c = i - r * COLS;
        if (Math.hypot(c - coolC, r - coolR) > 7.0) dAmt = baseDecay * 3.0;
      }
      const nv = Math.max(0, hv - dAmt);
      this.dangerHeat[i] = nv;
      if (hv > 0.5 && nv <= 0.5) heatCrossed = true;
    }
    if (heatCrossed) this.fog.dirty = true;
    if (this.falseAlarmsEst > 0) {
      this.falseAlarmDecay -= dt;
      if (this.falseAlarmDecay <= 0) {
        this.falseAlarmsEst = Math.max(0, this.falseAlarmsEst - 1);
        this.falseAlarmDecay = 35;
      }
    }

    const pCell = cellIdxAt(player.x, player.y);

    // Ambient short sight (16 rays, 48px) on spawn or entering a new cell
    if (this.needsInitialScan || pCell !== this.lastPlayerCell) {
      this.needsInitialScan = false;
      this.lastPlayerCell = pCell;
      this._scanDirs(map, player.x, player.y, DIRS_16, 48);
    }
    if (!this.hmmInitialized) {
      this.hmm.reset(this.fog, pCell);
      this.hmmInitialized = true;
    }

    // Update 4 Hz Discrete Bayes Hunter Filter (powers Macro-HMM switch ordering on S3-S5!)
    this.hmm.tick(dt, this.fog, pCell, {
      doorFrenzy: map.switches.every((s) => s.active),
      recentChase: this.imminentDanger > 0.1,
      jammed: jamTimer > 0,
      listenOrScan: this.listenWarn > 0.15 || this.counterPingWarn > 0.15,
    });

    // Check close-quarters breathing/windup danger honestly (< 48px LOS or windup)
    const distH = Math.hypot(hunter.x - player.x, hunter.y - player.y);
    if (hunter.state === 'windup' && distH < 120) {
      this.imminentDanger = 1.0;
      this.falseAlarmsEst = 0;
    } else if (distH < 48 && hasLineOfSight(map, player.x, player.y, hunter.x, hunter.y)) {
      this.imminentDanger = 1.0;
      this.soundCell = cellIdxAt(hunter.x, hunter.y);
      this.soundFresh = 1.0;
      this.soundIntensity = 1.0;
    }

    // Siren makes exit door position audible continuously
    const doorFrenzy = map.switches.every((s) => s.active) ? 1 : 0;
    if (doorFrenzy) {
      this.exitKnownCell = cellIdxAt(map.exit.x, map.exit.y);
      this.goalFresh = 1.0;
    }

    // Pick target & replan only when dirty / target changed / sound changed (max 5 Hz)
    const soundActive = this.soundFresh >= 0.15 && this.soundCell >= 0;
    const targetCell = this._pickTargetCell(map, pCell, player.x, player.y);
    const needReplan =
      this.fog.dirty ||
      targetCell !== this.lastTargetCell ||
      soundActive !== this.lastPlannedSoundActive ||
      (soundActive && this.soundCell !== this.lastPlannedSoundCell);

    if (needReplan && this.replanCd <= 0) {
      this.fog.dirty = false;
      this.replanCd = 0.2; // 5 Hz cap (12 ticks at 60 Hz)
      this.lastTargetCell = targetCell;
      this.lastPlannedSoundActive = soundActive;
      this.lastPlannedSoundCell = this.soundCell;

      this._buildCellCosts(soundActive);
      this._runDialDijkstra(targetCell);
      // If a frontier proved unreachable, skip it next time
      if (this.planDist[pCell] >= INF_COST && this.knownGoalCells.length === 0 && !doorFrenzy && targetCell >= 0) {
        this.skippedFrontiers[targetCell] = 1;
      }
      if (soundActive) this._runEvadeBfs(this.soundCell);
      else this.evadeDist.fill(-1);
    }

    this._updateSteerVectors(player.x, player.y, pCell, soundActive);

    // Check switch proximity & cocoon alert
    let inSwitchRange = 0;
    let nearSw = null;
    for (let i = 0; i < map.switches.length; i++) {
      const s = map.switches[i];
      if (!s.active && Math.hypot(player.x - s.x, player.y - s.y) < 34) {
        inSwitchRange = 1;
        nearSw = s;
        break;
      }
    }

    // Honest close-range cocoon crackle sensor (matches render.js 95px glow + 3.4-tile ping danger)
    // Sets sharp danger flag (1.0) inside 3.6 tiles so RNN cleanly stops sprint/ping in danger zone!
    let cocoonDanger = 0;
    let cocoonNearId = -1;
    let minCcTiles = 99;
    for (let i = 0; i < map.cocoons.length; i++) {
      const cc = map.cocoons[i];
      if (cc.state === 'spent') continue;
      const dp = Math.hypot(player.x - cc.x, player.y - cc.y);
      const dTiles = dp / TILE;
      const ci = cellIdxAt(cc.x, cc.y);
      // Reveal cocoon visually if right in player's 95px near-glow LOS (exact render.js nearA!)
      if (dp < 95 && hasLineOfSight(map, player.x, player.y, cc.x, cc.y)) {
        this.fog.revealFree(ci, this.fog.hazards[ci] | HZ_COCOON);
      }
      if (cc.state === 'charging' && dTiles < 5.5) {
        cocoonDanger = 1.0;
        minCcTiles = Math.min(minCcTiles, dTiles);
        cocoonNearId = i;
        break;
      }
      const isKnown = !!(this.fog.hazards[ci] & HZ_COCOON);
      // Honest audio crackle within 3.4 tiles OR known cocoon within 3.6 tiles
      if ((isKnown && dTiles < 3.6) || dTiles < 3.4) {
        cocoonDanger = 1.0;
        if (dTiles < minCcTiles) { minCcTiles = dTiles; cocoonNearId = i; }
      } else if (isKnown && dTiles < 6.0) {
        cocoonDanger = Math.max(cocoonDanger, (6.0 - dTiles) / 6.0 * 0.45);
      }
    }
    const cocoonProx = cocoonDanger;

    // RNN forward at 20 Hz (every 0.05s)
    this.thinkTimer -= dt;
    if (this.thinkTimer <= 0) {
      this.thinkTimer = 0.05;
      const inp = this.inputs;
      const hzCur = this.fog.hazards[pCell];
      const hzNext = this.nextPlanCell >= 0 ? this.fog.hazards[this.nextPlanCell] : 0;
      let floorRisk = 0;
      if ((hzCur & HZ_GLASS) || (hzNext & HZ_GLASS)) floorRisk = 1;
      else if (hzCur & HZ_MOSS) floorRisk = -1;

      const rawPlanDist = this.planDist[pCell];
      const goalTiles = rawPlanDist >= INF_COST ? 25 : rawPlanDist * 0.5;
      const sndTiles = soundActive && this.evadeDist[pCell] >= 0 ? this.evadeDist[pCell] : 20;

      inp[0] = this.planDx;
      inp[1] = this.planDy;
      inp[2] = this.evadeDx;
      inp[3] = this.evadeDy;
      inp[4] = Math.min(2, goalTiles / 30);
      inp[5] = this.goalFresh;
      inp[6] = inSwitchRange;
      inp[7] = doorFrenzy;
      inp[8] = this.soundFresh;
      inp[9] = this.soundIntensity * this.soundFresh;
      inp[10] = Math.min(2, sndTiles / 20);
      inp[11] = this.imminentDanger;
      inp[12] = this.counterPingWarn;
      inp[13] = this.listenWarn;
      inp[14] = floorRisk;
      inp[15] = cocoonProx;
      inp[16] = boltsLeft / 3;
      inp[17] = Math.min(2, this.falseAlarmsEst) / 2;

      this._forward(inp);
    }

    const out = this.lastOut;
    // 0: planVsEvade blend (hard plan when silent so Gen 0 never stalls in silence!)
    const wPlan = (out[0] + 1) * 0.5;
    let ix = this.planDx;
    let iy = this.planDy;
    if (soundActive && (this.evadeDx !== 0 || this.evadeDy !== 0)) {
      // If imminent windup/breathing contact (<48px LOS), strictly evade instead of running into hunter!
      if (this.imminentDanger > 0.25) {
        ix = this.evadeDx;
        iy = this.evadeDy;
      } else {
        ix = wPlan * this.planDx + (1 - wPlan) * this.evadeDx;
        iy = wPlan * this.planDy + (1 - wPlan) * this.evadeDy;
      }
    }
    const il = Math.hypot(ix, iy);
    if (il > 0.001) { ix /= il; iy /= il; } else { ix = 0; iy = 0; }

    // 1: tempo (-1..+1): < -0.18 FREEZE, -0.18..+0.18 silent walk, > +0.18 sprint
    const tempo = out[1];
    let running = false;
    let use = false;
    if (inSwitchRange) {
      // Semi-reflex E: abort ONLY on real imminent threat (windup / <48px LOS) or explicit RNN flee!
      const abortSwitch = (this.imminentDanger > 0.25) || (tempo > 0.18) || (soundActive && wPlan < 0.35);
      if (abortSwitch) {
        if (this.imminentDanger > 0.25 && soundActive && (this.evadeDx !== 0 || this.evadeDy !== 0)) {
          ix = this.evadeDx; iy = this.evadeDy;
        }
        running = this.imminentDanger > 0.25 || tempo > 0.18;
      } else {
        ix = 0; iy = 0;
        use = true;
      }
    } else if (tempo < -0.18 && this.imminentDanger <= 0.25) {
      ix = 0; iy = 0;
    } else if (tempo > 0.18 || this.imminentDanger > 0.25) {
      running = true;
    }

    // 2: ping (raw logit > 0.0) + Neon's honest stealth masks!
    const sndTilesCur = soundActive && this.evadeDist[pCell] >= 0 ? this.evadeDist[pCell] : 20;
    // Mask A: Stay silent when hunter is very close / scanning / lunging (real loudness >= 0.72 ~ <=4.5 tiles)
    const quietDangerMask =
      this.imminentDanger > 0.2 ||
      this.counterPingWarn > 0.2 ||
      this.listenWarn > 0.2 ||
      (this.soundFresh > 0.25 && this.soundIntensity >= 0.72);
    // Mask B: Don't spam ping if current goal is already known AND next steps are explored!
    let routeExplored = false;
    let hunterOnPath = false;
    const hasKnownGoal = doorFrenzy ? this.exitKnownCell >= 0 : this.knownGoalCells.length > 0;
    const scR2 = soundActive ? ((this.soundCell / COLS) | 0) : -99;
    const scC2 = soundActive ? (this.soundCell - scR2 * COLS) : -99;
    let unknownAhead = 0;
    if (this.nextPlanCell >= 0) {
      let cur = this.nextPlanCell;
      for (let step = 0; step < 5; step++) {
        if (this.fog.cells[cur] === 0) unknownAhead++;
        const r = (cur / COLS) | 0;
        const c = cur - r * COLS;
        if (soundActive && Math.hypot(c - scC2, r - scR2) <= 2.2) hunterOnPath = true;
        let bestN = cur, bestD = this.planDist[cur];
        if (c + 1 < COLS && this.fog.cells[cur + 1] !== 2 && this.planDist[cur + 1] < bestD) { bestD = this.planDist[cur + 1]; bestN = cur + 1; }
        if (c > 0 && this.fog.cells[cur - 1] !== 2 && this.planDist[cur - 1] < bestD) { bestD = this.planDist[cur - 1]; bestN = cur - 1; }
        if (r + 1 < ROWS && this.fog.cells[cur + COLS] !== 2 && this.planDist[cur + COLS] < bestD) { bestD = this.planDist[cur + COLS]; bestN = cur + COLS; }
        if (r > 0 && this.fog.cells[cur - COLS] !== 2 && this.planDist[cur - COLS] < bestD) { bestD = this.planDist[cur - COLS]; bestN = cur - COLS; }
        if (bestN === cur) break;
        cur = bestN;
      }
      if (hasKnownGoal && !this.waitingCool) {
        if (this.opts.h4PingTight) {
          // H4: don't ping just for 1-2 UNKNOWN cells when goal is already known!
          routeExplored = unknownAhead < 4 && this.timeSincePing < 7.5;
        } else {
          routeExplored = unknownAhead === 0;
        }
      }
    }

    let ping = false;
    const h4Allow = !this.opts.h4PingTight || (
      (!hasKnownGoal && this.goalFresh < 0.15) ||
      unknownAhead >= 4 ||
      (this.timeSincePing >= 7.5 && this.dangerHeat[pCell] < 0.2)
    );
    if (
      out[2] > 0.0 &&
      this.pingCd <= 0 &&
      jamTimer <= 0 &&
      !quietDangerMask &&
      !routeExplored &&
      h4Allow &&
      !(cocoonNearId >= 0 && minCcTiles < 3.6)
    ) {
      ping = true;
      this.pingCd = 2.6;
      this.timeSincePing = 0;
      if (this.goalFresh > 0.7) this.pingedFreshFlag = true;
    }

    // Walk quietly past audible/known cocoons (default 2.5; H1 bubble: 3.5)
    const ccWalkRad = this.opts.h1NoSprintBubble ? 3.5 : 2.5;
    if (running && cocoonNearId >= 0 && minCcTiles < ccWalkRad && this.imminentDanger <= 0.25) {
      running = false;
    }
    // H3 optional: walk quietly on glass unless imminent danger
    if (this.opts.h3GlassWalk && running && this.imminentDanger <= 0.25) {
      const hzCur2 = this.fog.hazards[pCell];
      const hzNxt2 = this.nextPlanCell >= 0 ? this.fog.hazards[this.nextPlanCell] : 0;
      if ((hzCur2 & HZ_GLASS) || (hzNxt2 & HZ_GLASS)) running = false;
    }
    // Note: when waitingCool, bot STILL moves at silent walk (86) — never freezes in a corner!
    if (this.waitingCool && this.imminentDanger <= 0.25) {
      running = false;
    }
    // CRN-1000 WINNER (84.7%, alm 2.16->2.04): kite around opening exit door during 3.4s siren
    // instead of waiting right at exD=0 while a close hunter rushes the door!
    if (
      map.exit.opening && !map.exit.open &&
      Math.hypot(player.x - map.exit.x, player.y - map.exit.y) < 2.2 * TILE &&
      this.imminentDanger <= 0.25 &&
      this.soundFresh > 0.3 && this.soundIntensity >= 0.65 &&
      (this.evadeDx !== 0 || this.evadeDy !== 0)
    ) {
      ix = this.evadeDx;
      iy = this.evadeDy;
      running = true;
    }

    // 3-4: bolt (raw logit > 0.25) + strict honest sensory gate (or H2 2-stage economy + pre-siren bolt!)
    let bolt = false;
    let boltAim = null;
    if (boltsLeft > 0 && this.boltCd <= 0) {
      // H2 Pre-siren bolt on last switch!
      if (
        this.opts.h2PreSiren &&
        inSwitchRange && nearSw && nearSw.progress >= 0.65 &&
        this.falseAlarmsEst < 2 &&
        map.switches.filter((sw) => !sw.active).length === 1 &&
        this.soundFresh > 0.2 && this.soundIntensity >= 0.44
      ) {
        const aim = this._selectBoltAim(map, player.x, player.y, -1, map.exit.x - player.x, map.exit.y - player.y);
        if (aim) { bolt = true; boltAim = aim; this.boltCd = 2.8; }
      }

      if (!bolt && out[3] > 0.25) {
        const boltModeVal = out[4];
        let hunterThreatForBolt;
        if (this.opts.h2BoltEco) {
          hunterThreatForBolt = !doorFrenzy && (
            this.imminentDanger > 0.2 ||
            (boltsLeft >= 2 && this.soundFresh > 0.25 && (this.soundIntensity >= 0.72 || (this.soundIntensity >= 0.60 && (this.closingIn || hunterOnPath)))) ||
            (boltsLeft === 1 && this.soundFresh > 0.25 && (this.soundIntensity >= 0.78 || (this.soundIntensity >= 0.65 && this.closingIn && hunterOnPath)))
          );
        } else {
          hunterThreatForBolt = (this.imminentDanger > 0.2 || (this.soundFresh > 0.3 && this.soundIntensity >= 0.58)) && !doorFrenzy;
        }
        let cocoonTargetReady = false;
        if (boltModeVal > 0.3) {
          for (let i = 0; i < N_CELLS; i++) {
            if (!(this.fog.hazards[i] & HZ_COCOON)) continue;
            const r = (i / COLS) | 0;
            const c = i - r * COLS;
            const cx = c * TILE + TILE * 0.5;
            const cy = r * TILE + TILE * 0.5;
            if (Math.hypot(cx - player.x, cy - player.y) > 5 * TILE && hasLineOfSight(map, player.x, player.y, cx, cy)) {
              cocoonTargetReady = true; break;
            }
          }
        }
        if (hunterThreatForBolt || cocoonTargetReady) {
          boltAim = this._selectBoltAim(map, player.x, player.y, boltModeVal, ix, iy);
          if (boltAim) {
            bolt = true;
            this.boltCd = 2.8;
            if (Math.hypot(hunter.x - player.x, hunter.y - player.y) > 350 && !cocoonTargetReady) {
              this.wastedBoltFlag = true;
            }
          }
        }
      }
    }

    if (use && nearSw) this.thought = `рубильник ${Math.round(nearSw.progress * 100)}%`;
    else if (inSwitchRange && this.imminentDanger > 0.25) this.thought = 'рывок! бросил E!';
    else if (this.waitingCool) this.thought = 'пережидаю засаду';
    else if (ix === 0 && iy === 0) this.thought = this.counterPingWarn > 0.2 ? 'замер от скана!' : 'тишина';
    else if (bolt) this.thought = out[4] > 0.3 ? 'болт в кокон!' : 'болт-обманка!';
    else if (ping) this.thought = 'пинг SLAM!';
    else if (soundActive && (wPlan < 0.45 || this.imminentDanger > 0.25)) this.thought = running ? 'ухожу бегом!' : 'обхожу тихо';
    else this.thought = running ? 'бегу к цели' : 'разведка';

    return { ix, iy, running, use, bolt, boltAim, ping, thought: this.thought };
  }
}

const _hNext = new Float32Array(SLAM_H);
