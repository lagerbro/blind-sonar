import { castRay, tileAt, COLS, ROWS, TILE } from './map.js';

export const RNN_IN = 24;
export const RNN_H = 12;
export const RNN_OUT = 5; // [dx, dy, sprint, bolt, ping]
export const RNN_ALPHA = 0.35;

export const RNN_W_IN_OFFSET = 0;
export const RNN_W_REC_OFFSET = RNN_IN * RNN_H; // 288
export const RNN_B_H_OFFSET = RNN_W_REC_OFFSET + RNN_H * RNN_H; // 432
export const RNN_W_OUT_OFFSET = RNN_B_H_OFFSET + RNN_H; // 444
export const RNN_B_OUT_OFFSET = RNN_W_OUT_OFFSET + RNN_H * RNN_OUT; // 504
export const RNN_PARAM_COUNT = RNN_B_OUT_OFFSET + RNN_OUT; // 509

export const RNN_SCHEMA_HASH = 'RNN_V2:24->12(leaky0.35)->5:rays8+scent4+stuck+goalMem3+sndMem4+tac4|dx,dy,sprint,bolt,ping';

const RAY_DIRS = Array.from({ length: 8 }, (_, i) => {
  const a = (i / 8) * Math.PI * 2;
  return [Math.cos(a), Math.sin(a)];
});

export function packRnnChampion(weights, meta = {}) {
  return {
    schemaHash: RNN_SCHEMA_HASH,
    arch: 'Leaky RNN 24→20→5 (honest sensors + scent)',
    paramCount: RNN_PARAM_COUNT,
    weights: Array.from(weights, (v) => Math.round(v * 10000) / 10000),
    ...meta,
  };
}

export function validateRnnChampion(payload) {
  return !!(
    payload &&
    payload.schemaHash === RNN_SCHEMA_HASH &&
    Array.isArray(payload.weights) &&
    payload.weights.length === RNN_PARAM_COUNT
  );
}

export class RnnBotController {
  constructor(weights) {
    this.weights = weights;
    this.resetMemory();
  }

  resetMemory() {
    this.h = new Float32Array(RNN_H);
    this.visited = new Float32Array(COLS * ROWS);
    this.goalDx = 0;
    this.goalDy = 0;
    this.goalFresh = 0; // decays slowly after ping
    this.sndDx = 0;
    this.sndDy = 0;
    this.sndFresh = 0;
    this.sndIntensity = 0;
    this.counterPingWarn = 0;

    this.posHist = [];
    this.stuck = 0;
    this.boltCd = 0;
    this.pingCd = 0;
    this.thinkTimer = 0;
    this.lastOut = [0, 0, 0, 0, 0];
    this.thought = 'Разведка';
    this.wastedBoltFlag = false;
    this.pingedFreshFlag = false;
  }

  // Honest sensor update when player emits a ping (or when exit door is open/roaring)
  notifyGoal(playerX, playerY, goalX, goalY, freshness = 1.0) {
    const dx = goalX - playerX;
    const dy = goalY - playerY;
    const l = Math.hypot(dx, dy) || 1;
    this.goalDx = dx / l;
    this.goalDy = dy / l;
    this.goalFresh = Math.max(this.goalFresh, freshness);
  }

  // Honest auditory threat update (called ONLY when hunter actually makes a sound!)
  notifyHunterSound(playerX, playerY, portalX, portalY, bfsTiles, isCounterPing = false) {
    if (bfsTiles < 0 || bfsTiles > 16) return;
    const dx = portalX - playerX;
    const dy = portalY - playerY;
    const l = Math.hypot(dx, dy) || 1;
    this.sndDx = dx / l;
    this.sndDy = dy / l;
    this.sndFresh = 1.0;
    this.sndIntensity = Math.max(0.1, 1 - bfsTiles / 16);
    if (isCounterPing) this.counterPingWarn = 1.0;
  }

  _scent(c, r, dc, dr) {
    let sum = 0;
    let cnt = 0;
    for (let dist = 1; dist <= 3; dist++) {
      const nc = c + dc * dist;
      const nr = r + dr * dist;
      if (nc < 0 || nc >= COLS || nr < 0 || nr >= ROWS) {
        sum += 1.0; // Treat map boundary like visited so bot turns inward
        cnt++;
      } else {
        sum += this.visited[nr * COLS + nc];
        cnt++;
      }
    }
    return cnt > 0 ? sum / cnt : 0;
  }

  _forward(inputs) {
    const w = this.weights;
    const hPrev = this.h;
    const hNew = new Float32Array(RNN_H);

    for (let i = 0; i < RNN_H; i++) {
      let sum = w[RNN_B_H_OFFSET + i];
      const inBase = i * RNN_IN;
      for (let j = 0; j < RNN_IN; j++) sum += w[inBase + j] * inputs[j];
      const recBase = RNN_W_REC_OFFSET + i * RNN_H;
      for (let j = 0; j < RNN_H; j++) sum += w[recBase + j] * hPrev[j];
      hNew[i] = (1 - RNN_ALPHA) * hPrev[i] + RNN_ALPHA * Math.tanh(sum);
    }
    this.h = hNew;

    const out = new Array(RNN_OUT);
    for (let i = 0; i < RNN_OUT; i++) {
      let sum = w[RNN_B_OUT_OFFSET + i];
      const oBase = RNN_W_OUT_OFFSET + i * RNN_H;
      for (let j = 0; j < RNN_H; j++) sum += w[oBase + j] * hNew[j];
      out[i] = Math.tanh(sum);
    }
    return out;
  }

  decide(dt, map, player, hunter, boltsLeft, jamTimer) {
    this.wastedBoltFlag = false;
    this.pingedFreshFlag = false;

    if (this.boltCd > 0) this.boltCd -= dt;
    if (this.pingCd > 0) this.pingCd -= dt;

    // Decay spatial scent trail (~25s) & temporal memories
    const vDecay = dt * 0.04;
    for (let i = 0; i < this.visited.length; i++) {
      if (this.visited[i] > 0) this.visited[i] = Math.max(0, this.visited[i] - vDecay);
    }
    const pc = Math.max(0, Math.min(COLS - 1, Math.floor(player.x / TILE)));
    const pr = Math.max(0, Math.min(ROWS - 1, Math.floor(player.y / TILE)));
    this.visited[pr * COLS + pc] = Math.min(1.0, this.visited[pr * COLS + pc] + dt * 2.5);

    this.goalFresh = Math.max(0, this.goalFresh - dt * 0.045); // ~22s memory after ping
    this.sndFresh = Math.max(0, this.sndFresh - dt * 0.22);   // ~4.5s memory after sound
    this.counterPingWarn = Math.max(0, this.counterPingWarn - dt * 0.65);

    // Keep open/opening exit door audible to bot memory!
    if (map.exit.open || map.exit.opening) {
      this.notifyGoal(player.x, player.y, map.exit.x, map.exit.y, 1.0);
    }

    // Track stuckness over last ~2.0s
    this.posHist.push({ x: player.x, y: player.y, t: dt });
    let accT = 0;
    while (this.posHist.length > 1 && accT < 2.0) {
      accT += this.posHist[this.posHist.length - 1].t;
      break;
    }
    if (this.posHist.length > 40) this.posHist.shift();
    const oldP = this.posHist[0];
    this.stuck = this.posHist.length >= 20 && Math.hypot(player.x - oldP.x, player.y - oldP.y) < 36 ? 1 : 0;

    // Run RNN inference at ~20 Hz (every 0.05s) for consistency & speed!
    this.thinkTimer -= dt;
    if (this.thinkTimer <= 0) {
      this.thinkTimer = 0.05;

      const maxRay = 180;
      const inputs = new Array(RNN_IN);
      // 0..7: 8 wall raycast distances
      for (let i = 0; i < 8; i++) {
        inputs[i] = castRay(map, player.x, player.y, RAY_DIRS[i][0], RAY_DIRS[i][1], maxRay).t / maxRay;
      }
      // 8..11: spatial scent trail N/E/S/W
      inputs[8] = this._scent(pc, pr, 0, -1);
      inputs[9] = this._scent(pc, pr, 1, 0);
      inputs[10] = this._scent(pc, pr, 0, 1);
      inputs[11] = this._scent(pc, pr, -1, 0);
      // 12: stuck flag
      inputs[12] = this.stuck;
      // 13..15: honest goal memory from last ping
      inputs[13] = this.goalDx * this.goalFresh;
      inputs[14] = this.goalDy * this.goalFresh;
      inputs[15] = this.goalFresh;
      // 16..19: honest auditory memory of hunter
      inputs[16] = this.sndDx * this.sndFresh;
      inputs[17] = this.sndDy * this.sndFresh;
      inputs[18] = this.sndFresh;
      inputs[19] = this.sndIntensity * this.sndFresh;
      // 20..23: tactical sensors
      inputs[20] = tileAt(map, player.x, player.y) === 2 ? 1 : 0;
      inputs[21] = map.cocoons.some(
        (c) => c.state === 'idle' && Math.hypot(c.x - player.x, c.y - player.y) < 2.6 * TILE
      ) ? 1 : (map.cocoons.some((c) => c.state === 'charging') ? 1 : 0);
      inputs[22] = this.counterPingWarn;
      inputs[23] = boltsLeft / 3;

      this.lastOut = this._forward(inputs);
    }

    const out = this.lastOut;
    let ix = out[0];
    let iy = out[1];
    // Critical deadzone (0.25) so RNN can actually learn to FREEZE against counter-ping!
    if (Math.hypot(ix, iy) < 0.25) {
      ix = 0;
      iy = 0;
    }

    const running = out[2] > 0.2;
    let bolt = false;
    let boltAim = null;
    if (out[3] > 0.62 && boltsLeft > 0 && this.boltCd <= 0) {
      // Throw perpendicular to movement (or away from heard threat)
      const baseAng = this.sndFresh > 0.2
        ? Math.atan2(this.sndDy, this.sndDx) + Math.PI * 0.55
        : Math.atan2(iy || -1, ix || 1) + Math.PI * 0.5;
      boltAim = { x: player.x + Math.cos(baseAng) * 210, y: player.y + Math.sin(baseAng) * 210 };
      bolt = true;
      this.boltCd = 2.8;
      if (Math.hypot(hunter.x - player.x, hunter.y - player.y) > 350 && hunter.state !== 'chase') {
        this.wastedBoltFlag = true;
      }
    }

    let ping = false;
    if (out[4] > 0.45 && this.pingCd <= 0 && jamTimer <= 0) {
      ping = true;
      this.pingCd = 3.2;
      if (this.goalFresh > 0.6) this.pingedFreshFlag = true;
    }

    // Context interact: hold E when literally standing next to inactive switch
    const nearSw = map.switches.find((s) => !s.active && Math.hypot(player.x - s.x, player.y - s.y) < 32);
    const use = !!nearSw && !(this.sndFresh > 0.5 && this.sndIntensity > 0.8);
    if (use) { ix = 0; iy = 0; }

    if (use) this.thought = `рубильник ${Math.round(nearSw.progress * 100)}%`;
    else if (ix === 0 && iy === 0) this.thought = this.counterPingWarn > 0.2 ? 'замер от скана!' : 'замер';
    else if (bolt) this.thought = 'болт!';
    else if (ping) this.thought = 'пинг!';
    else this.thought = running ? 'бегу' : 'крадусь';

    return { ix, iy, running, use, bolt, boltAim, ping, thought: this.thought };
  }
}
