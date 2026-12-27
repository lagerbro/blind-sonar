import { castRay, tileAt, TILE } from './map.js';

export const RAW_IN = 16;
export const RAW_H = 16;
export const RAW_OUT = 4; // [dx, dy, sprint, bolt]
export const RAW_GENOME_SIZE = RAW_IN * RAW_H + RAW_H + RAW_H * RAW_OUT + RAW_OUT; // 340

export const RAW_SCHEMA_HASH = 'RAW_V1:16->16->4:rays8+goal+hunt+danger+glass+cocoon|dx,dy,sprint,bolt';

// 8 compass ray directions (E, SE, S, SW, W, NW, N, NE)
const RAY_DIRS = Array.from({ length: 8 }, (_, i) => {
  const a = (i / 8) * Math.PI * 2;
  return [Math.cos(a), Math.sin(a)];
});

export function createRawGenome(rng = Math.random) {
  const w = new Array(RAW_GENOME_SIZE);
  // Xavier-like small init so Gen 1 genuinely explores & fails before learning!
  for (let i = 0; i < RAW_GENOME_SIZE; i++) {
    w[i] = (rng() * 2 - 1) * 0.55;
  }
  return w;
}

export function rawForward(weights, inputs) {
  let idx = 0;
  const h = new Array(RAW_H);
  for (let i = 0; i < RAW_H; i++) {
    let sum = weights[idx++];
    for (let j = 0; j < RAW_IN; j++) {
      sum += weights[idx++] * inputs[j];
    }
    h[i] = Math.tanh(sum);
  }
  const out = new Array(RAW_OUT);
  for (let i = 0; i < RAW_OUT; i++) {
    let sum = weights[idx++];
    for (let j = 0; j < RAW_H; j++) {
      sum += weights[idx++] * h[j];
    }
    out[i] = Math.tanh(sum);
  }
  return out;
}

export function packRawChampion(weights, meta = {}) {
  return {
    schemaHash: RAW_SCHEMA_HASH,
    arch: 'RAW MLP 16→16→4 (no BFS)',
    weights: weights.map((v) => Math.round(v * 1000) / 1000),
    ...meta,
  };
}

export function validateRawChampion(payload) {
  return !!(
    payload &&
    payload.schemaHash === RAW_SCHEMA_HASH &&
    Array.isArray(payload.weights) &&
    payload.weights.length === RAW_GENOME_SIZE
  );
}

// 100% pure sensory inputs — NO BFS, NO pathfinding, NO hardcoded tactical rules!
export function extractRawInputs(map, player, hunter) {
  const maxRay = 180;
  const inputs = new Array(RAW_IN);

  // 0..7: 8 raycast wall distances
  for (let i = 0; i < 8; i++) {
    const hit = castRay(map, player.x, player.y, RAY_DIRS[i][0], RAY_DIRS[i][1], maxRay);
    inputs[i] = hit.t / maxRay;
  }

  // 8..9: raw direction to nearest active switch (or exit)
  const target = map.switches.find((s) => !s.active) || map.exit;
  const gdx = target.x - player.x;
  const gdy = target.y - player.y;
  const gl = Math.hypot(gdx, gdy) || 1;
  inputs[8] = gdx / gl;
  inputs[9] = gdy / gl;

  // 10..12: raw direction & proximity away from hunter
  const hdx = player.x - hunter.x;
  const hdy = player.y - hunter.y;
  const hl = Math.hypot(hdx, hdy) || 1;
  inputs[10] = hdx / hl;
  inputs[11] = hdy / hl;
  inputs[12] = Math.min(1, hl / 480);

  // 13: hunter state danger level
  const dm = { patrol: 0, investigate: 0.35, listen: 0.5, search: 0.6, recover: 0.4, pause: 0.8, chase: 1, windup: 1 };
  inputs[13] = dm[hunter.state] ?? 0;

  // 14: standing on glass?
  inputs[14] = tileAt(map, player.x, player.y) === 2 ? 1 : 0;

  // 15: idle cocoon within 2.6 tiles?
  inputs[15] = map.cocoons.some(
    (c) => c.state === 'idle' && Math.hypot(c.x - player.x, c.y - player.y) < 2.6 * TILE
  ) ? 1 : 0;

  return { inputs, target, hunterDistPx: hl };
}

export class RawBotController {
  constructor(weights) {
    this.weights = weights;
    this.boltCd = 0;
    this.pingCd = 0;
    this.thought = 'Сырой MLP';
  }

  decide(dt, map, player, hunter, boltsLeft, jamTimer) {
    if (this.boltCd > 0) this.boltCd -= dt;
    if (this.pingCd > 0) this.pingCd -= dt;

    const { inputs, target, hunterDistPx } = extractRawInputs(map, player, hunter);
    const out = rawForward(this.weights, inputs);

    // PURE neural outputs — ZERO tactical overrides!
    let ix = out[0];
    let iy = out[1];
    const mag = Math.hypot(ix, iy);
    if (mag < 0.12) { ix = 0; iy = 0; } // deadzone lets network learn to freeze!

    const running = out[2] > 0.15;
    let bolt = false;
    let boltAim = null;

    if (out[3] > 0.55 && boltsLeft > 0 && this.boltCd <= 0) {
      // Throw perpendicular to movement (learned trigger timing!)
      const ang = Math.atan2(iy || -1, ix || 1) + Math.PI * 0.5;
      boltAim = { x: player.x + Math.cos(ang) * 200, y: player.y + Math.sin(ang) * 200 };
      bolt = true;
      this.boltCd = 2.6;
    }

    // Minimal interaction: hold E when literally standing on an inactive switch
    const nearSw = map.switches.find((s) => !s.active && Math.hypot(player.x - s.x, player.y - s.y) < 32);
    const use = !!nearSw;
    if (use) { ix = 0; iy = 0; }

    const ping = this.pingCd <= 0 && jamTimer <= 0 && hunterDistPx > 240;
    if (ping) this.pingCd = 7.0;

    if (use) this.thought = `включаю ${Math.round(nearSw.progress * 100)}%`;
    else if (ix === 0 && iy === 0) this.thought = 'замер';
    else if (bolt) this.thought = 'болт!';
    else this.thought = running ? 'бегу' : 'крадусь';

    return { ix, iy, running, use, bolt, boltAim, ping, thought: this.thought, target };
  }
}
