import { computeBfsField, getPortalInfo, tileAt, castRay, COLS, ROWS, TILE, isWall } from './map.js';

export const IN_SIZE = 10;
export const H_SIZE = 12;
export const OUT_SIZE = 5;
export const GENOME_SIZE = IN_SIZE * H_SIZE + H_SIZE + H_SIZE * OUT_SIZE + OUT_SIZE; // 197

// Strict contract shared by train-live.html, train-bot.mjs, and index.html
export const BOT_SCHEMA = {
  version: 2,
  arch: 'MLP 10→12→5',
  inputs: [
    'goalDirX', 'goalDirY', 'goalDist',
    'hunterDirX', 'hunterDirY', 'hunterDist',
    'hunterDanger', 'onGlass', 'nearCocoon', 'boltsNorm',
  ],
  outputs: ['evadeWeight', 'sprint', 'freeze', 'bolt', 'ping'],
  genomeSize: GENOME_SIZE,
};

export const SCHEMA_HASH = `${BOT_SCHEMA.version}:${BOT_SCHEMA.inputs.join(',')}|${BOT_SCHEMA.outputs.join(',')}`;

export function packChampion(weights, meta = {}) {
  return {
    schemaHash: SCHEMA_HASH,
    arch: BOT_SCHEMA.arch,
    inputs: BOT_SCHEMA.inputs,
    outputs: BOT_SCHEMA.outputs,
    weights: weights.map((v) => Math.round(v * 1000) / 1000),
    ...meta,
  };
}

export function validateChampion(payload) {
  if (!payload || typeof payload !== 'object') return false;
  if (payload.schemaHash !== SCHEMA_HASH) return false;
  if (!Array.isArray(payload.weights) || payload.weights.length !== GENOME_SIZE) return false;
  return true;
}

// Pure JS MLP forward pass (zero deps, runs identically in Node & browser!)
export function forwardPolicy(weights, inputs) {
  let idx = 0;
  const h = new Array(H_SIZE);
  for (let i = 0; i < H_SIZE; i++) {
    let sum = weights[idx++]; // bias
    for (let j = 0; j < IN_SIZE; j++) {
      sum += weights[idx++] * inputs[j];
    }
    h[i] = Math.tanh(sum);
  }
  const out = new Array(OUT_SIZE);
  for (let i = 0; i < OUT_SIZE; i++) {
    let sum = weights[idx++]; // bias
    for (let j = 0; j < H_SIZE; j++) {
      sum += weights[idx++] * h[j];
    }
    out[i] = Math.tanh(sum);
  }
  return out;
}

export function createRandomGenome(rng = Math.random) {
  const w = new Array(GENOME_SIZE);
  for (let i = 0; i < GENOME_SIZE; i++) {
    w[i] = (rng() * 2 - 1) * 0.65;
  }
  return w;
}

// Compute safe BFS-weighted best next direction balancing goal progress vs staying away from hunter!
export function computeTacticalVector(map, player, hunter, evadeWeight) {
  const target = map.switches.find((s) => !s.active) || map.exit;
  const goalField = computeBfsField(map, target.x, target.y);
  const huntField = computeBfsField(map, hunter.x, hunter.y);

  const pc = Math.max(0, Math.min(COLS - 1, Math.floor(player.x / TILE)));
  const pr = Math.max(0, Math.min(ROWS - 1, Math.floor(player.y / TILE)));
  const curIdx = pr * COLS + pc;
  const curGoalD = goalField.dist[curIdx] >= 0 ? goalField.dist[curIdx] : 30;
  const curHuntD = huntField.dist[curIdx] >= 0 ? huntField.dist[curIdx] : 30;

  const dirs = [
    [1, 0], [-1, 0], [0, 1], [0, -1],
    [0, 0],
  ];
  let bestScore = -1e9;
  let bestX = 0, bestY = 0;

  for (let i = 0; i < dirs.length; i++) {
    const [dc, dr] = dirs[i];
    const nc = pc + dc;
    const nr = pr + dr;
    if (isWall(map, nc, nr)) continue;
    const nIdx = nr * COLS + nc;
    const gd = goalField.dist[nIdx];
    const hd = huntField.dist[nIdx];
    if (gd < 0) continue;

    // Progress toward goal + distance away from hunter + avoid glass/cocoons!
    let score = (curGoalD - gd) * (1.2 - evadeWeight * 0.65);
    if (hd >= 0) {
      const safetyBonus = Math.min(10, hd) * (0.18 + evadeWeight * 1.15);
      score += safetyBonus;
      if (hd <= 2) score -= 5.0; // Never walk straight into hunter!
    }
    // Never trap yourself in a dead-end corner when hunter is nearby!
    let openN = 0;
    if (!isWall(map, nc + 1, nr)) openN++;
    if (!isWall(map, nc - 1, nr)) openN++;
    if (!isWall(map, nc, nr + 1)) openN++;
    if (!isWall(map, nc, nr - 1)) openN++;
    if (openN <= 1 && curHuntD <= 9 && (nc !== Math.floor(target.x / TILE) || nr !== Math.floor(target.y / TILE))) {
      score -= 3.5;
    }

    const tile = map.grid[nr][nc];
    if (tile === 2 && curHuntD < 12) score -= 0.9; // Avoid glass when hunter is near
    if (tile === 3) score += 0.35; // Prefer silent moss!

    // Avoid idle echo-cocoons
    const cx = nc * TILE + TILE * 0.5;
    const cy = nr * TILE + TILE * 0.5;
    for (let k = 0; k < map.cocoons.length; k++) {
      const cc = map.cocoons[k];
      if (cc.state === 'idle' && Math.hypot(cx - cc.x, cy - cc.y) < 1.9 * TILE) {
        score -= 2.2;
      }
    }

    if (score > bestScore) {
      bestScore = score;
      bestX = dc;
      bestY = dr;
    }
  }

  return {
    dx: bestX,
    dy: bestY,
    goalDist: curGoalD,
    hunterDist: curHuntD,
    target,
  };
}

export class BotController {
  constructor(weights) {
    this.weights = weights;
    this.thought = 'Разведка';
    this.boltCd = 0;
    this.pingCd = 0;
  }

  decide(dt, map, player, hunter, boltsLeft, jamTimer) {
    if (this.boltCd > 0) this.boltCd -= dt;
    if (this.pingCd > 0) this.pingCd -= dt;

    const target = map.switches.find((s) => !s.active) || map.exit;
    const goalInfo = getPortalInfo(map, player.x, player.y, target.x, target.y);
    const huntInfo = getPortalInfo(map, player.x, player.y, hunter.x, hunter.y);

    const gdx = goalInfo.portalX - player.x;
    const gdy = goalInfo.portalY - player.y;
    const gl = Math.hypot(gdx, gdy) || 1;

    const hdx = player.x - huntInfo.portalX;
    const hdy = player.y - huntInfo.portalY;
    const hl = Math.hypot(hdx, hdy) || 1;

    const dangerMap = {
      patrol: 0.0,
      investigate: 0.3,
      pause: 0.85,
      listen: 0.55,
      search: 0.65,
      recover: 0.45,
      chase: 1.0,
      windup: 1.0,
    };
    const danger = dangerMap[hunter.state] ?? 0;

    const nearCocoon = map.cocoons.some(
      (c) => c.state === 'idle' && Math.hypot(c.x - player.x, c.y - player.y) < 2.6 * TILE
    ) ? 1 : 0;
    // Ping triggers cocoons out to 3.5 tiles — check with safe margin 3.9!
    const pingHitsCocoon = map.cocoons.some(
      (c) => c.state === 'idle' && Math.hypot(c.x - player.x, c.y - player.y) < 3.9 * TILE
    );

    const inputs = [
      gdx / gl,
      gdy / gl,
      Math.min(1, Math.max(0, goalInfo.bfsTiles / 26)),
      hdx / hl,
      hdy / hl,
      Math.min(1, Math.max(0, huntInfo.bfsTiles / 22)),
      danger,
      tileAt(map, player.x, player.y) === 2 ? 1 : 0,
      nearCocoon,
      boltsLeft / 3,
    ];

    const out = forwardPolicy(this.weights, inputs);
    // out[0]: evadeWeight bias (-1..1 -> 0..1)
    // out[1]: sprint tendency
    // out[2]: freeze tendency (during counter-ping / search!)
    // out[3]: bolt tendency
    // out[4]: ping tendency

    const evadeWeight = (out[0] + 1) * 0.5;
    const tac = computeTacticalVector(map, player, hunter, evadeWeight);

    let ix = tac.dx;
    let iy = tac.dy;
    let running = out[1] > -0.15;
    let use = false;
    let bolt = false;
    let boltAim = null;
    let ping = false;

    // Context: standing near inactive switch
    const nearSw = map.switches.find(
      (s) => !s.active && Math.hypot(player.x - s.x, player.y - s.y) < 32
    );
    if (nearSw && tac.hunterDist >= 3) {
      ix = 0; iy = 0; running = false; use = true;
      this.thought = `Включаю рубильник (${Math.round(nearSw.progress * 100)}%)`;
    } else if (hunter.state === 'search' && tac.hunterDist <= 7 && out[2] > -0.2) {
      // Neural decision: freeze silent against Hunter Counter-Ping!
      ix = 0; iy = 0; running = false;
      this.thought = 'Замер от скана!';
    } else if (hunter.state === 'listen' && tac.hunterDist <= 6 && out[2] > -0.1) {
      ix = 0; iy = 0; running = false;
      this.thought = 'Тихо — прослушка';
    } else {
      if (tac.hunterDist <= 4) {
        running = true;
        this.thought = hunter.state === 'recover' ? 'Ухожу после промаха!' : 'Ухожу от погони!';
      } else if (evadeWeight > 0.65 && tac.hunterDist <= 8) {
        running = out[1] > 0.25;
        this.thought = 'Обхожу охотника';
      } else {
        this.thought = map.switches.some((s) => !s.active) ? 'Иду к рубильнику' : 'Рывок к выходу!';
      }
    }

    // Never sprint right next to an idle cocoon!
    if (nearCocoon && tac.hunterDist > 3) {
      running = false;
    }

    // Smart raycast bolt aiming: NEVER throw at your own feet or where you're retreating!
    if (boltsLeft > 0 && this.boltCd <= 0 && !hunter.frenzy) {
      if (tac.hunterDist >= 2 && tac.hunterDist <= 7 && (out[3] > 0.1 || hunter.state === 'chase' || hunter.state === 'windup')) {
        let bestAim = null;
        let bestBoltScore = -1e9;
        const moveL = Math.hypot(ix, iy) || 1;
        const mdx = ix / moveL, mdy = iy / moveL;

        for (let k = 0; k < 12; k++) {
          const ang = (k / 12) * Math.PI * 2;
          const rdx = Math.cos(ang), rdy = Math.sin(ang);
          const hit = castRay(map, player.x, player.y, rdx, rdy, 360);
          if (hit.t < 3.2 * TILE) continue; // Never throw right at your own feet!

          // Prefer lanes NOT in the direction we are running AND far from player!
          const dotMove = (ix !== 0 || iy !== 0) ? (rdx * mdx + rdy * mdy) : 0;
          const dGoal = Math.hypot(hit.x - target.x, hit.y - target.y);
          let sc = (hit.t / TILE) * 1.2 - dotMove * 5.0 + Math.min(12, dGoal / TILE) * 0.45;
          if (sc > bestBoltScore) {
            bestBoltScore = sc;
            bestAim = { x: player.x + rdx * 200, y: player.y + rdy * 200 };
          }
        }

        if (bestAim) {
          boltAim = bestAim;
          bolt = true;
          this.boltCd = 2.6;
          this.thought = 'Увожу болтом в коридор!';
        }
      }
    }

    // Smart occasional ping (NEVER sets off a nearby cocoon!)
    if (this.pingCd <= 0 && jamTimer <= 0 && !pingHitsCocoon && out[4] > 0.3 && tac.hunterDist > 8) {
      ping = true;
      this.pingCd = 6.5;
    }

    return { ix, iy, running, use, bolt, boltAim, ping, thought: this.thought };
  }
}
