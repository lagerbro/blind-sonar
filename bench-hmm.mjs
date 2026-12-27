import fs from 'node:fs';
import { createSector, moveCircle, surfaceUnderCircle, isWall, TILE, COLS, ROWS, N_CELLS } from './src/map.js';
import { HunterAI } from './src/ai.js';
import { SlamBotController } from './src/slam-bot.js';
import { HunterBayesFilter } from './src/hmm-filter.js';

const oldW = JSON.parse(fs.readFileSync('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/slam-weights.json', 'utf8')).weights;
const seeds = [];
for (let s = 0; s < 5; s++) for (let i = 0; i < 50; i++) seeds.push([s, `Q${s + 1}_${i}Z`]);
for (let s = 0; s < 5; s++) for (let i = 0; i < 50; i++) seeds.push([s, `R${s + 1}_${i}Y`]);

function makeRng(seed) {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const origRand = Math.random;

function cellAt(x, y) {
  const c = Math.max(0, Math.min(COLS - 1, Math.floor(x / TILE)));
  const r = Math.max(0, Math.min(ROWS - 1, Math.floor(y / TILE)));
  return r * COLS + c;
}

// Compute next 6 plan cells for HMM anti-jitter dirty check
function getPlanCells(bot, pCell) {
  const out = [];
  let cur = pCell;
  for (let i = 0; i < 6; i++) {
    const r = (cur / COLS) | 0, c = cur - r * COLS;
    let best = cur, bd = bot.planDist[cur];
    if (c + 1 < COLS && bot.fog.cells[cur + 1] !== 2 && bot.planDist[cur + 1] < bd) { bd = bot.planDist[cur + 1]; best = cur + 1; }
    if (c > 0 && bot.fog.cells[cur - 1] !== 2 && bot.planDist[cur - 1] < bd) { bd = bot.planDist[cur - 1]; best = cur - 1; }
    if (r + 1 < ROWS && bot.fog.cells[cur + COLS] !== 2 && bot.planDist[cur + COLS] < bd) { bd = bot.planDist[cur + COLS]; best = cur + COLS; }
    if (r > 0 && bot.fog.cells[cur - COLS] !== 2 && bot.planDist[cur - COLS] < bd) { bd = bot.planDist[cur - COLS]; best = cur - COLS; }
    if (best === cur) break;
    out.push(best);
    cur = best;
  }
  return out;
}

// Clean A/B wrapper: replaces ONLY dangerHeat (and optionally evadeDir) with HMM bel[364]!
function eval500(name, cfg) {
  let sWins = [0, 0, 0, 0, 0], cc = 0, gl = 0, b = 0, p = 0, alm = 0, to = 0, wins = 0;
  for (let idx = 0; idx < seeds.length; idx++) {
    const [s, sd] = seeds[idx];
    Math.random = makeRng(20000 + idx * 7919);
    const m = createSector(s, sd, { headless: true });
    const h = new HunterAI(m);
    const bot = new SlamBotController(oldW);
    const hmm = cfg.useHmm ? new HunterBayesFilter(COLS, ROWS) : null;

    if (hmm) {
      // Patch _buildCellCosts so ONLY dangerHeat -> hmmCost (or hybrid)
      const origBuild = bot._buildCellCosts.bind(bot);
      bot._buildCellCosts = function (soundActive) {
        if (cfg.mode === 'replace') {
          // Temporarily zero dangerHeat during origBuild, then add hmmCost
          const saved = this._savedHeat || (this._savedHeat = new Float32Array(N_CELLS));
          saved.set(this.dangerHeat);
          this.dangerHeat.fill(0);
          origBuild(soundActive);
          this.dangerHeat.set(saved);
        } else {
          origBuild(soundActive);
        }
        // Inject HMM cost into module-level _inCost? Wait: SlamBot doesn't export _inCost!
        // Instead, scale dangerHeat directly using risk[i] before calling origBuild!
      };
      // CLEAN zero-hack injection: temporarily write hmmCost/55 into dangerHeat right before origBuild!
      bot._buildCellCosts = function (soundActive) {
        const saved = this._savedHeat || (this._savedHeat = new Float32Array(N_CELLS));
        saved.set(this.dangerHeat);
        for (let i = 0; i < N_CELLS; i++) {
          const hc = hmm.costOf(i, cfg.K, cfg.cap) / 55;
          this.dangerHeat[i] = cfg.mode === 'hybrid' ? Math.max(saved[i], hc) : hc;
        }
        origBuild(soundActive);
        this.dangerHeat.set(saved);
      };

      if (cfg.useHmmEvade) {
        const origSteer = bot._updateSteerVectors.bind(bot);
        bot._updateSteerVectors = function (px, py, pCell, soundActive) {
          origSteer(px, py, pCell, soundActive);
          // Replace evadeDir strictly using HMM expected-risk neighbor!
          const nb = hmm.pickEvadeNeighbor(this.fog, pCell, this.fog.hazards);
          if (nb !== pCell) {
            const nr = (nb / COLS) | 0, nc = nb - nr * COLS;
            const dx = nc * TILE + 20 - px, dy = nr * TILE + 20 - py;
            const l = Math.hypot(dx, dy) || 1;
            this.evadeDx = dx / l;
            this.evadeDy = dy / l;
          }
        };
      }
    }

    bot.observeSpawnWave(m, m.playerStart.x, m.playerStart.y);
    const pl = { x: m.playerStart.x, y: m.playerStart.y, r: 9.5, stepDist: 0 };
    if (hmm) hmm.reset(bot.fog, cellAt(pl.x, pl.y));

    let bLeft = m.startBolts, flying = [], dropped = [], jam = 0, won = false, dead = false, el = 0;
    const onSnd = (px, info, kind) => {
      bot.notifyHunterSound(px, pl.y, info.portalX, info.portalY, info.bfsTiles, kind);
      if (hmm && info.bfsTiles >= 0 && info.bfsTiles <= 16) {
        // Honest origin estimate from portal + bfsTiles (exact same info as SlamBot!)
        const dx = info.portalX - px, dy = info.portalY - pl.y;
        const l = Math.hypot(dx, dy) || 1;
        const estPx = Math.min(info.bfsTiles * TILE, 5.5 * TILE);
        const ex = Math.max(20, Math.min(COLS * TILE - 20, px + (dx / l) * (l > estPx ? estPx : l)));
        const ey = Math.max(20, Math.min(ROWS * TILE - 20, pl.y + (dy / l) * (l > estPx ? estPx : l)));
        hmm.onSound(bot.fog, cellAt(ex, ey), info.bfsTiles, kind);
        bot.fog.dirty = true;
      }
    };
    const hooks = {
      hunterStep(px, info) { onSnd(px, info, 'step'); },
      hunterPing(px, info) { onSnd(px, info, 'ping'); },
      hunterWindup(px, portX) {
        bot.notifyHunterSound(px, pl.y, portX, h.y, 1, 'windup');
        if (hmm) { hmm.onSound(bot.fog, cellAt(portX, h.y), 1, 'windup'); bot.fog.dirty = true; }
      },
      hunterAnnoyed(px, info) { onSnd(px, info, 'step'); },
      hunterListenClick(px, info) { onSnd(px, info, 'listen'); },
      playerStep() {}, pingClap() {}, boltClang() {},
    };
    const ns = { emit() {} };

    for (let st = 0; st < 2400 && !won && !dead; st++) {
      el += 0.05;
      if (jam > 0) jam = Math.max(0, jam - 0.05);

      if (hmm) {
        const pCell = cellAt(pl.x, pl.y);
        const dirty = hmm.tick(0.05, bot.fog, pCell, {
          doorFrenzy: m.switches.every((sw) => sw.active),
          recentChase: bot.imminentDanger > 0.1,
          jammed: jam > 0,
          listenOrScan: bot.listenWarn > 0.15 || bot.counterPingWarn > 0.15,
          planCells: getPlanCells(bot, pCell),
        });
        if (dirty) bot.fog.dirty = true;
      }

      const act = bot.decide(0.05, m, pl, h, bLeft, jam);
      if (act.ping) {
        p++; bot.observePing(m, pl.x, pl.y, 420); h.hear(pl.x, pl.y, 17, false);
        for (const c of m.cocoons) if (c.state === 'idle' && Math.hypot(pl.x - c.x, pl.y - c.y) < 3.5 * TILE) { c.state = 'charging'; c.timer = 0.65; }
      }
      const nearSw = m.switches.find((sw) => !sw.active && Math.hypot(pl.x - sw.x, pl.y - sw.y) < 34);
      if (nearSw && act.use) {
        nearSw.progress = Math.min(1, nearSw.progress + 0.05 / 1.8);
        if (st % 5 === 0) h.hear(nearSw.x, nearSw.y, 13, false);
        if (nearSw.progress >= 1) {
          nearSw.active = true; bot.observeSwitchDone(nearSw.x, nearSw.y); h.hear(nearSw.x, nearSw.y, 20, false);
          if (m.switches.every((sw) => sw.active)) { m.exit.opening = true; h.frenzy = true; h.hear(m.exit.x, m.exit.y, 26, false); }
        }
      }
      if (m.exit.opening && !m.exit.open) {
        m.exit.openProgress = Math.min(1, m.exit.openProgress + 0.05 / 3.4);
        if (m.exit.openProgress >= 1) { m.exit.opening = false; m.exit.open = true; h.frenzy = false; }
      }
      if (act.bolt && bLeft > 0 && act.boltAim) {
        bLeft--; b++;
        const dx = act.boltAim.x - pl.x, dy = act.boltAim.y - pl.y, l = Math.hypot(dx, dy) || 1;
        flying.push({ x: pl.x, y: pl.y, tx: pl.x, ty: pl.y, vx: dx / l * 440, vy: dy / l * 440, life: 1.4 });
      }
      const moving = act.ix !== 0 || act.iy !== 0;
      if (moving) {
        const sp = act.running ? 176 : 86, l = Math.hypot(act.ix, act.iy);
        moveCircle(m, pl, act.ix / l * sp * 0.05, act.iy / l * sp * 0.05, pl.r);
        pl.stepDist += sp * 0.05;
        if (pl.stepDist >= (act.running ? 36 : 44)) {
          pl.stepDist = 0;
          const sf = surfaceUnderCircle(m, pl.x, pl.y, pl.r);
          if (sf === 2) { gl++; h.hear(pl.x, pl.y, act.running ? 16 : 12, false); }
          else if (act.running && sf !== 3) h.hear(pl.x, pl.y, 13, false);
          else if (sf !== 3) h.hear(pl.x, pl.y, 2.0, false);
        }
      }
      for (const c of m.cocoons) {
        if (c.state === 'idle') {
          const dp = Math.hypot(pl.x - c.x, pl.y - c.y);
          if (dp < 1.4 * TILE || (moving && act.running && dp < 2.2 * TILE)) { c.state = 'charging'; c.timer = 0.65; }
        } else if (c.state === 'charging') {
          c.timer -= 0.05;
          if (c.timer <= 0) {
            c.state = 'spent'; bot.observeCocoonSpent(c.x, c.y);
            if (Math.hypot(pl.x - c.x, pl.y - c.y) <= 5 * TILE) { jam = 2.5; cc++; }
            if (hmm) hmm.onBait(cellAt(c.x, c.y));
            h.hearCocoonBlast(c.x, c.y);
          }
        }
      }
      for (let i = flying.length - 1; i >= 0; i--) {
        const fb = flying[i], nx = fb.x + fb.vx * 0.05, ny = fb.y + fb.vy * 0.05;
        fb.life -= 0.05;
        let hc = false;
        for (const c of m.cocoons) if (c.state === 'idle' && Math.hypot(nx - c.x, ny - c.y) < 18) { c.state = 'charging'; c.timer = 0.65; hc = true; break; }
        if (hc || isWall(m, Math.floor(nx / TILE), Math.floor(ny / TILE)) || fb.life <= 0) {
          bot.observeBoltImpact(m, fb.x, fb.y);
          dropped.push({ x: fb.x, y: fb.y });
          if (!hc) {
            const r = h.hearBolt(fb.x, fb.y, fb.tx, fb.ty, pl, hooks, ns);
            bot.notifyBoltReaction(r);
            if (hmm && (r === 'fooled' || r === 'ping_trap')) hmm.onBait(cellAt(fb.x, fb.y));
          }
          flying.splice(i, 1);
        } else { fb.x = nx; fb.y = ny; }
      }
      for (let i = dropped.length - 1; i >= 0; i--) if (Math.hypot(pl.x - dropped[i].x, pl.y - dropped[i].y) < 18) { dropped.splice(i, 1); bLeft++; }
      if (m.exit.open && Math.hypot(pl.x - m.exit.x, pl.y - m.exit.y) < 22) { won = true; break; }
      if (h.state === 'search' && (h.map.counterPing || h.falseAlarms >= 1) && h.counterPingCd <= 0.055 && Math.hypot(h.x - pl.x, h.y - pl.y) <= 280) {
        bot.notifyHunterSound(pl.x, pl.y, h.x, h.y, 1, 'ping');
        if (hmm) { hmm.onSound(bot.fog, cellAt(h.x, h.y), 1, 'ping'); bot.fog.dirty = true; }
        if (moving) h.hear(pl.x, pl.y, 99, true);
      }
      h.update(0.05, pl, hooks, ns, el, () => { dead = true; });
    }
    alm += h.alarms;
    if (won) { wins++; sWins[s]++; } else if (!dead) to++;
  }
  Math.random = origRand;
  console.log(name.padEnd(24), `${wins}/500 (${(wins / 500 * 100).toFixed(1)}%)`, sWins.map((w, i) => `S${i + 1}:${w}%`).join(' '), `| cc=${cc} gl=${(gl / 500).toFixed(1)} b=${b} p=${(p / 500).toFixed(1)} alm=${(alm / 500).toFixed(2)} to=${to}`);
}

console.log('=== DISCRETE BAYES FILTER (HMM 364) vs OLD_V3 | CRN-500 (zero RNG variance) ===');
eval500('OLD_V3 (baseline)', { useHmm: false });
eval500('HMM_ONLY_PLAN (160,24)', { useHmm: true, mode: 'replace', K: 160, cap: 24, useHmmEvade: false });
eval500('HMM_ONLY_PLAN (220,32)', { useHmm: true, mode: 'replace', K: 220, cap: 32, useHmmEvade: false });
eval500('HMM_ONLY_PLAN (300,44)', { useHmm: true, mode: 'replace', K: 300, cap: 44, useHmmEvade: false });
eval500('HMM_PLAN_EVADE (220,32)', { useHmm: true, mode: 'replace', K: 220, cap: 32, useHmmEvade: true });
eval500('HMM_HYBRID (220,32)', { useHmm: true, mode: 'hybrid', K: 220, cap: 32, useHmmEvade: false });
eval500('HMM_HYB+EVADE (220,32)', { useHmm: true, mode: 'hybrid', K: 220, cap: 32, useHmmEvade: true });
