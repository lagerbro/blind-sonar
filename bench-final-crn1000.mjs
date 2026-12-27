import fs from 'node:fs';
import { createSector, moveCircle, surfaceUnderCircle, isWall, TILE, COLS, ROWS, N_CELLS } from './src/map.js';
import { HunterAI } from './src/ai.js';
import { SlamBotController, HZ_COCOON, HZ_GLASS, HZ_MOSS } from './src/slam-bot.js';
import { HunterBayesFilter } from './src/hmm-filter.js';

const oldW = JSON.parse(fs.readFileSync('C:/Users/Admin/.gemini/antigravity/scratch/blind-sonar/src/slam-weights.json', 'utf8')).weights;
const seeds = [];
for (let s = 0; s < 5; s++) for (let i = 0; i < 50; i++) seeds.push([s, `Q${s + 1}_${i}Z`]);
for (let s = 0; s < 5; s++) for (let i = 0; i < 50; i++) seeds.push([s, `R${s + 1}_${i}Y`]);
for (let s = 0; s < 5; s++) for (let i = 0; i < 100; i++) seeds.push([s, `T${s + 1}_${i}W`]);

function makeRng(seed) {
  let a = seed | 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const origRand = Math.random;
const cellAt = (x, y) => Math.max(0, Math.min(ROWS - 1, Math.floor(y / TILE))) * COLS + Math.max(0, Math.min(COLS - 1, Math.floor(x / TILE)));

function eval1000(name, cfg) {
  let sWins = [0, 0, 0, 0, 0], cc = 0, gl = 0, alm = 0, to = 0, wins = 0;
  for (let idx = 0; idx < seeds.length; idx++) {
    const [s, sd] = seeds[idx];
    Math.random = makeRng(30000 + idx * 7919);
    const m = createSector(s, sd, { headless: true });
    const h = new HunterAI(m);
    const bot = new SlamBotController(oldW);
    const hmm = cfg.macroAlpha ? new HunterBayesFilter(COLS, ROWS) : null;

    // 1) Custom _buildCellCosts for soundPenalty / cocoonCost ablation
    if (cfg.sndPen !== undefined || cfg.ccCost !== undefined) {
      const origBuild = bot._buildCellCosts.bind(bot);
      const sp = cfg.sndPen !== undefined ? cfg.sndPen : 18;
      bot._buildCellCosts = function (soundActive) {
        if (cfg.ccCost === undefined) {
          // Only scale soundFresh temporarily around origBuild (restoring exact value!)
          const savedF = this.soundFresh;
          this.soundFresh = savedF * (sp / 18);
          origBuild(soundActive);
          this.soundFresh = savedF;
        } else {
          // Rebuild clean cost via exact SlamBotController contract (using custom cocoon costs)
          const savedHz = this._savedHz || (this._savedHz = new Uint8Array(N_CELLS));
          const savedF = this.soundFresh;
          if (cfg.ccCost === 0) {
            savedHz.set(this.fog.hazards);
            for (let i = 0; i < N_CELLS; i++) this.fog.hazards[i] &= ~HZ_COCOON;
          }
          this.soundFresh = savedF * (sp / 18);
          origBuild(soundActive);
          this.soundFresh = savedF;
          if (cfg.ccCost === 0) this.fog.hazards.set(savedHz);
        }
      };
    }

    // 2) waitingCool toggle / 2-lunge narrow trigger
    const swLunges = cfg.cool2Lunge ? new Map() : null;
    if (cfg.noWaitCool || cfg.cool2Lunge) {
      const origPick = bot._pickTargetCell.bind(bot);
      bot._pickTargetCell = function (map, pCell, px, py) {
        const saved = this._savedHeat2 || (this._savedHeat2 = new Float32Array(N_CELLS));
        saved.set(this.dangerHeat);
        if (cfg.noWaitCool) {
          this.dangerHeat.fill(0);
        } else if (cfg.cool2Lunge) {
          for (let i = 0; i < N_CELLS; i++) {
            if ((swLunges.get(i) || 0) < 2) this.dangerHeat[i] = 0;
          }
        }
        const res = origPick(map, pCell, px, py);
        this.dangerHeat.set(saved);
        return res;
      };
    }

    // 3) Macro-HMM ONLY on choosing between >=2 known switches (never alters graph weights!)
    if (hmm) {
      const origPick = bot._pickTargetCell.bind(bot);
      const alpha = cfg.macroAlpha;
      bot._pickTargetCell = function (map, pCell, px, py) {
        const allSwActive = map.switches.every((sw) => sw.active);
        if (allSwActive || this.knownGoalCells.length < 2) {
          return origPick(map, pCell, px, py);
        }
        // Score each known unactivated switch by dist + alpha * sumBel around switch & midpoint segment
        let bestCell = this.knownGoalCells[0], bestScore = 1e9;
        for (let i = 0; i < this.knownGoalCells.length; i++) {
          const ci = this.knownGoalCells[i];
          const cr = (ci / COLS) | 0, cc = ci - cr * COLS;
          const tx = cc * TILE + 20, ty = cr * TILE + 20;
          let sumBel = 0;
          // Sample 5 points along segment player -> switch (3x3 bel mass each)
          for (let k = 1; k <= 5; k++) {
            const t = k / 5;
            const sc = cellAt(px + (tx - px) * t, py + (ty - py) * t);
            const sr = (sc / COLS) | 0, scc = sc - sr * COLS;
            for (let dr = -1; dr <= 1; dr++) {
              const rr = sr + dr;
              if (rr < 0 || rr >= ROWS) continue;
              for (let dc = -1; dc <= 1; dc++) {
                const cc2 = scc + dc;
                if (cc2 < 0 || cc2 >= COLS) continue;
                sumBel += hmm.bel[rr * COLS + cc2];
              }
            }
          }
          const score = Math.hypot(tx - px, ty - py) / TILE + alpha * sumBel;
          if (score < bestScore) { bestScore = score; bestCell = ci; }
        }
        this.waitingCool = false;
        return bestCell;
      };
    }

    bot.observeSpawnWave(m, m.playerStart.x, m.playerStart.y);
    const pl = { x: m.playerStart.x, y: m.playerStart.y, r: 9.5, stepDist: 0 };
    if (hmm) hmm.reset(bot.fog, cellAt(pl.x, pl.y));
    let bLeft = m.startBolts, flying = [], dropped = [], jam = 0, won = false, dead = false, el = 0;
    const onSnd = (px, info, kind) => {
      bot.notifyHunterSound(px, pl.y, info.portalX, info.portalY, info.bfsTiles, kind);
      if (hmm && info.bfsTiles >= 0 && info.bfsTiles <= 16) {
        const dx = info.portalX - px, dy = info.portalY - pl.y, l = Math.hypot(dx, dy) || 1, estPx = Math.min(info.bfsTiles * TILE, 5.5 * TILE);
        const ex = Math.max(20, Math.min(COLS * TILE - 20, px + (dx / l) * (l > estPx ? estPx : l)));
        const ey = Math.max(20, Math.min(ROWS * TILE - 20, pl.y + (dy / l) * (l > estPx ? estPx : l)));
        hmm.onSound(bot.fog, cellAt(ex, ey), info.bfsTiles, kind);
      }
    };
    const hooks = {
      hunterStep(px, info) { onSnd(px, info, 'step'); },
      hunterPing(px, info) { onSnd(px, info, 'ping'); },
      hunterWindup(px, portX) {
        bot.notifyHunterSound(px, pl.y, portX, h.y, 1, 'windup');
        if (hmm) hmm.onSound(bot.fog, cellAt(portX, h.y), 1, 'windup');
        if (swLunges) {
          for (const sw of m.switches) {
            if (!sw.active && Math.hypot(sw.x - pl.x, sw.y - pl.y) < 4.5 * TILE) {
              const ci = cellAt(sw.x, sw.y);
              swLunges.set(ci, (swLunges.get(ci) || 0) + 1);
            }
          }
        }
      },
      hunterAnnoyed(px, info) { onSnd(px, info, 'step'); },
      hunterListenClick(px, info) { onSnd(px, info, 'listen'); },
      playerStep() {}, pingClap() {}, boltClang() {},
    };
    const ns = { emit() {} };
    for (let st = 0; st < 2400 && !won && !dead; st++) {
      el += 0.05; if (jam > 0) jam = Math.max(0, jam - 0.05);
      if (hmm) hmm.tick(0.05, bot.fog, cellAt(pl.x, pl.y), { doorFrenzy: m.switches.every((sw) => sw.active), recentChase: bot.imminentDanger > 0.1, jammed: jam > 0, listenOrScan: bot.listenWarn > 0.15 || bot.counterPingWarn > 0.15 });
      const act = bot.decide(0.05, m, pl, h, bLeft, jam);
      if (act.ping) { bot.observePing(m, pl.x, pl.y, 420); h.hear(pl.x, pl.y, 17, false); for (const c of m.cocoons) if (c.state === 'idle' && Math.hypot(pl.x - c.x, pl.y - c.y) < 3.5 * TILE) { c.state = 'charging'; c.timer = 0.65; } }
      const nearSw = m.switches.find((sw) => !sw.active && Math.hypot(pl.x - sw.x, pl.y - sw.y) < 34);
      if (nearSw && act.use) { nearSw.progress = Math.min(1, nearSw.progress + 0.05 / 1.8); if (st % 5 === 0) h.hear(nearSw.x, nearSw.y, 13, false); if (nearSw.progress >= 1) { nearSw.active = true; bot.observeSwitchDone(nearSw.x, nearSw.y); h.hear(nearSw.x, nearSw.y, 20, false); if (m.switches.every((sw) => sw.active)) { m.exit.opening = true; h.frenzy = true; h.hear(m.exit.x, m.exit.y, 26, false); } } }
      if (m.exit.opening && !m.exit.open) { m.exit.openProgress = Math.min(1, m.exit.openProgress + 0.05 / 3.4); if (m.exit.openProgress >= 1) { m.exit.opening = false; m.exit.open = true; h.frenzy = false; } }
      if (act.bolt && bLeft > 0 && act.boltAim) { bLeft--; const dx = act.boltAim.x - pl.x, dy = act.boltAim.y - pl.y, l = Math.hypot(dx, dy) || 1; flying.push({ x: pl.x, y: pl.y, tx: pl.x, ty: pl.y, vx: dx / l * 440, vy: dy / l * 440, life: 1.4 }); }
      const moving = act.ix !== 0 || act.iy !== 0;
      if (moving) { const sp = act.running ? 176 : 86, l = Math.hypot(act.ix, act.iy); moveCircle(m, pl, act.ix / l * sp * 0.05, act.iy / l * sp * 0.05, pl.r); pl.stepDist += sp * 0.05; if (pl.stepDist >= (act.running ? 36 : 44)) { pl.stepDist = 0; const sf = surfaceUnderCircle(m, pl.x, pl.y, pl.r); if (sf === 2) { gl++; h.hear(pl.x, pl.y, act.running ? 16 : 12, false); } else if (act.running && sf !== 3) h.hear(pl.x, pl.y, 13, false); else if (sf !== 3) h.hear(pl.x, pl.y, 2.0, false); } }
      for (const c of m.cocoons) { if (c.state === 'idle') { const dp = Math.hypot(pl.x - c.x, pl.y - c.y); if (dp < 1.4 * TILE || (moving && act.running && dp < 2.2 * TILE)) { c.state = 'charging'; c.timer = 0.65; } } else if (c.state === 'charging') { c.timer -= 0.05; if (c.timer <= 0) { c.state = 'spent'; bot.observeCocoonSpent(c.x, c.y); if (Math.hypot(pl.x - c.x, pl.y - c.y) <= 5 * TILE) { jam = 2.5; cc++; } if (hmm) hmm.onBait(cellAt(c.x, c.y)); h.hearCocoonBlast(c.x, c.y); } } }
      for (let i = flying.length - 1; i >= 0; i--) { const fb = flying[i], nx = fb.x + fb.vx * 0.05, ny = fb.y + fb.vy * 0.05; fb.life -= 0.05; let hc = false; for (const c of m.cocoons) if (c.state === 'idle' && Math.hypot(nx - c.x, ny - c.y) < 18) { c.state = 'charging'; c.timer = 0.65; hc = true; break; } if (hc || isWall(m, Math.floor(nx / TILE), Math.floor(ny / TILE)) || fb.life <= 0) { bot.observeBoltImpact(m, fb.x, fb.y); dropped.push({ x: fb.x, y: fb.y }); if (!hc) { const r = h.hearBolt(fb.x, fb.y, fb.tx, fb.ty, pl, hooks, ns); bot.notifyBoltReaction(r); if (hmm && (r === 'fooled' || r === 'ping_trap')) hmm.onBait(cellAt(fb.x, fb.y)); } flying.splice(i, 1); } else { fb.x = nx; fb.y = ny; } }
      for (let i = dropped.length - 1; i >= 0; i--) if (Math.hypot(pl.x - dropped[i].x, pl.y - dropped[i].y) < 18) { dropped.splice(i, 1); bLeft++; }
      if (m.exit.open && Math.hypot(pl.x - m.exit.x, pl.y - m.exit.y) < 22) { won = true; break; }
      if (h.state === 'search' && (h.map.counterPing || h.falseAlarms >= 1) && h.counterPingCd <= 0.055 && Math.hypot(h.x - pl.x, h.y - pl.y) <= 280) { bot.notifyHunterSound(pl.x, pl.y, h.x, h.y, 1, 'ping'); if (hmm) hmm.onSound(bot.fog, cellAt(h.x, h.y), 1, 'ping'); if (moving) h.hear(pl.x, pl.y, 99, true); }
      h.update(0.05, pl, hooks, ns, el, () => { dead = true; });
    }
    alm += h.alarms;
    if (won) { wins++; sWins[s]++; } else if (!dead) to++;
  }
  Math.random = origRand;
  console.log(name.padEnd(26), `${wins}/1000 (${(wins / 10).toFixed(1)}%)`, sWins.map((w, i) => `S${i + 1}:${(w / 2).toFixed(1)}%`).join(' '), `| cc=${cc} gl=${(gl / 1000).toFixed(2)} alm=${(alm / 1000).toFixed(2)} to=${to}`);
}

console.log('=== FINAL CRN-1000: BRAKES ABLATION + MACRO-HMM SWITCH ORDER ===');
eval1000('BASE_NO_HEAT', {});
eval1000('SND_PEN_8', { sndPen: 8 });
eval1000('SND_PEN_0', { sndPen: 0 });
eval1000('CC_COST_0', { ccCost: 0 });
eval1000('NO_WAIT_COOL', { noWaitCool: true });
eval1000('COOL_2_LUNGES', { cool2Lunge: true });
eval1000('MACRO_HMM_80', { macroAlpha: 80 });
eval1000('MACRO_HMM_160', { macroAlpha: 160 });
eval1000('MACRO_HMM_300', { macroAlpha: 300 });
