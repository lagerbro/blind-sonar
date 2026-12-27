import fs from 'node:fs';
import { createSector, moveCircle, surfaceUnderCircle, isWall, TILE, COLS, ROWS, N_CELLS } from './src/map.js';
import { HunterAI } from './src/ai.js';
import { HunterBayesAI } from './src/hunter-bayes.js';
import { SlamBotController } from './src/slam-bot.js';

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

function evalHunter(label, mode, cfg = {}, limit = seeds.length) {
  let sWins = [0, 0, 0, 0, 0];
  let wins = 0, to = 0, earlyDeaths = 0, alm = 0;
  let boltsThrown = 0, boltsFooled = 0, boltsTrap = 0, boltsAdap = 0;
  let campTicks = 0, totalTicks = 0;
  let sCount = [0, 0, 0, 0, 0];
  const nMaps = Math.min(limit, seeds.length);

  for (let idx = 0; idx < nMaps; idx++) {
    const [s, sd] = seeds[idx];
    sCount[s]++;
    Math.random = makeRng(30000 + idx * 7919);
    const m = createSector(s, sd, { headless: true });
    const h = mode === 'bayes' ? new HunterBayesAI(m, cfg) : new HunterAI(m);
    const bot = new SlamBotController(oldW);

    bot.observeSpawnWave(m, m.playerStart.x, m.playerStart.y);
    const pl = { x: m.playerStart.x, y: m.playerStart.y, r: 9.5, stepDist: 0 };
    let bLeft = m.startBolts, flying = [], dropped = [], jam = 0, won = false, dead = false, el = 0;
    let lastSoundEl = 0;

    const onSnd = (px, info, kind) => {
      bot.notifyHunterSound(px, pl.y, info.portalX, info.portalY, info.bfsTiles, kind);
    };
    const hooks = {
      hunterStep(px, info) { onSnd(px, info, 'step'); },
      hunterPing(px, info) { onSnd(px, info, 'ping'); },
      hunterWindup(px, portX) { bot.notifyHunterSound(px, pl.y, portX, h.y, 1, 'windup'); },
      hunterAnnoyed(px, info) { onSnd(px, info, 'step'); },
      hunterListenClick(px, info) { onSnd(px, info, 'listen'); },
      hunterCutoff() {},
      playerStep() {}, pingClap() {}, boltClang() {},
    };
    const ns = { emit() {} };

    for (let st = 0; st < 2400 && !won && !dead; st++) {
      el += 0.05;
      totalTicks++;
      if (jam > 0) jam = Math.max(0, jam - 0.05);

      const hCell = cellAt(h.x, h.y);
      if (el - lastSoundEl > 1.5) {
        for (let k = 0; k < m.switches.length; k++) {
          if (!m.switches[k].active) {
            const sc = cellAt(m.switches[k].x, m.switches[k].y);
            const d = m.distTable[hCell * N_CELLS + sc];
            if (d !== 0xffff && d < 4) { campTicks++; break; }
          }
        }
      }

      const act = bot.decide(0.05, m, pl, h, bLeft, jam);
      if (act.ping) {
        bot.observePing(m, pl.x, pl.y, 420);
        h.hear(pl.x, pl.y, 17, false);
        lastSoundEl = el;
        for (const c of m.cocoons) if (c.state === 'idle' && Math.hypot(pl.x - c.x, pl.y - c.y) < 3.5 * TILE) { c.state = 'charging'; c.timer = 0.65; }
      }
      const nearSw = m.switches.find((sw) => !sw.active && Math.hypot(pl.x - sw.x, pl.y - sw.y) < 34);
      if (nearSw && act.use) {
        nearSw.progress = Math.min(1, nearSw.progress + 0.05 / 1.8);
        if (st % 5 === 0) { h.hear(nearSw.x, nearSw.y, 13, false); lastSoundEl = el; }
        if (nearSw.progress >= 1) {
          nearSw.active = true;
          bot.observeSwitchDone(nearSw.x, nearSw.y);
          h.hear(nearSw.x, nearSw.y, 20, false);
          lastSoundEl = el;
          if (m.switches.every((sw) => sw.active)) {
            m.exit.opening = true;
            h.frenzy = true;
            h.hear(m.exit.x, m.exit.y, 26, false);
          }
        }
      }
      if (m.exit.opening && !m.exit.open) {
        m.exit.openProgress = Math.min(1, m.exit.openProgress + 0.05 / 3.4);
        if (m.exit.openProgress >= 1) { m.exit.opening = false; m.exit.open = true; h.frenzy = false; }
      }
      if (act.bolt && bLeft > 0 && act.boltAim) {
        bLeft--;
        boltsThrown++;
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
          if (sf === 2) { h.hear(pl.x, pl.y, act.running ? 16 : 12, false); lastSoundEl = el; }
          else if (act.running && sf !== 3) { h.hear(pl.x, pl.y, 13, false); lastSoundEl = el; }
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
            c.state = 'spent';
            bot.observeCocoonSpent(c.x, c.y);
            if (Math.hypot(pl.x - c.x, pl.y - c.y) <= 5 * TILE) jam = 2.5;
            h.hearCocoonBlast(c.x, c.y);
            lastSoundEl = el;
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
            if (r === 'fooled') boltsFooled++;
            else if (r === 'ping_trap') boltsTrap++;
            else if (r === 'adapted') boltsAdap++;
          }
          flying.splice(i, 1);
        } else { fb.x = nx; fb.y = ny; }
      }
      for (let i = dropped.length - 1; i >= 0; i--) if (Math.hypot(pl.x - dropped[i].x, pl.y - dropped[i].y) < 18) { dropped.splice(i, 1); bLeft++; }
      if (m.exit.open && Math.hypot(pl.x - m.exit.x, pl.y - m.exit.y) < 22) { won = true; break; }
      if (h.state === 'search' && (h.map.counterPing || h.falseAlarms >= 1) && h.counterPingCd <= 0.055 && Math.hypot(h.x - pl.x, h.y - pl.y) <= 280) {
        bot.notifyHunterSound(pl.x, pl.y, h.x, h.y, 1, 'ping');
        if (moving) { h.hear(pl.x, pl.y, 99, true); lastSoundEl = el; }
      }
      h.update(0.05, pl, hooks, ns, el, () => { dead = true; });
    }
    alm += h.alarms;
    if (won) { wins++; sWins[s]++; }
    else if (dead) { if (el < 12) earlyDeaths++; }
    else to++;
  }
  Math.random = origRand;
  const pct = (wins / nMaps * 100).toFixed(1);
  const perS = sWins.map((w, i) => `S${i + 1}:${(w / Math.max(1, sCount[i]) * 100).toFixed(1)}%`).join(' ');
  const fooledPct = boltsThrown > 0 ? (boltsFooled / boltsThrown * 100).toFixed(1) : '0.0';
  const trapPct = boltsThrown > 0 ? (boltsTrap / boltsThrown * 100).toFixed(1) : '0.0';
  const adapPct = boltsThrown > 0 ? (boltsAdap / boltsThrown * 100).toFixed(1) : '0.0';
  const campPct = (campTicks / Math.max(1, totalTicks) * 100).toFixed(1);
  console.log(`${label.padEnd(22)} ${wins}/${nMaps} (${pct}%) ${perS} | to=${to} early=${earlyDeaths} foo=${fooledPct}% trp=${trapPct}% adp=${adapPct}% cmp=${campPct}% alm=${(alm / nMaps).toFixed(2)}`);
}

console.log('=== PRODUCTION DEFAULT CHECK: HunterBayesAI vs FSM_V4.3 (CRN-1000) ===');
evalHunter('FSM_V4.3_BASE', 'fsm');
evalHunter('PROD_HUNTER_BAYES', 'bayes', {});





