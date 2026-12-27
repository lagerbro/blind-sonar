import { TILE, WORLD_W, WORLD_H, COLS, ROWS } from './map.js';

export function renderScene(ctx, cw, ch, state) {
  const { map, player, hunter, sonar, bolts, droppedBolts, now, shake, jamTimer, replay, mode, mouseWorld, boltsLeft, slamBot, showHunterBrain, role = 'runner', brainRef = null, hunterArc = null, lungeCd = 0 } = state;
  const isHunterRole = role === 'hunter';
  const focus = isHunterRole ? hunter : player;

  ctx.globalCompositeOperation = 'source-over';
  ctx.fillStyle = '#040508';
  ctx.fillRect(0, 0, cw, ch);

  const scale = Math.min(cw / WORLD_W, ch / WORLD_H);
  const offX = (cw - WORLD_W * scale) * 0.5 + (Math.random() - 0.5) * shake;
  const offY = (ch - WORLD_H * scale) * 0.5 + (Math.random() - 0.5) * shake;

  ctx.save();
  ctx.translate(offX, offY);
  ctx.scale(scale, scale);

  // REPLAY MODE on win / sector_clear / lose — full blueprint + 4s animated trails!
  if (replay && replay.active && (mode === 'lose' || mode === 'win' || mode === 'sector_clear')) {
    drawReplay(ctx, map, replay);
    ctx.restore();
    return;
  }

  // Cut walking ambient sight down to ~1.2-1.4 tiles (crimson aura when playing Hunter!)
  const auraR = isHunterRole ? (hunter.state === 'listen' ? 88 : 58) : 48;
  const pg = ctx.createRadialGradient(focus.x, focus.y, 0, focus.x, focus.y, auraR);
  if (isHunterRole) {
    pg.addColorStop(0, hunter.state === 'listen' ? 'rgba(255, 68, 96, 0.22)' : 'rgba(255, 42, 75, 0.16)');
    pg.addColorStop(1, 'rgba(0, 0, 0, 0)');
  } else {
    pg.addColorStop(0, 'rgba(92, 225, 230, 0.13)');
    pg.addColorStop(1, 'rgba(0, 0, 0, 0)');
  }
  ctx.fillStyle = pg;
  ctx.beginPath();
  ctx.arc(focus.x, focus.y, auraR, 0, Math.PI * 2);
  ctx.fill();

  // Floor surfaces: individual glass shards sparkle even around corners!
  for (let i = 0; i < map.glassTiles.length; i++) {
    const gt = map.glassTiles[i];
    const nearP = Math.hypot(gt.x + TILE * 0.5 - focus.x, gt.y + TILE * 0.5 - focus.y) < 62 ? 0.42 : 0;
    const gBase = Math.max(gt.glow, nearP);
    if (gBase > 0.04) {
      ctx.fillStyle = `rgba(210, 200, 255, ${gBase * 0.14})`;
      ctx.fillRect(gt.x + 2, gt.y + 2, TILE - 4, TILE - 4);
    }
    for (let j = 0; j < gt.shards.length; j++) {
      const sh = gt.shards[j];
      const nearSh = Math.hypot(sh.x - focus.x, sh.y - focus.y) < 58 ? 0.5 : 0;
      const sg = Math.max(sh.glow, nearSh);
      if (sg < 0.04) continue;
      ctx.strokeStyle = `rgba(235, 230, 255, ${sg * 0.85})`;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(sh.x - Math.cos(sh.ang) * sh.len * 0.5, sh.y - Math.sin(sh.ang) * sh.len * 0.5);
      ctx.lineTo(sh.x + Math.cos(sh.ang) * sh.len * 0.5, sh.y + Math.sin(sh.ang) * sh.len * 0.5);
      ctx.stroke();
    }
  }

  for (let i = 0; i < map.mossTiles.length; i++) {
    const mt = map.mossTiles[i];
    const nearP = Math.hypot(mt.x + TILE * 0.5 - focus.x, mt.y + TILE * 0.5 - focus.y) < 60 ? 0.35 : 0;
    const g = Math.max(mt.glow, nearP);
    if (g < 0.04) continue;
    ctx.fillStyle = `rgba(45, 190, 130, ${g * 0.18})`;
    ctx.fillRect(mt.x + 2, mt.y + 2, TILE - 4, TILE - 4);
    ctx.fillStyle = `rgba(74, 222, 128, ${g * 0.34})`;
    ctx.beginPath();
    ctx.arc(mt.x + 12, mt.y + 14, 2, 0, Math.PI * 2);
    ctx.arc(mt.x + 27, mt.y + 24, 2.5, 0, Math.PI * 2);
    ctx.arc(mt.x + 22, mt.y + 11, 1.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Additive neon layer for walls & living wavefronts
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.lineCap = 'round';

  // Batched active wall chunks (grouped by color + alpha bucket -> ~6-12 strokes instead of 1000!)
  const chunks = map.chunks;
  const active = map.activeChunks;
  if (active.length > 0) {
    const buckets = new Map();
    for (let i = 0; i < active.length; i++) {
      const ch = chunks[active[i]];
      if (ch.intensity < 0.025) continue;
      // Quantize alpha into 8 levels for smooth fading + tiny draw call count!
      const aq = Math.min(8, Math.max(1, Math.round(ch.intensity * 8)));
      const bKey = `${ch.r},${ch.g},${ch.b},${aq}`;
      let list = buckets.get(bKey);
      if (!list) {
        list = { r: ch.r, g: ch.g, b: ch.b, a: aq / 8, items: [] };
        buckets.set(bKey, list);
      }
      list.items.push(ch);
    }
    buckets.forEach((bk) => {
      ctx.beginPath();
      for (let i = 0; i < bk.items.length; i++) {
        const ch = bk.items[i];
        ctx.moveTo(ch.x1, ch.y1);
        ctx.lineTo(ch.x2, ch.y2);
      }
      // Outer soft glow halo
      ctx.strokeStyle = `rgba(${bk.r}, ${bk.g}, ${bk.b}, ${bk.a * 0.35})`;
      ctx.lineWidth = 6;
      ctx.stroke();
      // Crisp bright inner core
      ctx.strokeStyle = `rgba(${Math.min(255, bk.r + 50)}, ${Math.min(255, bk.g + 50)}, ${Math.min(255, bk.b + 50)}, ${bk.a * 0.92})`;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    });
  }

  // Living wavefront polylines bending around corners
  for (let wIdx = 0; wIdx < sonar.waves.length; wIdx++) {
    const w = sonar.waves[wIdx];
    const alpha = Math.max(0, w.life * (w.isHunterPing ? 0.85 : 0.55));
    if (alpha < 0.02) continue;

    ctx.strokeStyle = `rgba(${w.r}, ${w.g}, ${w.b}, ${alpha})`;
    ctx.lineWidth = w.isHunterPing ? 2.2 : 1.4;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < w.rays.length; i++) {
      const ray = w.rays[i];
      if (w.radius <= ray.t1) {
        const px = w.ox + ray.dx * w.radius;
        const py = w.oy + ray.dy * w.radius;
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      } else {
        started = false;
      }
    }
    ctx.stroke();
  }

  ctx.restore();

  const pulse = 0.5 + 0.5 * Math.sin(now * 5.2);

  // Echo-cocoons (toxic yellow crackling pods!)
  for (let i = 0; i < map.cocoons.length; i++) {
    const cc = map.cocoons[i];
    const distP = Math.hypot(cc.x - player.x, cc.y - player.y);
    const nearA = distP < 95 ? (1 - distP / 95) * 0.65 : 0;
    const vis = cc.state === 'charging' ? 1 : Math.max(cc.reveal, nearA, cc.state === 'spent' ? 0.14 : 0);
    if (vis < 0.04) continue;
    ctx.save();
    ctx.translate(cc.x, cc.y);
    ctx.globalAlpha = vis;
    if (cc.state === 'charging') {
      const rRing = 12 + (1 - cc.timer / 0.65) * 18;
      ctx.strokeStyle = '#eaff00';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(0, 0, rRing, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.fillStyle = cc.state === 'spent' ? '#374151' : (cc.state === 'charging' ? '#ffffff' : '#d9f99d');
    ctx.beginPath();
    ctx.arc(0, 0, cc.state === 'charging' ? 9 + pulse * 3 : (cc.state === 'spent' ? 4.5 : 6.5 + pulse * 1.5), 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = cc.state === 'spent' ? '#4b5563' : '#facc15';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(0, 0, cc.state === 'spent' ? 8 : 11, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // Switches: Hunter knows where switches are faintly! Runner sees them only via sonar/proximity.
  for (let i = 0; i < map.switches.length; i++) {
    const sw = map.switches[i];
    const distP = Math.hypot(sw.x - focus.x, sw.y - focus.y);
    const nearA = distP < 50 ? (1 - distP / 50) * 0.9 : 0;
    const resA = sw.resonance > 0 ? Math.min(1, sw.resonance / 0.8) : 0;
    const hunterMemA = isHunterRole ? (sw.active ? 0.25 : 0.42) : 0;
    const baseA = sw.active ? Math.max(0.15, sw.reveal * 0.6, hunterMemA) : Math.max(nearA, resA, sw.reveal * 0.7, hunterMemA);
    if (baseA < 0.04) continue;
    ctx.save();
    ctx.translate(sw.x, sw.y);
    ctx.fillStyle = sw.active ? `rgba(52, 211, 153, ${baseA})` : `rgba(255, 183, 3, ${baseA})`;
    ctx.beginPath();
    ctx.arc(0, 0, sw.active ? 7 : 6 + pulse * 2.2, 0, Math.PI * 2);
    ctx.fill();

    if (sw.progress > 0 && !sw.active && (!isHunterRole || distP < 120)) {
      ctx.strokeStyle = '#ffb703';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(0, 0, 18, -Math.PI * 0.5, -Math.PI * 0.5 + sw.progress * Math.PI * 2);
      ctx.stroke();
    }

    // Floating [E] context marker when runner is in interaction range
    if (!isHunterRole && !sw.active && distP < 36) {
      ctx.fillStyle = 'rgba(255, 183, 3, 0.95)';
      ctx.font = 'bold 11px ui-monospace, SFMono-Regular, monospace';
      ctx.textAlign = 'center';
      ctx.fillText('[E]', 0, -16);
    }
    ctx.restore();
  }

  // Exit door: Hunter always knows faint outline of their labyrinth exit!
  const ex = map.exit;
  const distEx = Math.hypot(ex.x - focus.x, ex.y - focus.y);
  const exNear = distEx < 54 ? (1 - distEx / 54) * 0.85 : 0;
  const exRes = ex.resonance > 0 ? Math.min(1, ex.resonance / 0.8) : 0;
  const exHunterA = isHunterRole ? 0.36 : 0;
  const exAlpha = (ex.open || ex.opening)
    ? 0.88 + pulse * 0.12
    : Math.max(exNear, exRes, ex.reveal * 0.65, exHunterA);
  if (exAlpha >= 0.04) {
    ctx.save();
    ctx.translate(ex.x, ex.y);
    ctx.strokeStyle = ex.open ? `rgba(52, 211, 153, ${exAlpha})` : `rgba(255, 183, 3, ${exAlpha})`;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(-14, -14, 28, 28);
    if (ex.open) {
      ctx.fillStyle = `rgba(52, 211, 153, ${0.28 + pulse * 0.2})`;
      ctx.fillRect(-12, -12, 24, 24);
    } else if (ex.opening) {
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(0, 0, 21, -Math.PI * 0.5, -Math.PI * 0.5 + ex.openProgress * Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Dropped retrievable bolts
  for (let i = 0; i < droppedBolts.length; i++) {
    const db = droppedBolts[i];
    ctx.fillStyle = `rgba(255, 183, 3, ${0.45 + pulse * 0.35})`;
    ctx.beginPath();
    ctx.arc(db.x, db.y, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Flying bolts
  for (let i = 0; i < bolts.length; i++) {
    const b = bolts[i];
    ctx.fillStyle = '#ffd166';
    ctx.beginPath();
    ctx.arc(b.x, b.y, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Frozen delayed silhouettes (hunter for runner, moving runner for hunter counter-ping!)
  for (let i = 0; i < sonar.ghosts.length; i++) {
    const gh = sonar.ghosts[i];
    const showGhost = isHunterRole ? gh.color === '#5ce1e6' : gh.color !== '#5ce1e6';
    if (!showGhost) continue;
    const a = Math.max(0, gh.life / gh.maxLife);
    const isCyan = gh.color === '#5ce1e6';
    ctx.save();
    ctx.globalAlpha = a * 0.9;
    ctx.strokeStyle = isCyan ? '#5ce1e6' : '#ff2a4b';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(gh.x, gh.y, gh.r + 3, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = isCyan ? 'rgba(92, 225, 230, 0.42)' : 'rgba(255, 42, 75, 0.38)';
    ctx.beginPath();
    ctx.arc(gh.x, gh.y, gh.r - 1, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // Acoustic sound ripples (visible through darkness in Hunter mode!)
  if (isHunterRole && sonar.ripples) {
    for (let i = 0; i < sonar.ripples.length; i++) {
      const rp = sonar.ripples[i];
      const a = Math.max(0, rp.life / rp.maxLife);
      ctx.save();
      ctx.strokeStyle = `rgba(${rp.r}, ${rp.g}, ${rp.b}, ${a * 0.85})`;
      ctx.lineWidth = rp.lineWidth;
      ctx.beginPath();
      ctx.arc(rp.x, rp.y, rp.radius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  const distP = Math.hypot(hunter.x - player.x, hunter.y - player.y);

  if (isHunterRole) {
    // Runner ONLY visible to human Hunter in close LOS breathing range (< 64px)!
    if (hunter.lastPortal.los && distP < 64) {
      const vis = Math.max(0.25, 1 - distP / 64);
      ctx.save();
      ctx.globalAlpha = vis;
      ctx.fillStyle = '#e0f2fe';
      ctx.beginPath();
      ctx.arc(player.x, player.y, player.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#5ce1e6';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(player.x, player.y, player.r + 3, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // Lunge cursor reticle (crimson!)
    if (mode === 'playing' && mouseWorld) {
      const ready = lungeCd <= 0 && hunter.state !== 'recover';
      ctx.save();
      ctx.strokeStyle = ready ? 'rgba(255, 68, 96, 0.72)' : 'rgba(148, 163, 184, 0.35)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(mouseWorld.x, mouseWorld.y, 8, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = ready ? 'rgba(255, 68, 96, 0.85)' : 'rgba(148, 163, 184, 0.45)';
      ctx.beginPath();
      ctx.arc(mouseWorld.x, mouseWorld.y, 2, 0, Math.PI * 2);
      ctx.fill();
      if (hunter.state === 'windup') {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(hunter.x, hunter.y);
        ctx.lineTo(hunter.x + hunter.lungeDirX * 56, hunter.y + hunter.lungeDirY * 56);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Playable Hunter body
    ctx.save();
    ctx.fillStyle = hunter.state === 'windup' ? '#ffffff' : (hunter.state === 'recover' ? '#94a3b8' : '#ff2a4b');
    ctx.beginPath();
    ctx.arc(hunter.x, hunter.y, hunter.r + (hunter.state === 'windup' ? 3 : 0), 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = hunter.state === 'listen'
      ? 'rgba(251, 146, 60, 0.95)'
      : hunter.state === 'recover'
        ? 'rgba(148, 163, 184, 0.7)'
        : 'rgba(255, 110, 130, 0.85)';
    ctx.lineWidth = hunter.state === 'listen' ? 2.5 : 1.6;
    ctx.beginPath();
    ctx.arc(hunter.x, hunter.y, hunter.r + (hunter.state === 'listen' ? 8 + pulse * 6 : 3), 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  } else {
    // Direct close-range LOS hunter visual (or bright windup / annoyed pause!)
    const showDirect = hunter.state === 'windup' || hunter.state === 'pause' || (hunter.lastPortal.los && distP < 120);
    if (showDirect) {
      const vis = (hunter.state === 'windup' || hunter.state === 'pause') ? 1 : Math.max(0, 1 - distP / 120);
      ctx.save();
      ctx.globalAlpha = vis;
      ctx.fillStyle = hunter.state === 'windup' ? '#ffffff' : (hunter.state === 'pause' ? '#fb923c' : '#ff2a4b');
      ctx.beginPath();
      ctx.arc(hunter.x, hunter.y, hunter.r + (hunter.state === 'windup' ? 3 : 0), 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = hunter.state === 'pause' ? '#fb923c' : '#ff2a4b';
      ctx.lineWidth = hunter.state === 'windup' ? 4 : 2;
      ctx.beginPath();
      ctx.arc(hunter.x, hunter.y, hunter.r + 7 + pulse * 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // Subtle amber cursor ring (NOT a line from player — avoids looking like a broken compass!)
    if (mode === 'playing' && boltsLeft > 0 && mouseWorld) {
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 183, 3, 0.5)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(mouseWorld.x, mouseWorld.y, 7, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = 'rgba(255, 183, 3, 0.65)';
      ctx.beginPath();
      ctx.arc(mouseWorld.x, mouseWorld.y, 1.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Player dot
    ctx.fillStyle = '#e0f2fe';
    ctx.beginPath();
    ctx.arc(player.x, player.y, player.r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(92, 225, 230, 0.7)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(player.x, player.y, player.r + 2.5, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Subtle live Fog-of-War SLAM mental map overlay when runner bot is active (NEVER in Hunter role!)
  if (!isHunterRole && slamBot && slamBot.fog && mode === 'playing') {
    const cells = slamBot.fog.cells;
    const hz = slamBot.fog.hazards;
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const idx = r * COLS + c;
        const st = cells[idx];
        if (st === 0) continue;
        const x = c * TILE;
        const y = r * TILE;
        if (st === 2) {
          ctx.strokeStyle = 'rgba(92, 225, 230, 0.14)';
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 2, y + 2, TILE - 4, TILE - 4);
        } else {
          ctx.fillStyle = (hz[idx] & 1)
            ? 'rgba(210, 200, 255, 0.09)'
            : (hz[idx] & 4)
              ? 'rgba(250, 204, 21, 0.14)'
              : 'rgba(92, 225, 230, 0.025)';
          ctx.fillRect(x + 1, y + 1, TILE - 2, TILE - 2);
        }
      }
    }
    if (slamBot.lastTargetCell >= 0) {
      const tr = (slamBot.lastTargetCell / COLS) | 0;
      const tc = slamBot.lastTargetCell - tr * COLS;
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.strokeRect(tc * TILE + 6, tr * TILE + 6, TILE - 12, TILE - 12);
      ctx.setLineDash([]);
    }
    if (slamBot.soundCell >= 0 && slamBot.soundFresh >= 0.15) {
      const sr = (slamBot.soundCell / COLS) | 0;
      const sc = slamBot.soundCell - sr * COLS;
      ctx.strokeStyle = `rgba(255, 42, 75, ${slamBot.soundFresh * 0.5})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(sc * TILE + 20, sr * TILE + 20, 14, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (slamBot.dangerHeat) {
      for (let i = 0; i < slamBot.dangerHeat.length; i++) {
        const hv = slamBot.dangerHeat[i];
        if (hv < 0.08) continue;
        const hr = (i / COLS) | 0;
        const hc = i - hr * COLS;
        ctx.fillStyle = `rgba(255, 42, 75, ${hv * 0.16})`;
        ctx.fillRect(hc * TILE + 3, hr * TILE + 3, TILE - 6, TILE - 6);
      }
    }
  }

  // Live HunterBayesAI belief map overlay (toggle with [H] — uses passive brain in Hunter role!)
  const activeBrain = brainRef || hunter;
  if (showHunterBrain && activeBrain && activeBrain.bel && mode === 'playing') {
    const bel = activeBrain.bel;
    let maxB = 1e-6;
    for (let i = 0; i < bel.length; i++) if (bel[i] > maxB) maxB = bel[i];
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const v = bel[r * COLS + c] / maxB;
        if (v < 0.06) continue;
        ctx.fillStyle = `rgba(255, 42, 75, ${Math.min(0.42, v * 0.40)})`;
        ctx.fillRect(c * TILE + 2, r * TILE + 2, TILE - 4, TILE - 4);
      }
    }
    if (activeBrain.cutoffCell >= 0) {
      const cr = (activeBrain.cutoffCell / COLS) | 0;
      const cc = activeBrain.cutoffCell - cr * COLS;
      ctx.save();
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.9)';
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(cc * TILE + 4, cr * TILE + 4, TILE - 8, TILE - 8);
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(hunter.x, hunter.y);
      ctx.lineTo(cc * TILE + 20, cr * TILE + 20);
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.5)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    }
    if (activeBrain.estThrowCell >= 0) {
      const tr = (activeBrain.estThrowCell / COLS) | 0;
      const tc = activeBrain.estThrowCell - tr * COLS;
      ctx.strokeStyle = 'rgba(251, 146, 60, 0.75)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(tc * TILE + 12, tr * TILE + 12);
      ctx.lineTo(tc * TILE + 28, tr * TILE + 28);
      ctx.moveTo(tc * TILE + 28, tr * TILE + 12);
      ctx.lineTo(tc * TILE + 12, tr * TILE + 28);
      ctx.stroke();
    }
  }

  ctx.restore();

  // Faint directional edge arcs (objective hints for runner, loud sound / siren hints for hunter!)
  if (mode === 'playing') {
    const drawEdgeArc = (tx, ty, hint, rCol, gCol, bCol) => {
      if (hint <= 0.02) return;
      const sx = focus.x * scale + offX;
      const sy = focus.y * scale + offY;
      const exS = tx * scale + offX;
      const eyS = ty * scale + offY;
      const ang = Math.atan2(eyS - sy, exS - sx);
      const rad = Math.min(cw, ch) * 0.44;
      const cx = cw * 0.5;
      const cy = ch * 0.5;
      ctx.save();
      ctx.strokeStyle = `rgba(${rCol}, ${gCol}, ${bCol}, ${Math.min(0.85, hint * 0.65)})`;
      ctx.lineWidth = 4;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.arc(cx, cy, rad, ang - 0.16, ang + 0.16);
      ctx.stroke();
      ctx.restore();
    };
    if (isHunterRole) {
      if (hunterArc && hunterArc.timer > 0) {
        drawEdgeArc(hunterArc.x, hunterArc.y, hunterArc.timer, hunterArc.r, hunterArc.g, hunterArc.b);
      }
      if (map.exit.opening || map.exit.open) {
        drawEdgeArc(map.exit.x, map.exit.y, 1.0, 255, 42, 75);
      }
    } else {
      const needSwitches = map.switches.some((s) => !s.active);
      if (needSwitches) {
        for (let i = 0; i < map.switches.length; i++) {
          const sw = map.switches[i];
          if (!sw.active) drawEdgeArc(sw.x, sw.y, sw.edgeHint, 255, 183, 3);
        }
      } else {
        drawEdgeArc(map.exit.x, map.exit.y, map.exit.edgeHint, 52, 211, 153);
      }
    }
  }

  // Directional BFS portal vignette
  const bfsTiles = hunter.lastPortal.bfsTiles;
  if (!isHunterRole && bfsTiles >= 0 && bfsTiles <= 7 && mode === 'playing') {
    const danger = Math.max(0, 1 - bfsTiles / 7);
    const vx = (hunter.lastPortal.portalX - player.x) * scale + offX;
    const vy = (hunter.lastPortal.portalY - player.y) * scale + offY;
    const pSx = player.x * scale + offX;
    const pSy = player.y * scale + offY;
    const ang = Math.atan2(vy - pSy, vx - pSx);
    const exEdge = cw * 0.5 + Math.cos(ang) * (cw * 0.48);
    const eyEdge = ch * 0.5 + Math.sin(ang) * (ch * 0.48);
    const rad = Math.max(cw, ch) * 0.42;

    const vg = ctx.createRadialGradient(exEdge, eyEdge, 10, exEdge, eyEdge, rad);
    const pulseDanger = 0.7 + 0.3 * Math.sin(now * (4 + danger * 10));
    vg.addColorStop(0, `rgba(255, 42, 75, ${danger * 0.38 * pulseDanger})`);
    vg.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = vg;
    ctx.fillRect(0, 0, cw, ch);
  }

  // Windup / Frenzy crimson flash
  if ((hunter.state === 'windup' || hunter.frenzy) && mode === 'playing') {
    const a = hunter.state === 'windup' ? 0.16 : 0.04 + 0.04 * Math.sin(now * 8);
    ctx.fillStyle = `rgba(255, 42, 75, ${a})`;
    ctx.fillRect(0, 0, cw, ch);
  }

  // Cocoon sonar jam static noise flash!
  if (jamTimer > 0 && mode === 'playing') {
    ctx.fillStyle = `rgba(250, 204, 21, ${Math.min(0.18, jamTimer * 0.08)})`;
    ctx.fillRect(0, 0, cw, ch);
    ctx.fillStyle = `rgba(255, 255, 255, ${Math.min(0.22, jamTimer * 0.09)})`;
    for (let i = 0; i < 48; i++) {
      ctx.fillRect(Math.random() * cw, Math.random() * ch, 18 + Math.random() * 60, 1.5);
    }
  }
}

function drawReplay(ctx, map, replay) {
  if (replay.revealFull) {
    // Full blueprint (win OR player clicked "Раскрыть всю карту")
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const t = map.grid[r][c];
        if (t === 1) {
          ctx.fillStyle = 'rgba(148, 163, 184, 0.14)';
          ctx.fillRect(c * TILE + 1, r * TILE + 1, TILE - 2, TILE - 2);
        } else if (t === 2) {
          ctx.fillStyle = 'rgba(210, 200, 255, 0.08)';
          ctx.fillRect(c * TILE + 2, r * TILE + 2, TILE - 4, TILE - 4);
        } else if (t === 3) {
          ctx.fillStyle = 'rgba(74, 222, 128, 0.08)';
          ctx.fillRect(c * TILE + 2, r * TILE + 2, TILE - 4, TILE - 4);
        }
      }
    }
  } else {
    // No-spoiler death replay: draw ONLY discovered wall chunks!
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.42)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i < map.chunks.length; i++) {
      const ch = map.chunks[i];
      if (!ch.discovered) continue;
      ctx.moveTo(ch.x1, ch.y1);
      ctx.lineTo(ch.x2, ch.y2);
    }
    ctx.stroke();
  }

  const total = replay.playerPath.length;
  if (total < 2) return;
  const maxIdx = Math.min(total - 1, Math.floor(replay.progress * (total - 1)));

  // Animated HunterBayesAI belief mist synced to replay scrubber!
  if (replay.hunterBeliefs && replay.hunterBeliefs.length > 0 && replay.revealFull) {
    const bIdx = Math.min(replay.hunterBeliefs.length - 1, Math.max(0, maxIdx - 1));
    const snap = replay.hunterBeliefs[bIdx];
    const q = snap.b;
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const v = q[r * COLS + c];
        if (v < 16) continue;
        ctx.fillStyle = `rgba(255, 42, 75, ${(v / 255) * 0.28})`;
        ctx.fillRect(c * TILE + 2, r * TILE + 2, TILE - 4, TILE - 4);
      }
    }
    if (snap.c >= 0) {
      const cr = (snap.c / COLS) | 0;
      const cc = snap.c - cr * COLS;
      ctx.save();
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.78)';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(cc * TILE + 5, cr * TILE + 5, TILE - 10, TILE - 10);
      ctx.setLineDash([]);
      ctx.restore();
    }
  }

  // Player cyan trail
  ctx.strokeStyle = 'rgba(92, 225, 230, 0.85)';
  ctx.lineWidth = 2.6;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(replay.playerPath[0].x, replay.playerPath[0].y);
  for (let i = 1; i <= maxIdx; i++) {
    ctx.lineTo(replay.playerPath[i].x, replay.playerPath[i].y);
  }
  ctx.stroke();

  // Hunter crimson trail
  ctx.strokeStyle = 'rgba(255, 42, 75, 0.82)';
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.moveTo(replay.hunterPath[0].x, replay.hunterPath[0].y);
  for (let i = 1; i <= maxIdx; i++) {
    ctx.lineTo(replay.hunterPath[i].x, replay.hunterPath[i].y);
  }
  ctx.stroke();

  // Events (bolts / cocoons / switches)
  for (let i = 0; i < replay.events.length; i++) {
    const ev = replay.events[i];
    if (ev.idx > maxIdx) continue;
    ctx.fillStyle = ev.color;
    ctx.beginPath();
    ctx.arc(ev.x, ev.y, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Moving heads
  const pp = replay.playerPath[maxIdx];
  const hp = replay.hunterPath[maxIdx];
  ctx.fillStyle = '#e0f2fe';
  ctx.beginPath();
  ctx.arc(pp.x, pp.y, 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#ff2a4b';
  ctx.beginPath();
  ctx.arc(hp.x, hp.y, 7, 0, Math.PI * 2);
  ctx.fill();
}
