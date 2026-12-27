import { castRay, lightChunkAt, hasLineOfSight, TILE } from './map.js';

export class SonarSystem {
  constructor() {
    this.waves = [];
    this.ghosts = []; // Frozen delayed hunter silhouettes { x, y, life, maxLife, r }
    this.ripples = []; // Acoustic sound ripples for Hunter mode { x, y, r, g, b, radius, maxR, life, maxLife }
  }

  clear() {
    this.waves.length = 0;
    this.ghosts.length = 0;
    this.ripples.length = 0;
  }

  emitRipple(x, y, r, g, b, maxR = 64, dur = 1.15, lineWidth = 2.2) {
    this.ripples.push({ x, y, r, g, b, radius: 6, maxR, life: dur, maxLife: dur, lineWidth });
  }

  emit(map, ox, oy, opts) {
    const rayCount = opts.rays ?? 150;
    const maxDist = opts.maxDist ?? 360;
    const speed = opts.speed ?? 420;
    const r = opts.r ?? 92;
    const g = opts.g ?? 225;
    const b = opts.b ?? 230;
    const strength = opts.strength ?? 1.0;
    const bounce = opts.bounce !== false;
    const isHunterPing = !!opts.isHunterPing;

    const rayData = [];
    for (let i = 0; i < rayCount; i++) {
      const ang = (i / rayCount) * Math.PI * 2;
      const dx = Math.cos(ang);
      const dy = Math.sin(ang);
      const h1 = castRay(map, ox, oy, dx, dy, maxDist);

      let h2 = null;
      let rx = 0, ry = 0;
      if (bounce && h1.seg) {
        const rem = (maxDist - h1.t) * 0.56;
        if (rem > 22) {
          const dot = dx * h1.seg.nx + dy * h1.seg.ny;
          rx = dx - 2 * dot * h1.seg.nx;
          ry = dy - 2 * dot * h1.seg.ny;
          h2 = castRay(map, h1.x + h1.seg.nx * 0.6, h1.y + h1.seg.ny * 0.6, rx, ry, rem);
        }
      }

      rayData.push({
        dx, dy,
        t1: h1.t, x1: h1.x, y1: h1.y, seg1: h1.seg, u1: h1.u, hit1: false,
        rx, ry,
        t2: h2 ? h2.t : 0, x2: h2 ? h2.x : 0, y2: h2 ? h2.y : 0,
        seg2: h2 ? h2.seg : null, u2: h2 ? h2.u : 0, hit2: false,
      });
    }

    this.waves.push({
      ox, oy,
      radius: 0,
      maxDist,
      speed,
      r, g, b,
      strength,
      isHunterPing,
      rays: rayData,
      checkedHunter: false,
      checkedPlayer: false,
      checkedObjs: false,
      life: 1,
    });
  }

  update(dt, now, map, player, playerMoving, hunter, onCounterPingHit) {
    // Decay ONLY active lit wall chunks via O(1) swap-remove!
    const chunks = map.chunks;
    const active = map.activeChunks;
    for (let i = active.length - 1; i >= 0; i--) {
      const chIdx = active[i];
      const ch = chunks[chIdx];
      ch.intensity = Math.max(0, ch.intensity - dt * 0.44);
      if (ch.intensity <= 0.015) {
        ch.intensity = 0;
        ch.activeIdx = -1;
        const last = active.pop();
        if (i < active.length) {
          active[i] = last;
          chunks[last].activeIdx = i;
        }
      }
    }

    // Decay glass shards & moss shimmers
    for (let i = 0; i < map.glassTiles.length; i++) {
      const gt = map.glassTiles[i];
      gt.glow = Math.max(0, gt.glow - dt * 0.55);
      for (let j = 0; j < gt.shards.length; j++) {
        gt.shards[j].glow = Math.max(0, gt.shards[j].glow - dt * 0.45);
      }
    }
    for (let i = 0; i < map.mossTiles.length; i++) {
      map.mossTiles[i].glow = Math.max(0, map.mossTiles[i].glow - dt * 0.55);
    }

    // Decay switch/exit/cocoon reveal & resonance
    for (let i = 0; i < map.switches.length; i++) {
      map.switches[i].reveal = Math.max(0, map.switches[i].reveal - dt * 0.35);
      map.switches[i].resonance = Math.max(0, map.switches[i].resonance - dt);
      map.switches[i].edgeHint = Math.max(0, map.switches[i].edgeHint - dt);
    }
    for (let i = 0; i < map.cocoons.length; i++) {
      map.cocoons[i].reveal = Math.max(0, map.cocoons[i].reveal - dt * 0.32);
    }
    map.exit.reveal = Math.max(0, map.exit.reveal - dt * 0.35);
    map.exit.resonance = Math.max(0, map.exit.resonance - dt);
    map.exit.edgeHint = Math.max(0, map.exit.edgeHint - dt);

    // Decay frozen silhouettes
    for (let i = this.ghosts.length - 1; i >= 0; i--) {
      this.ghosts[i].life -= dt;
      if (this.ghosts[i].life <= 0) this.ghosts.splice(i, 1);
    }

    // Expand & fade acoustic ripples (Hunter mode)
    for (let i = this.ripples.length - 1; i >= 0; i--) {
      const rp = this.ripples[i];
      rp.life -= dt;
      const t = 1 - Math.max(0, rp.life / rp.maxLife);
      rp.radius = 6 + (rp.maxR - 6) * (1 - (1 - t) * (1 - t));
      if (rp.life <= 0) this.ripples.splice(i, 1);
    }

    // Advance traveling waves
    for (let wIdx = this.waves.length - 1; wIdx >= 0; wIdx--) {
      const w = this.waves[wIdx];
      const prevR = w.radius;
      w.radius += w.speed * dt;
      w.life = Math.max(0, 1 - w.radius / w.maxDist);

      // Illuminate wall chunks at exact wave arrival time
      for (let i = 0; i < w.rays.length; i++) {
        const ray = w.rays[i];
        if (!ray.hit1 && w.radius >= ray.t1) {
          ray.hit1 = true;
          if (ray.seg1) {
            const atten = Math.max(0.25, 1 - ray.t1 / w.maxDist) * w.strength;
            lightChunkAt(map, ray.seg1, ray.u1, w.r, w.g, w.b, atten, now);
          }
        }
        if (ray.hit1 && !ray.hit2 && ray.seg2 && w.radius >= ray.t1 + ray.t2) {
          ray.hit2 = true;
          const totalT = ray.t1 + ray.t2;
          const atten = Math.max(0.18, 1 - totalT / w.maxDist) * w.strength * 0.62;
          lightChunkAt(map, ray.seg2, ray.u2, w.r, w.g, w.b, atten, now);
        }
      }

      // Reveal glass shards individually (works cleanly around wall corners!)
      if (!w.isHunterPing) {
        for (let i = 0; i < map.glassTiles.length; i++) {
          const gt = map.glassTiles[i];
          for (let j = 0; j < gt.shards.length; j++) {
            const sh = gt.shards[j];
            const d = Math.hypot(sh.x - w.ox, sh.y - w.oy);
            if (d >= prevR && d <= w.radius && d < w.maxDist * 0.92 && hasLineOfSight(map, w.ox, w.oy, sh.x, sh.y)) {
              const gVal = Math.max(0.35, 1 - d / w.maxDist) * w.strength;
              sh.glow = Math.max(sh.glow, gVal);
              gt.glow = Math.max(gt.glow, gVal * 0.65);
            }
          }
        }
        for (let i = 0; i < map.mossTiles.length; i++) {
          const mt = map.mossTiles[i];
          const mx = mt.x + TILE * 0.5;
          const my = mt.y + TILE * 0.5;
          const d = Math.hypot(mx - w.ox, my - w.oy);
          if (d >= prevR && d <= w.radius && d < w.maxDist * 0.9 && hasLineOfSight(map, w.ox, w.oy, mx, my)) {
            mt.glow = Math.max(mt.glow, Math.max(0.28, 1 - d / w.maxDist) * w.strength * 0.85);
          }
        }

        // Reveal switches, exit & echo-cocoons (ONLY active ping resonates objectives!)
        for (let i = 0; i < map.switches.length; i++) {
          const sw = map.switches[i];
          const d = Math.hypot(sw.x - w.ox, sw.y - w.oy);
          if (d >= prevR && d <= w.radius && hasLineOfSight(map, w.ox, w.oy, sw.x, sw.y)) {
            sw.reveal = 1.0;
            sw.resonance = Math.max(sw.resonance, 2.0);
          }
        }
        for (let i = 0; i < map.cocoons.length; i++) {
          const cc = map.cocoons[i];
          const d = Math.hypot(cc.x - w.ox, cc.y - w.oy);
          if (d >= prevR && d <= w.radius && hasLineOfSight(map, w.ox, w.oy, cc.x, cc.y)) {
            cc.reveal = 1.0;
          }
        }
        const de = Math.hypot(map.exit.x - w.ox, map.exit.y - w.oy);
        if (de >= prevR && de <= w.radius && hasLineOfSight(map, w.ox, w.oy, map.exit.x, map.exit.y)) {
          map.exit.reveal = 1.0;
          map.exit.resonance = Math.max(map.exit.resonance, 2.0);
        }
      }

      // Delayed frozen hunter ghost silhouette when player/bolt ping hits hunter
      if (!w.isHunterPing && !w.checkedHunter) {
        const dh = Math.hypot(hunter.x - w.ox, hunter.y - w.oy);
        if (dh <= w.radius && dh <= w.maxDist) {
          w.checkedHunter = true;
          if (hasLineOfSight(map, w.ox, w.oy, hunter.x, hunter.y)) {
            this.ghosts.push({
              x: hunter.x,
              y: hunter.y,
              r: hunter.r,
              life: 1.25,
              maxLife: 1.25,
              color: '#ff2a4b',
            });
          }
        }
      }

      // Hunter Counter-Ping detection: if moving when hit -> spotted!
      if (w.isHunterPing && !w.checkedPlayer) {
        const dp = Math.hypot(player.x - w.ox, player.y - w.oy);
        if (dp <= w.radius && dp <= w.maxDist) {
          w.checkedPlayer = true;
          if (hasLineOfSight(map, w.ox, w.oy, player.x, player.y)) {
            if (playerMoving) {
              this.ghosts.push({
                x: player.x,
                y: player.y,
                r: player.r,
                life: 1.6,
                maxLife: 1.6,
                color: '#5ce1e6',
              });
              onCounterPingHit();
            }
          }
        }
      }

      if (w.radius >= w.maxDist * 1.12) {
        this.waves.splice(wIdx, 1);
      }
    }
  }
}
