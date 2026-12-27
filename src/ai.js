import { findNextStep, getPortalInfo, moveCircle } from './map.js';

export class HunterAI {
  constructor(map) {
    this.map = map;
    this.x = map.hunterStart.x;
    this.y = map.hunterStart.y;
    this.r = 12;
    this.state = 'patrol'; // 'patrol' | 'listen' | 'investigate' | 'search' | 'windup' | 'recover' | 'chase' | 'pause'
    this.activeNode = null;
    this.targetX = this.x;
    this.targetY = this.y;
    this.searchTimer = 0;
    this.windupTimer = 0;
    this.recoverTimer = 0;  // 0.7s miss-recovery after dodged lunge!
    this.pauseTimer = 0;
    this.listenTimer = 0;
    this.initialGrace = 9.0; // Never immediately patrols into player spawn corner!
    this.prevDirX = 0;
    this.prevDirY = 0;
    this.straightTime = 0;   // Builds up straight-line chase ramp (up to 186!)
    this.turnSlipTimer = 0;  // 0.25s inertia slowdown on every 90° corner!
    this.nextListenCd = 8.5 + Math.random() * 4.5;
    this.counterPingCd = 1.4;
    this.stepTimer = 0.4;
    this.lastPortal = { bfsTiles: 99, portalX: this.x, portalY: this.y, los: false };
    this.lungeDirX = 0;
    this.lungeDirY = 0;

    // Anti-cheese adaptation (with fair decay!)
    this.falseAlarms = 0;
    this.falseAlarmDecay = 35;
    this.boltOverrideTimer = 0; // Prevents quiet footsteps from canceling a clutch decoy bolt!
    this.investigatingBolt = false;
    this.frenzy = false;
    this.alarms = 0;
    this.boltsFooled = 0;

    this._pickHeatNode(0);
  }

  // Heat-map patrol: prefers least-recently-visited nodes + random jitter!
  // During initialGrace, avoids targeting right on playerStart (fixes 4.7s/9.2s unfair deaths!)
  _pickHeatNode(now) {
    const nodes = this.map.patrolNodes;
    if (!nodes || nodes.length === 0) return;
    let best = nodes[0];
    let bestScore = -1e9;
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      if (n === this.activeNode && nodes.length > 1) continue;
      if (this.initialGrace > 0) {
        const dpStart = Math.hypot(n.x - this.map.playerStart.x, n.y - this.map.playerStart.y);
        if (dpStart < 300) continue; // Keep away from spawn corner at the start!
      }
      const age = now - n.lastVisited;
      const dist = Math.hypot(n.x - this.x, n.y - this.y) / 140;
      const score = age + Math.random() * 14 - dist * 1.4;
      if (score > bestScore) {
        bestScore = score;
        best = n;
      }
    }
    this.activeNode = best;
    this.targetX = best.x;
    this.targetY = best.y;
  }

  hear(x, y, hearTiles, forceChase = false) {
    // Never let footsteps cancel windup OR miss-recovery stun (0.85s clean break!)
    if (this.state === 'windup' || this.state === 'recover') return;
    // During clutch boltOverride (1.6s), even fleeing steps won't cancel the decoy —
    // only a loud ping/switch/cocoon (>= 15 tiles) or forced contact overrides!
    if (this.boltOverrideTimer > 0 && !forceChase && hearTiles < 15) return;

    // Listening stance boosts hearing radius by +40%!
    const boosted = this.state === 'listen' ? hearTiles * 1.4 : hearTiles;
    const info = getPortalInfo(this.map, this.x, this.y, x, y);
    if (forceChase || (info.bfsTiles >= 0 && info.bfsTiles <= boosted)) {
      this.targetX = x;
      this.targetY = y;
      this.investigatingBolt = false;
      this.boltOverrideTimer = 0;
      this.state = forceChase ? 'chase' : 'investigate';
      if (forceChase) this.falseAlarms = 0; // Real contact resets bolt paranoia
      this.searchTimer = 2.8;
      this.counterPingCd = Math.min(this.counterPingCd, 1.3);
    }
  }

  // Intentional cocoon explosion lures even if falseAlarms >= 2!
  hearCocoonBlast(x, y) {
    this.targetX = x;
    this.targetY = y;
    this.investigatingBolt = false;
    if (this.state !== 'windup') this.state = 'investigate';
    this.searchTimer = 3.2;
  }

  hearBolt(hitX, hitY, throwX, throwY, player, audio, sonar) {
    if (this.frenzy) return 'ignored';
    const info = getPortalInfo(this.map, this.x, this.y, hitX, hitY);
    if (info.bfsTiles < 0 || info.bfsTiles > 24) return 'far';

    if (this.falseAlarms >= 2) {
      this.state = 'pause';
      this.pauseTimer = 0.5;
      this.targetX = throwX;
      this.targetY = throwY;
      this.investigatingBolt = false;
      audio.hunterAnnoyed(player.x, this.lastPortal);
      sonar.emit(this.map, this.x, this.y, {
        rays: 52, maxDist: 165, speed: 380,
        r: 255, g: 80, b: 30, strength: 0.9,
      });
      return 'adapted';
    }

    this.targetX = hitX;
    this.targetY = hitY;
    this.investigatingBolt = true;
    this.boltOverrideTimer = 1.5; // Clutch pull off your tail!
    this.falseAlarmDecay = 35;
    this.boltsFooled++;
    if (this.state !== 'windup') this.state = 'investigate';
    this.searchTimer = 2.6;
    return this.falseAlarms === 1 ? 'ping_trap' : 'fooled';
  }

  update(dt, player, audio, sonar, now, onKillPlayer) {
    this.lastPortal = getPortalInfo(this.map, player.x, player.y, this.x, this.y);

    const distP = Math.hypot(this.x - player.x, this.y - player.y);
    const losP = this.lastPortal.los;
    const frenzyMul = this.frenzy ? 1.15 : 1.0;

    // Decay grace, bolt override, corner slip & false-alarm paranoia
    if (this.initialGrace > 0) this.initialGrace = Math.max(0, this.initialGrace - dt);
    if (this.turnSlipTimer > 0) this.turnSlipTimer = Math.max(0, this.turnSlipTimer - dt);
    if (this.boltOverrideTimer > 0) this.boltOverrideTimer = Math.max(0, this.boltOverrideTimer - dt);
    if (this.falseAlarms > 0) {
      this.falseAlarmDecay -= dt;
      if (this.falseAlarmDecay <= 0) {
        this.falseAlarms = Math.max(0, this.falseAlarms - 1);
        this.falseAlarmDecay = 35;
      }
    }

    // Close-quarters breathing/contact detection (ignored during miss-recovery!)
    if (this.state !== 'windup' && this.state !== 'recover' && distP < 52 && losP) {
      this.state = 'windup';
      this.windupTimer = 0.38;
      this.falseAlarms = 0;
      this.straightTime = 0;
      this.alarms++;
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
        // Dodged around corner! Full unbreakable 0.85s recovery window to drop silent & escape!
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
        this.searchTimer = 2.0;
        this.counterPingCd = 1.45; // Gives fair stealth window before counter-ping!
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

    // Listening stance («Прослушка»): stops dead silent, +40% hearing radius!
    if (this.state === 'listen') {
      this.listenTimer -= dt;
      if (this.listenTimer <= 0) {
        this.state = 'patrol';
        this.nextListenCd = 9.0 + Math.random() * 4.5;
      }
      return;
    }

    let speed = this.map.hunterSpeed.patrol * frenzyMul;
    if (this.state === 'patrol') {
      if (this.frenzy) {
        this.targetX = this.map.exit.x;
        this.targetY = this.map.exit.y;
        speed = this.map.hunterSpeed.investigate * frenzyMul;
      } else {
        // Random listening pause every 9-13s prevents lazily tailing right behind it!
        this.nextListenCd -= dt;
        if (this.nextListenCd <= 0) {
          this.state = 'listen';
          this.listenTimer = 1.35;
          audio.hunterListenClick(player.x, this.lastPortal);
          sonar.emit(this.map, this.x, this.y, {
            rays: 42, maxDist: 130, speed: 240,
            r: 255, g: 42, b: 75, strength: 0.45, bounce: false,
          });
          return;
        }

        if (this.activeNode && Math.hypot(this.x - this.activeNode.x, this.y - this.activeNode.y) < 20) {
          this.activeNode.lastVisited = now;
          this._pickHeatNode(now);
        }
      }
    } else if (this.state === 'investigate') {
      speed = this.map.hunterSpeed.investigate * frenzyMul;
      if (Math.hypot(this.x - this.targetX, this.y - this.targetY) < 22) {
        const wasBolt = this.investigatingBolt;
        this.investigatingBolt = false;
        this.state = 'search';
        this.searchTimer = 2.6;
        if (wasBolt) {
          this.falseAlarms++;
          this.counterPingCd = this.falseAlarms >= 1 ? 0.1 : 0.8;
        } else {
          this.counterPingCd = 0.65;
        }
      }
    } else if (this.state === 'search') {
      speed = 0;
      this.searchTimer -= dt;
      if (this.map.counterPing || this.falseAlarms >= 1) {
        this.counterPingCd -= dt;
        if (this.counterPingCd <= 0) {
          this.counterPingCd = 1.85;
          audio.hunterPing(player.x, this.lastPortal);
          sonar.emit(this.map, this.x, this.y, {
            rays: 96, maxDist: 280, speed: 340,
            r: 255, g: 42, b: 75, strength: 0.9,
            isHunterPing: true,
          });
        }
      }
      if (this.searchTimer <= 0) {
        this.state = 'patrol';
        this._pickHeatNode(now);
      }
    } else if (this.state === 'chase') {
      speed = this.map.hunterSpeed.chase * frenzyMul;
      // TRULY blind! Only updates target when within breathing range (< 48px) or via hear() sounds!
      if (losP && distP < 48) {
        this.targetX = player.x;
        this.targetY = player.y;
      } else if (Math.hypot(this.x - this.targetX, this.y - this.targetY) < 18) {
        this.state = 'search';
        this.searchTimer = 2.4;
        this.counterPingCd = 0.5;
      }
    }

    if (speed > 0) {
      const next = findNextStep(this.map, this.x, this.y, this.targetX, this.targetY);
      const dx = next.x - this.x;
      const dy = next.y - this.y;
      const l = Math.hypot(dx, dy) || 1;
      const ndx = dx / l;
      const ndy = dy / l;

      // Detect sharp ~90° corner turn -> 0.25s inertia slip!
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

      // Straight-line ramp during chase (base ~153 -> up to 186 on straightaways, slips to 62% on corners!)
      let effSpeed = speed;
      if (this.state === 'chase') {
        effSpeed += this.straightTime * 13.5; // +32 max after 2.4s straightaway!
      }
      if (this.turnSlipTimer > 0) {
        effSpeed *= 0.62;
      }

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
