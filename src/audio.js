export class AudioEngine {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.noise = null;
    this.pink = null;
    this.enabled = true;
  }

  unlock() {
    if (!this.enabled) return null;
    try {
      if (!this.ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return null;
        this.ctx = new AC();

        const comp = this.ctx.createDynamicsCompressor();
        comp.threshold.value = -16;
        comp.knee.value = 18;
        comp.ratio.value = 6;
        comp.attack.value = 0.003;
        comp.release.value = 0.14;

        this.master = this.ctx.createGain();
        this.master.gain.value = 0.85;
        this.master.connect(comp);
        comp.connect(this.ctx.destination);

        const len = this.ctx.sampleRate;
        this.noise = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
        const nw = this.noise.getChannelData(0);
        for (let i = 0; i < len; i++) nw[i] = Math.random() * 2 - 1;

        this.pink = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
        const np = this.pink.getChannelData(0);
        let b0 = 0, b1 = 0, b2 = 0;
        for (let i = 0; i < len; i++) {
          const w = Math.random() * 2 - 1;
          b0 = 0.997 * b0 + w * 0.029;
          b1 = 0.985 * b1 + w * 0.032;
          b2 = 0.950 * b2 + w * 0.048;
          np[i] = (b0 + b1 + b2 + w * 0.18) * 2.1;
        }
      }
      if (this.ctx.state === 'suspended') this.ctx.resume();
      return this.ctx;
    } catch {
      return null;
    }
  }

  _pan(fromX, toX) {
    return Math.max(-0.94, Math.min(0.94, (toX - fromX) / 140));
  }

  _connectSpatial(node, pan, cutoffHz) {
    const flt = this.ctx.createBiquadFilter();
    flt.type = 'lowpass';
    flt.frequency.value = cutoffHz;
    node.connect(flt);

    if (this.ctx.createStereoPanner) {
      const p = this.ctx.createStereoPanner();
      p.pan.value = pan;
      flt.connect(p);
      p.connect(this.master);
    } else {
      flt.connect(this.master);
    }
  }

  _noiseBurst(buf, t, dur, filterType, fStart, fEnd, q, vol, pan = 0, occCutoff = 6000) {
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    const flt = this.ctx.createBiquadFilter();
    flt.type = filterType;
    flt.Q.value = q;
    flt.frequency.setValueAtTime(fStart, t);
    if (fEnd) flt.frequency.exponentialRampToValueAtTime(Math.max(40, fEnd), t + dur);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(vol, t + 0.004);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.connect(flt);
    flt.connect(g);
    this._connectSpatial(g, pan, occCutoff);
    src.start(t, Math.random() * 0.45, dur + 0.02);
  }

  _subTone(t, dur, f1, f2, vol, pan = 0, occCutoff = 6000, type = 'sine') {
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(f1, t);
    if (f2) osc.frequency.exponentialRampToValueAtTime(Math.max(24, f2), t + dur);
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    osc.connect(g);
    this._connectSpatial(g, pan, occCutoff);
    osc.start(t);
    osc.stop(t + dur + 0.02);
  }

  playerStep(surface, running) {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    if (surface === 3) {
      // Moss/carpet: almost silent soft brush
      this._noiseBurst(this.pink, t, 0.05, 'lowpass', running ? 320 : 210, 110, 0.8, running ? 0.09 : 0.035);
    } else if (surface === 2) {
      // Broken glass: unmistakable sharp crunch even sneaking!
      this._noiseBurst(this.noise, t, 0.06, 'highpass', 3600, 1800, 2.2, running ? 0.42 : 0.25);
      this._noiseBurst(this.noise, t + 0.032, 0.045, 'bandpass', 5200, 2900, 4.0, running ? 0.28 : 0.16);
      this._noiseBurst(this.pink, t, 0.05, 'lowpass', 720, 180, 0.9, 0.18);
    } else {
      // Concrete footstep
      this._noiseBurst(this.pink, t, 0.055, 'lowpass', running ? 760 : 420, 140, 0.9, running ? 0.26 : 0.085);
      if (running) this._subTone(t, 0.05, 110, 42, 0.18);
    }
  }

  pingClap() {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    this._noiseBurst(this.noise, t, 0.028, 'bandpass', 2100, 900, 1.4, 0.52);
    this._noiseBurst(this.pink, t + 0.03, 0.22, 'lowpass', 950, 190, 0.8, 0.28);
    this._subTone(t, 0.09, 138, 42, 0.28);
  }

  boltThrow() {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    this._noiseBurst(this.noise, t, 0.08, 'bandpass', 820, 1900, 2.2, 0.18);
  }

  boltClang(playerX, portalX, los, bfsTiles) {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    const pan = this._pan(playerX, portalX);
    const cutoff = los ? 5500 : 850;
    const atten = Math.max(0.18, 1 - bfsTiles / 26);
    this._noiseBurst(this.noise, t, 0.08, 'bandpass', 3300, 2400, 9.0, 0.45 * atten, pan, cutoff);
    this._noiseBurst(this.noise, t + 0.095, 0.055, 'bandpass', 3850, 2900, 10.0, 0.28 * atten, pan, cutoff);
    this._subTone(t, 0.05, 190, 72, 0.2 * atten, pan, cutoff);
  }

  boltPickup() {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    this._noiseBurst(this.noise, t, 0.025, 'bandpass', 2800, 1400, 3.5, 0.22);
    this._subTone(t, 0.04, 240, 140, 0.14);
  }

  // Portal-panned + LOS-occluded hunter step!
  hunterStep(playerX, portalInfo, chasing) {
    const ac = this.unlock();
    if (!ac) return;
    const { bfsTiles, portalX, los } = portalInfo;
    if (bfsTiles > 16) return;
    const prox = Math.max(0.08, 1 - bfsTiles / 16);
    const t = ac.currentTime;
    const pan = this._pan(playerX, portalX);
    // Huge horror shift: muffled 380Hz behind concrete → razor sharp 4400Hz in direct LOS!
    const cutoff = los ? 4400 : 380 + prox * 200;
    const vol = prox * (chasing ? 0.56 : 0.42);
    this._noiseBurst(this.pink, t, 0.13, 'bandpass', chasing ? 680 : 420, 160, 1.8, vol, pan, cutoff);
    this._subTone(t, 0.16, chasing ? 84 : 68, 26, prox * 0.58, pan, cutoff);
    if (los && prox > 0.35) {
      // Dry claw/metal scrape when it actually enters your corridor
      this._noiseBurst(this.noise, t + 0.02, 0.09, 'highpass', 2400, 1100, 3.0, prox * 0.22, pan, 4800);
    }
  }

  // Hunter counter-ping click during Search
  hunterPing(playerX, portalInfo) {
    const ac = this.unlock();
    if (!ac) return;
    const { bfsTiles, portalX, los } = portalInfo;
    if (bfsTiles > 20) return;
    const prox = Math.max(0.15, 1 - bfsTiles / 20);
    const t = ac.currentTime;
    const pan = this._pan(playerX, portalX);
    const cutoff = los ? 5000 : 620;
    this._subTone(t, 0.26, 220, 74, 0.36 * prox, pan, cutoff, 'triangle');
    this._noiseBurst(this.noise, t, 0.055, 'bandpass', 1800, 620, 4.5, 0.38 * prox, pan, cutoff);
  }

  // Anti-oneshot 0.38s windup screech right before lethal lunge!
  hunterWindup(playerX, portalX) {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    const pan = this._pan(playerX, portalX);
    this._noiseBurst(this.noise, t, 0.32, 'bandpass', 920, 2900, 4.2, 0.52, pan, 5500);
    this._subTone(t, 0.32, 120, 210, 0.35, pan, 5500, 'sawtooth');
  }

  heartbeat(intensity) {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    this._subTone(t, 0.14, 62, 30, 0.44 * intensity, 0, 260);
    this._subTone(t + 0.18, 0.12, 52, 26, 0.28 * intensity, 0, 240);
  }

  switchTick(progress) {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    this._noiseBurst(this.noise, t, 0.025, 'bandpass', 1200 + progress * 1400, 600, 3.0, 0.22);
    this._subTone(t, 0.06, 90 + progress * 90, 60, 0.14);
  }

  switchDone() {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    this._noiseBurst(this.noise, t, 0.05, 'bandpass', 2400, 800, 2.2, 0.55);
    this._subTone(t, 0.32, 140, 44, 0.48);
  }

  doorOpen() {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    this._noiseBurst(this.pink, t, 0.45, 'lowpass', 620, 140, 1.4, 0.42);
    this._subTone(t, 0.38, 92, 36, 0.36);
  }

  // Low irritated growl when hunter catches onto your bolt decoys!
  hunterAnnoyed(playerX, portalInfo) {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    const pan = this._pan(playerX, portalInfo.portalX);
    const cutoff = portalInfo.los ? 2800 : 650;
    this._subTone(t, 0.45, 92, 48, 0.55, pan, cutoff, 'sawtooth');
    this._noiseBurst(this.pink, t, 0.4, 'bandpass', 520, 210, 2.4, 0.44, pan, cutoff);
  }

  cocoonCharge(playerX, portalX) {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    const pan = this._pan(playerX, portalX);
    this._noiseBurst(this.noise, t, 0.55, 'bandpass', 900, 3200, 4.5, 0.34, pan, 5000);
    this._subTone(t, 0.55, 160, 440, 0.2, pan, 4500, 'triangle');
  }

  cocoonBoom() {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    // Deafening short shriek + white noise jammer wash
    this._noiseBurst(this.noise, t, 0.9, 'bandpass', 2400, 620, 1.8, 0.52, 0, 5200);
    this._noiseBurst(this.pink, t, 1.4, 'lowpass', 1100, 240, 0.9, 0.35, 0, 3000);
    this._subTone(t, 0.45, 140, 38, 0.5, 0, 800);
  }

  sirenPulse() {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    this._subTone(t, 0.32, 180, 125, 0.22, 0, 1100, 'triangle');
    this._noiseBurst(this.pink, t, 0.22, 'bandpass', 480, 300, 1.6, 0.14, 0, 1200);
  }

  // Eerie jaw/mandible click when hunter freezes for Listening stance!
  hunterListenClick(playerX, portalInfo) {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    const pan = this._pan(playerX, portalInfo.portalX);
    const cutoff = portalInfo.los ? 4200 : 950;
    const atten = Math.max(0.22, 1 - portalInfo.bfsTiles / 22);
    this._noiseBurst(this.noise, t, 0.02, 'bandpass', 2400, 900, 5.5, 0.48 * atten, pan, cutoff);
    this._noiseBurst(this.noise, t + 0.09, 0.018, 'bandpass', 1800, 750, 6.0, 0.35 * atten, pan, cutoff);
    this._subTone(t, 0.12, 82, 34, 0.26 * atten, pan, cutoff);
  }

  // Low calculating growl/click telegraph when AI Hunter locks a graph cut-off!
  hunterCutoff(playerX, portalInfo) {
    const ac = this.unlock();
    if (!ac) return;
    const t = ac.currentTime;
    const pan = this._pan(playerX, portalInfo.portalX);
    const cutoff = portalInfo.los ? 2200 : 620;
    const atten = Math.max(0.18, 1 - portalInfo.bfsTiles / 24);
    this._subTone(t, 0.22, 108, 52, 0.32 * atten, pan, cutoff, 'triangle');
    this._noiseBurst(this.pink, t + 0.03, 0.18, 'bandpass', 480, 190, 2.8, 0.22 * atten, pan, cutoff);
  }
}
