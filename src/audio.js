// Procedural ambience: lapping water, rustling leaves, distant birds and a splash. Silent until enabled by a click.
// `on` is the user's wish; `playing` is what the (possibly suspended or interrupted) context actually does.
export class Ambience {
  constructor() {
    this.ctx = null;
    this.on = false;
    this.hidden = false;
    this.onchange = null; // (playing) => void, keeps the HUD button honest
  }

  get playing() {
    return this.on && !this.hidden && this.ctx?.state === 'running';
  }

  // Birds only while actually audible; re-run on every context state change.
  sync() {
    clearInterval(this.birdTimer);
    this.birdTimer = this.playing ? setInterval(() => Math.random() < 0.55 && this.bird(), 1700) : null;
    this.onchange?.(this.playing);
  }

  noiseBuffer(ctx, brown) {
    const len = ctx.sampleRate * 4;
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const d = buf.getChannelData(0);
    let last = 0;
    for (let i = 0; i < len; i++) {
      const w = Math.random() * 2 - 1;
      d[i] = brown ? (last = (last + 0.02 * w) / 1.02) * 3.5 : w;
    }
    return buf;
  }

  loop(buf, filterType, freq, q, gain, lfoRate, lfoDepth) {
    const { ctx } = this;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const f = ctx.createBiquadFilter();
    f.type = filterType;
    f.frequency.value = freq;
    f.Q.value = q;
    const g = ctx.createGain();
    g.gain.value = gain;
    const lfo = ctx.createOscillator();
    lfo.frequency.value = lfoRate;
    const lg = ctx.createGain();
    lg.gain.value = lfoDepth;
    lfo.connect(lg).connect(g.gain);
    src.connect(f).connect(g).connect(this.master);
    src.start();
    lfo.start();
  }

  start() {
    const ctx = (this.ctx = new (window.AudioContext || window.webkitAudioContext)());
    ctx.onstatechange = () => this.sync();
    this.master = ctx.createGain();
    this.master.gain.value = 0;
    this.master.connect(ctx.destination);
    this.white = this.noiseBuffer(ctx, false);
    const brown = this.noiseBuffer(ctx, true);
    this.loop(brown, 'lowpass', 520, 0.7, 0.32, 0.35, 0.16); // water lapping
    this.loop(this.white, 'bandpass', 2600, 0.6, 0.035, 0.12, 0.025); // breeze in leaves
  }

  bird() {
    const { ctx } = this;
    const t0 = ctx.currentTime;
    const notes = 2 + Math.floor(Math.random() * 4);
    const base = 2400 + Math.random() * 1600;
    for (let i = 0; i < notes; i++) {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      const t = t0 + i * (0.11 + Math.random() * 0.06);
      o.frequency.setValueAtTime(base * (1 + Math.random() * 0.2), t);
      o.frequency.exponentialRampToValueAtTime(base * (1.25 + Math.random() * 0.3), t + 0.07);
      g.gain.setValueAtTime(0, t);
      g.gain.linearRampToValueAtTime(0.018, t + 0.015);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.1);
      o.connect(g).connect(this.master);
      o.start(t);
      o.stop(t + 0.12);
    }
  }

  splash() {
    if (!this.playing) return;
    const { ctx } = this;
    const t = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.white;
    const f = ctx.createBiquadFilter();
    f.type = 'bandpass';
    f.Q.value = 0.8;
    f.frequency.setValueAtTime(1800, t);
    f.frequency.exponentialRampToValueAtTime(420, t + 0.9);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.32, t + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 1.1);
    src.connect(f).connect(g).connect(this.master);
    src.start(t, Math.random() * 2);
    src.stop(t + 1.2);
  }

  // Must run inside the click handler (mobile autoplay policy). Resolves to whether sound is really playing.
  async toggle() {
    if (!this.ctx) this.start();
    this.on = !this.on;
    this.master.gain.setTargetAtTime(this.on ? 0.9 : 0, this.ctx.currentTime, this.on ? 0.4 : 0.08);
    if (this.on) {
      await this.ctx.resume().catch(() => {});
      if (this.ctx.state !== 'running') this.on = false;
    } else {
      setTimeout(() => !this.on && this.ctx.suspend(), 350); // after the short fade
    }
    this.sync();
    return this.playing;
  }

  // Page hidden: stop the timer and the audio thread; back again: resume only if the user had it on.
  setHidden(hidden) {
    this.hidden = hidden;
    if (!this.ctx) return;
    if (hidden) this.ctx.suspend().catch(() => {});
    else if (this.on) this.ctx.resume().catch(() => {});
    this.sync();
  }
}
