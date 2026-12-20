(() => {
  const SQ = window.SQ, app = window.SQUASH.app, sim = app.sim;
  const SHOTS = Object.entries(SQ.Keys.codes).filter(([c]) => c.startsWith('Key')).map(([code, v]) => ({ code, shot: v[0], aim: v[1] }));
  const A = makeAgent(SQ, SHOTS);
  const HZ = 240, HIST = 112, SKIP = 12, CUT = 0.1;
  const OVR = Object.assign({}, SQ.STANDARD, SQ.UNAIDED, {
    swing: 'manual', footwork: 'off', autoT: false, autoDive: false, autoLunge: false,
    warmup: false, between: 'quick', highlights: false, letCue: false, timing: false, landing: false, stand: false,
  });

  const probe = new SQ.Sim(Object.assign(SQ.defaultSettings(), OVR));
  probe.startMatch({ who: { kind: 'even', grade: 1 }, length: 'quick', to: 11, first: 'random', warmup: false });
  const NAMES = [], pf = A.frame(probe, 0, [-1e9, -1e9]);
  new A.Seat({ sim: probe, frames: new Array(HIST).fill(pf), owl: 0, ping: 0 }, 0).observe(NAMES);
  sim.applyConfig();

  const S = { on: true, greedy: false, net: null, match: null, log: [], names: NAMES, heads: A.HEADS, intervalAt: 0, stallAt: 0 };
  const ours = () => !!sim.match && sim.match.constructor === SQ.Match && !sim.net && !sim.watching;

  const f32 = (b) => { const s = atob(b), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); };
  const lin = (W, b, x, nOut, nIn) => {
    const y = new Float32Array(nOut);
    for (let o = 0; o < nOut; o++) { let s = b[o]; const r = o * nIn; for (let i = 0; i < nIn; i++) s += W[r + i] * x[i]; y[o] = s; }
    return y;
  };
  const sig = (v) => 1 / (1 + Math.exp(-v));

  S.load = (p) => {
    const w = {};
    for (const k in p.w) w[k] = f32(p.w[k]);
    S.net = { H: p.hidden, d: NAMES.length, sizes: p.sizes, w };
    S.match = null;
    return true;
  };

  function forward(x) {
    const N = S.net, H = N.H, d = N.d, w = N.w;
    const z = new Float32Array(d);
    for (let i = 0; i < d; i++) z[i] = Math.max(-10, Math.min(10, (x[i] - w['norm.mean'][i]) / Math.sqrt(w['norm.var'][i] + 1e-8)));
    const e1 = lin(w['enc.0.weight'], w['enc.0.bias'], z, H, d).map(Math.tanh);
    const e2 = lin(w['enc.2.weight'], w['enc.2.bias'], e1, H, H).map(Math.tanh);
    const gi = lin(w['lstm.weight_ih'], w['lstm.bias_ih'], e2, 4 * H, H), gh = lin(w['lstm.weight_hh'], w['lstm.bias_hh'], S.h, 4 * H, H);
    const h = new Float32Array(H), c = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      const ig = sig(gi[j] + gh[j]), fg = sig(gi[H + j] + gh[H + j]), gg = Math.tanh(gi[2 * H + j] + gh[2 * H + j]), og = sig(gi[3 * H + j] + gh[3 * H + j]);
      c[j] = fg * S.c[j] + ig * gg; h[j] = og * Math.tanh(c[j]);
    }
    S.h = h; S.c = c;
    const lg = lin(w['pi.weight'], w['pi.bias'], h, N.sizes.reduce((a, b) => a + b, 0), H);
    S.logits = lg;
    const act = [];
    let off = 0;
    for (const n of N.sizes) {
      let k = 0;
      if (S.greedy) { for (let j = 1; j < n; j++) if (lg[off + j] > lg[off + k]) k = j; }
      else {
        let m = -Infinity; for (let j = 0; j < n; j++) m = Math.max(m, lg[off + j]);
        const p = []; let t = 0; for (let j = 0; j < n; j++) { p.push(Math.exp(lg[off + j] - m)); t += p[j]; }
        // (as common.py CUT: never an option under 10%; the likeliest, at p = 1 here, always stays)
        const lim = CUT * t; for (let j = 0; j < n; j++) if (p[j] < lim) { t -= p[j]; p[j] = 0; }
        let r = Math.random() * t; while (k < n - 1 && (r -= p[k]) > 0) k++;
      }
      act.push(k); off += n;
    }
    return act;
  }

  function newMatch() {
    S.match = sim.match;
    S.ls = [-1e9, -1e9]; S.ticks = 0;
    S.env = { sim, frames: new Array(HIST).fill(A.frame(sim, 0, S.ls)), owl: 0, ping: 0 };
    S.seat = new A.Seat(S.env, 0);
    S.h = new Float32Array(S.net.H); S.c = new Float32Array(S.net.H);
    S.log.push('AI took over this match (you are the near player, the CPU the far one)');
  }

  function ensureCfg() {
    if (Object.prototype.hasOwnProperty.call(sim.cfg, '__ai')) return;
    sim.cfg = Object.assign(Object.create(sim.cfg), OVR, { __ai: true });
    sim.applyConfig();
  }

  const update = sim.update;
  sim.update = function (dt, input) {
    if (!S.on || !S.net || !ours()) return update.call(this, dt, input);
    ensureCfg();
    if (this.match !== S.match) newMatch();
    const seat = S.seat;
    if (S.ticks % SKIP === 0) seat.setWant(forward(seat.observe()), S.ticks);
    seat.fingers(S.ticks); seat.readInput();
    const r = update.call(this, dt, seat.input);
    S.ticks++;
    for (const e of this.out) {
      if (e.type === 'strike' && !e.dead && (e.who === 0 || e.who === 1)) { S.ls[e.who] = S.ticks; if (e.who === 1) seat.oppStrikeAt = S.ticks; }
      else if (e.type === 'matchover') {
        const m = this.match;
        S.log.push(`match over: AI ${m.games[0]}-${m.games[1]} games, last game ${m.points[0]}-${m.points[1]}, ${seat.strikes} AI strikes, ${(seat.events / (S.ticks / HZ)).toFixed(1)} keys/s`);
      }
    }
    S.env.frames.unshift(A.frame(this, S.ticks, S.ls)); S.env.frames.length = HIST;
    return r;
  };

  setInterval(() => {
    if (!S.on || !S.net || !ours()) return;
    const m = sim.match, now = performance.now();
    if (m.state === 'interval') {
      if (!S.intervalAt) S.intervalAt = now + 1000 + Math.random() * 2000;
      else if (now >= S.intervalAt) { S.intervalAt = 0; if (app.ui.open && app.ui.top === 'interval') app.ui.close(); m.nextGame(); }
    } else S.intervalAt = 0;
    if (m.state === 'decision' || m.state === 'review' || m.state === 'asked') {
      if (!S.stallAt) S.stallAt = now + 12000;
      else if (now >= S.stallAt) { S.stallAt = 0; m.accept(); }
    } else S.stallAt = 0;
  }, 250);

  S.forward = forward;
  window.__sqAI = S;
})();
