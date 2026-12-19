import readline from 'node:readline';
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
console.log = console.info = console.warn = console.error = console.debug = () => {};
const { load, rules } = await import('./game.mjs');

const HZ = 240, DT = 1 / HZ;
const { SQ, shots: SHOTS } = load();
const C = SQ.Physics.COURT;
const ARROWS = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'];
const ARROW_AIM = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
const KEYS = [...ARROWS, ...SHOTS.map((s) => s.code), 'ShiftLeft', 'Space', 'KeyF'];
const NK = KEYS.length, K_SHOT = 4, K_SHIFT = 4 + SHOTS.length, K_SPACE = K_SHIFT + 1, K_LET = K_SHIFT + 2;
const HEADS = [3, 3, SHOTS.length + 1, 2, 2, 2];
const STATES = ['ready', 'rally', 'dying', 'pause', 'asked', 'decision', 'review', 'interval', 'over'];
const PHASES = ['prep', 'forward', 'follow'];
const HOLDS = ['ready', 'toss'];
const AIM_GRACE = 0.13, DOUBLE_TAP = 0.4;
const RW = { point: 1, win: 2, strike: 0.05, key: 0.0005, hold: 0.002 };

const rnd = (a, b) => a + Math.random() * (b - a);
const irnd = (a, b) => Math.floor(rnd(a, b + 1));
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

const human = () => ({
  see: irnd(32, 46),
  seeJit: rnd(1.5, 3.5),
  motor: irnd(10, 22),
  jitter: rnd(2, 6),
  hold: irnd(14, 22),
  repress: irnd(18, 28),
  rate: rnd(7, 11) / HZ,
  burst: 4,
  noise: rnd(0.02, 0.06),
});

function frame(sim) {
  const b = sim.ball, f = [];
  if (b) f.push(1, b.x, b.y, b.z); else f.push(0, 0, 0, 0);
  for (const p of sim.players) {
    const sw = p.swing;
    f.push(p.x, p.z, p.yaw, p.crouch, sw ? PHASES.indexOf(sw.phase) + 1 : 0, sw ? sw.side || 0 : 0, p.lunge && !p.lunge.back ? 1 : 0, p.dive ? 1 : 0);
  }
  const m = sim.match, r = sim.rally, h = sim.hold;
  f.push(STATES.indexOf(m.state), r ? 1 : 0, r ? r.by : -1, r ? r.bounces : 0, r && r.isServe ? 1 : 0, r && r.over ? 1 : 0,
    h ? HOLDS.indexOf(h.state) : -1, h ? h.who : -1, m.points[0], m.points[1], m.games[0], m.games[1], m.server, m.to);
  return f;
}
const FB = 4, FP = 8, FM = FB + 2 * FP;

class Env {
  constructor(opp, autoLunge) { this.opp = opp; this.autoLunge = autoLunge; this.reset(); }

  pickOpp() {
    const o = this.opp, lo = o.grade[0], hi = o.grade[1];
    const pool = SQ.RIVALS.filter((r) => r.grade >= lo && r.grade <= hi);
    if (pool.length && Math.random() < o.rivals) { const r = pool[irnd(0, pool.length - 1)]; return { opts: { rival: r.id }, grade: r.grade, name: r.id }; }
    const g = rnd(lo, hi);
    return { opts: { who: { kind: 'even', grade: g } }, grade: g, name: 'g' + g.toFixed(1) };
  }

  reset() {
    const pick = this.pickOpp();
    this.sim = new SQ.Sim(rules(SQ, this.autoLunge));
    const to = [7, 9, 11, 11][irnd(0, 3)];
    this.sim.startMatch(Object.assign({ length: 'quick', to, first: 'random', warmup: false }, pick.opts));
    this.oppInfo = pick;
    this.h = human();
    this.input = { mx: 0, mz: 0, ax: 0, az: 0, hx: 0, hz: 0, aimTo: null, both: true, variant: false };
    this.keys = new Uint8Array(NK); this.want = new Uint8Array(NK);
    this.readyAt = new Float64Array(NK); this.wantAt = new Float64Array(NK); this.downAt = new Float64Array(NK).fill(-1e9);
    this.arrowAt = new Float64Array(4).fill(-1e9); this.arrowAim = new Uint8Array(4);
    this.shotAt = -1e9; this.tappedAt = -1e9;
    this.bucket = this.h.burst;
    this.steps = 0; this.max = 30 * 60 * HZ;
    this.events = 0; this.strikes = [0, 0]; this.labels = {}; this.timed = [];
    this.oppStrikeAt = null; this.react = [];
    this.holdT = 0; this.stall = 0; this.intervalAt = null;
    this.frames = [frame(this.sim)];
    while (this.frames.length < 64) this.frames.push(this.frames[0]);
  }

  tick() { return this.steps; }

  shotsDown() { let n = 0; for (let k = K_SHOT; k < K_SHIFT; k++) n += this.keys[k]; return n; }

  readInput() {
    const k = this.keys, inp = this.input, aimNow = (i) => k[i] && this.arrowAim[i];
    const run = (i) => k[i] && !this.arrowAim[i];
    const side = (f) => clamp(f(1) - f(0), -1, 1), fwd = (f) => clamp(f(2) - f(3), -1, 1);
    inp.mx = side(run); inp.mz = -fwd(run);
    inp.ax = side(aimNow); inp.az = -fwd(aimNow);
    inp.hx = 0; inp.hz = 0;
    if (this.shotsDown()) {
      for (let i = 0; i < 4; i++) if (aimNow(i)) { inp.hx += ARROW_AIM[ARROWS[i]][0]; inp.hz -= ARROW_AIM[ARROWS[i]][1]; }
      inp.hx = clamp(inp.hx, -1, 1); inp.hz = clamp(inp.hz, -1, 1);
    }
    inp.variant = !!k[K_SHIFT];
  }

  press(k) {
    const sim = this.sim, t = sim.time;
    if (k < 4) {
      const aim = this.shotsDown() > 0;
      this.arrowAt[k] = t; this.arrowAim[k] = aim ? 1 : 0;
      if (aim) sim.holdPress(0, ...ARROW_AIM[ARROWS[k]]);
    } else if (k < K_SHIFT) {
      if (!this.shotsDown()) { this.shotAt = t; for (let i = 0; i < 4; i++) if (this.keys[i]) this.arrowAim[i] = this.arrowAt[i] >= t - AIM_GRACE ? 1 : 0; }
      this.keys[k] = 1;
      const s = SHOTS[k - K_SHOT];
      sim.shot(s.code, s.shot, s.aim);
    } else if (k === K_SPACE) {
      this.keys[k] = 1;
      if (!this.shotsDown() && sim.bounceBall(0)) { this.tappedAt = -1e9; return; }
      this.readInput();
      const twice = t - this.tappedAt < DOUBLE_TAP;
      this.tappedAt = twice ? -1e9 : t;
      sim.stretchKey(0, this.input.mx, this.input.mz, twice);
    } else if (k === K_LET) {
      const m = sim.match;
      if (m && (m.state === 'rally' || m.state === 'dying')) m.appeal(0);
    }
  }

  releaseOk(k) {
    if (k < K_SHOT || k >= K_SHIFT) return true;
    const h = this.sim.hold;
    return !(h && h.who === 0 && h.state === 'toss' && this.sim.time < (h.tossAt + h.tc) / 2);
  }

  release(k) {
    if (k >= K_SHOT && k < K_SHIFT) { this.keys[k] = 0; this.sim.release(KEYS[k], !!this.keys[K_SHIFT], 0, false); }
  }

  fingers() {
    const { keys, want, h, steps } = this;
    this.bucket = Math.min(h.burst, this.bucket + h.rate);
    for (let k = 0; k < NK; k++) {
      if (keys[k] === want[k] || steps < this.readyAt[k] || this.bucket < 1) continue;
      if (keys[k] && (steps - this.downAt[k] < h.hold || !this.releaseOk(k))) continue;
      if (!keys[k] && steps - this.downAt[k] < h.repress) continue;
      this.bucket -= 1; this.events++;
      if (want[k]) {
        this.downAt[k] = steps; keys[k] = 1; this.press(k);
        if (k < 4 && this.oppStrikeAt !== null && this.wantAt[k] >= this.oppStrikeAt) { this.react.push((steps - this.oppStrikeAt) / HZ * 1000); this.oppStrikeAt = null; }
      } else { keys[k] = 0; this.release(k); }
    }
  }

  setWant(a) {
    const w = this.want, ax = a[0] - 1, az = a[1] - 1;
    const next = new Uint8Array(NK);
    next[0] = ax < 0; next[1] = ax > 0; next[2] = az < 0; next[3] = az > 0;
    if (a[2] > 0) next[K_SHOT + a[2] - 1] = 1;
    next[K_SHIFT] = a[3]; next[K_SPACE] = a[4]; next[K_LET] = a[5];
    for (let k = 0; k < NK; k++) {
      if (next[k] !== w[k]) { w[k] = next[k]; this.wantAt[k] = this.steps; this.readyAt[k] = this.steps + Math.max(4, this.h.motor + gauss() * this.h.jitter); }
    }
  }

  referee() {
    const m = this.sim.match;
    if (m.state === 'interval') {
      if (this.intervalAt === null) this.intervalAt = this.steps + irnd(HZ, 3 * HZ);
      else if (this.steps >= this.intervalAt) { this.intervalAt = null; m.nextGame(); }
    }
    if (m.state === 'decision' || m.state === 'review' || m.state === 'asked') {
      if ((this.stall += 1) > 12 * HZ) { this.stall = 0; m.accept(); }
    } else this.stall = 0;
  }

  observe() {
    const d = clamp(this.h.see + Math.round(gauss() * this.h.seeJit), 0, this.frames.length - 13);
    const F = this.frames[d], P = this.frames[d + 12], nz = this.h.noise, o = [];
    const v = (i, s) => (F[i] - P[i]) * (HZ / 12) * s;
    const bn = () => nz * gauss();
    if (F[0] && P[0]) {
      o.push(1, (F[1] + bn()) / C.hw, (F[2] + bn()) / 2, (F[3] + bn()) / C.length);
      const vx = v(1, 1), vy = v(2, 1), vz = v(3, 1), sane = Math.hypot(vx, vy, vz) < 80;
      o.push(sane ? vx / 15 + bn() : 0, sane ? vy / 15 + bn() : 0, sane ? vz / 15 + bn() : 0);
    } else o.push(F[0], F[1] / C.hw, F[2] / 2, F[3] / C.length, 0, 0, 0);
    for (let p = 0; p < 2; p++) {
      const b = FB + p * FP, n = p ? nz : 0;
      const vx = v(b, 1), vz = v(b + 1, 1), sane = Math.hypot(vx, vz) < 20;
      o.push((F[b] + n * gauss()) / C.hw, (F[b + 1] + n * gauss()) / C.length, sane ? vx / 5 : 0, sane ? vz / 5 : 0,
        Math.sin(F[b + 2]), Math.cos(F[b + 2]), F[b + 3]);
      for (let k = 0; k <= 3; k++) o.push(F[b + 4] === k ? 1 : 0);
      o.push(F[b + 5], F[b + 6], F[b + 7]);
    }
    o.push((F[FB] - F[FB + FP]) / C.hw, (F[FB + 1] - F[FB + FP + 1]) / C.length);
    let i = FM;
    const st = F[i++]; for (let k = -1; k < STATES.length; k++) o.push(st === k ? 1 : 0);
    o.push(F[i++], F[i] === 0 ? 1 : 0, F[i++] === 1 ? 1 : 0, Math.min(3, F[i++]) / 3, F[i++], F[i++]);
    const hs = F[i++], hw = F[i++];
    o.push(hs === 0 ? 1 : 0, hs === 1 ? 1 : 0, hw === 0 ? 1 : 0, hw === 1 ? 1 : 0);
    const p0 = F[i++], p1 = F[i++], g0 = F[i++], g1 = F[i++], srv = F[i++], to = F[i++];
    o.push(p0 / to, p1 / to, (p0 - p1) / to, p0 >= to - 1 ? 1 : 0, p1 >= to - 1 ? 1 : 0, g0, g1, srv === 0 ? 1 : 0);
    const me = this.sim.players[0], a = me.arm;
    o.push(me.stamina ?? 1, me.cap ?? 1, a ? 1 : 0, a && a.held ? 1 : 0, a ? Math.min(1.5, this.sim.time - (a.c0 || a.t0)) : 0, me.recover > 0 ? 1 : 0,
      clamp((this.sim.time - this.shotAt) / 2, 0, 1));
    for (let k = 0; k < NK; k++) o.push(this.keys[k]);
    for (let k = 0; k < 4; k++) o.push(this.keys[k] && this.arrowAim[k] ? 1 : 0);
    return o;
  }

  step(a, skip) {
    const sim = this.sim, m = sim.match, ev0 = this.events;
    let r = 0, over = false;
    this.setWant(a);
    for (let j = 0; j < skip; j++) {
      this.fingers();
      this.readInput();
      sim.update(DT, this.input);
      this.referee();
      this.steps++;
      for (const e of sim.out) {
        if (e.type === 'point') r += e.winner === 0 ? RW.point : -RW.point;
        else if (e.type === 'strike' && !e.dead) {
          this.strikes[e.who] = (this.strikes[e.who] || 0) + 1;
          if (e.who === 0) { r += RW.strike; if (e.label) this.labels[e.label] = (this.labels[e.label] || 0) + 1; }
          else if (e.who === 1) this.oppStrikeAt = this.steps;
        } else if (e.type === 'matchover') over = true;
      }
      sim.out.length = 0;
      const h = sim.hold;
      if (h && h.who === 0 && h.state === 'ready') { if ((this.holdT += DT) > 4) r -= RW.hold; } else this.holdT = 0;
      this.frames.unshift(frame(sim)); this.frames.length = 64;
      if (over || m.state === 'over') { over = true; break; }
    }
    r -= RW.key * (this.events - ev0);
    const trunc = !over && this.steps > this.max;
    let info = null;
    if (over || trunc) {
      const win = m.winner === 0 ? 1 : m.winner === 1 ? -1 : Math.sign(m.points[0] - m.points[1]);
      if (over) r += RW.win * win;
      info = { win, score: [m.points[0], m.points[1]], to: m.to, grade: this.oppInfo.grade, opp: this.oppInfo.name, ticks: this.steps, events: this.events,
        strikes: this.strikes, labels: this.labels, react: this.react, trunc, h: this.h };
      if (trunc) info.term = Buffer.from(new Float32Array(this.observe()).buffer).toString('base64');
      this.reset();
    }
    return { r, done: over || trunc, info };
  }
}

let envs = [];
const pack = (rows) => Buffer.from(new Float32Array(rows.flat()).buffer).toString('base64');
const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  const msg = JSON.parse(line);
  try {
    if (msg.cmd === 'make') {
      envs = Array.from({ length: msg.n }, () => new Env(msg.opp, msg.autoLunge));
      const o = envs.map((e) => e.observe());
      out({ obs: pack(o), dim: o[0].length, heads: HEADS });
    } else if (msg.cmd === 'opp') {
      for (const e of envs) e.opp = msg.opp;
      out({ ok: true });
    } else if (msg.cmd === 'step') {
      const res = envs.map((e, k) => e.step(msg.act[k], msg.skip || 6));
      out({ obs: pack(envs.map((e) => e.observe())), rew: res.map((x) => x.r), done: res.map((x) => x.done), info: res.map((x) => x.info) });
    } else if (msg.cmd === 'close') break;
  } catch (e) { out({ err: String(e?.stack || e).slice(0, 2000) }); }
}
process.exit(0);
