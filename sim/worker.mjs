import readline from 'node:readline';
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
console.log = console.info = console.warn = console.error = console.debug = () => {};
const { load, rules } = await import('./game.mjs');

const HZ = 240, DT = 1 / HZ, HIST = 112;
const { SQ, shots: SHOTS } = load();
if (process.env.SQ_AHEAD !== '1') SQ.Sim.prototype.planAhead = function () {};
const C = SQ.Physics.COURT;
const ARROWS = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'];
const ARROW_AIM = [[-1, 0], [1, 0], [0, 1], [0, -1]];
const KEYS = [...ARROWS, ...SHOTS.map((s) => s.code), 'ShiftLeft', 'Space', 'KeyF'];
const NK = KEYS.length, K_SHOT = 4, K_SHIFT = 4 + SHOTS.length, K_SPACE = K_SHIFT + 1, K_LET = K_SHIFT + 2;
const HEADS = [
  { name: 'move_x', opts: ['left', 'none', 'right'] },
  { name: 'move_z', opts: ['up', 'none', 'down'] },
  { name: 'shot', opts: ['none', ...SHOTS.map((s) => `${s.code}:${s.shot}:${s.aim}`)] },
  { name: 'shift', opts: ['up', 'down'] },
  { name: 'space', opts: ['up', 'down'] },
  { name: 'let', opts: ['up', 'down'] },
];
const STATES = ['ready', 'rally', 'dying', 'pause', 'asked', 'decision', 'review', 'interval', 'over'];
const PHASES = ['prep', 'forward', 'follow'];
const AIM_GRACE = 0.13, DOUBLE_TAP = 0.4;
const RW = { point: 1, win: 2, strike: 0.05, key: 0.0005, hold: 0.002 };
const CPU = 0, POLICY = 1;

const rnd = (a, b) => a + Math.random() * (b - a);
const irnd = (a, b) => Math.floor(rnd(a, b + 1));
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

const human = () => ({
  see: irnd(32, 46), seeJit: rnd(1.5, 3.5),
  motor: irnd(10, 22), jitter: rnd(2, 6),
  hold: irnd(14, 22), repress: irnd(18, 28),
  rate: rnd(7, 11) / HZ, burst: 4,
  noise: rnd(0.02, 0.06),
});
const pingFor = (cfg) => (Math.random() < cfg.offline ? 0 : Math.round(rnd(cfg.ping[0], cfg.ping[1])));

const STUB_AI = { serveHabit: () => null, rememberServe: () => {}, serveDelay: 0 };
const UPDATE_PLAYER = SQ.Sim.prototype.updatePlayer;
const SETUP_SERVE = SQ.Match.prototype.setupServe;

function frame(sim, t, ls) {
  const b = sim.ball, f = { t, ls: [ls[0], ls[1]], ball: b ? [b.x, b.y, b.z] : null, p: [] };
  for (const p of sim.players) {
    const sw = p.swing;
    f.p.push([p.x, p.z, p.yaw, p.crouch, sw ? PHASES.indexOf(sw.phase) + 1 : 0, sw ? sw.side || 0 : 0, p.lunge && !p.lunge.back ? 1 : 0, p.dive ? 1 : 0]);
  }
  const m = sim.match, r = sim.rally, h = sim.hold;
  f.m = { state: STATES.indexOf(m.state), rally: !!r, by: r ? r.by : -1, bounces: r ? r.bounces : 0, serve: !!(r && r.isServe), over: !!(r && r.over),
    hold: h ? h.state : null, holder: h ? h.who : -1, points: [m.points[0], m.points[1]], games: [m.games[0], m.games[1]], server: m.server, to: m.to };
  return f;
}

class Seat {
  constructor(env, i) {
    this.env = env; this.i = i;
    this.h = human();
    this.input = { mx: 0, mz: 0, ax: 0, az: 0, hx: 0, hz: 0, aimTo: null, both: true, variant: false };
    this.keys = new Uint8Array(NK); this.want = new Uint8Array(NK);
    this.readyAt = new Float64Array(NK); this.wantAt = new Float64Array(NK); this.downAt = new Float64Array(NK).fill(-1e9);
    this.arrowAt = new Float64Array(4).fill(-1e9); this.arrowAim = new Uint8Array(4);
    this.shotAt = -1e9; this.tappedAt = -1e9;
    this.bucket = this.h.burst;
    this.events = 0; this.strikes = 0; this.labels = {}; this.react = []; this.oppStrikeAt = null; this.holdT = 0;
  }

  get sim() { return this.env.sim; }

  shotsDown() { let n = 0; for (let k = K_SHOT; k < K_SHIFT; k++) n += this.keys[k]; return n; }

  readInput() {
    const k = this.keys, inp = this.input, aim = (j) => (k[j] && this.arrowAim[j] ? 1 : 0), run = (j) => (k[j] && !this.arrowAim[j] ? 1 : 0);
    inp.mx = clamp(run(1) - run(0), -1, 1); inp.mz = -clamp(run(2) - run(3), -1, 1);
    inp.ax = clamp(aim(1) - aim(0), -1, 1); inp.az = -clamp(aim(2) - aim(3), -1, 1);
    inp.hx = 0; inp.hz = 0;
    if (this.shotsDown()) {
      for (let j = 0; j < 4; j++) if (aim(j)) { inp.hx += ARROW_AIM[j][0]; inp.hz -= ARROW_AIM[j][1]; }
      inp.hx = clamp(inp.hx, -1, 1); inp.hz = clamp(inp.hz, -1, 1);
    }
    inp.variant = !!k[K_SHIFT];
  }

  press(k) {
    const sim = this.sim, t = sim.time, i = this.i;
    if (k < 4) {
      const aim = this.shotsDown() > 0;
      this.arrowAt[k] = t; this.arrowAim[k] = aim ? 1 : 0;
      if (aim) sim.holdPress(i, ...ARROW_AIM[k]);
    } else if (k < K_SHIFT) {
      if (!this.shotsDown()) { this.shotAt = t; for (let j = 0; j < 4; j++) if (this.keys[j]) this.arrowAim[j] = this.arrowAt[j] >= t - AIM_GRACE ? 1 : 0; }
      this.keys[k] = 1;
      const s = SHOTS[k - K_SHOT];
      sim.shotPress(i, s.shot, s.aim, s.code);
    } else if (k === K_SPACE) {
      this.keys[k] = 1;
      if (!this.shotsDown() && sim.bounceBall(i)) { this.tappedAt = -1e9; return; }
      this.readInput();
      const twice = t - this.tappedAt < DOUBLE_TAP;
      this.tappedAt = twice ? -1e9 : t;
      sim.stretchKey(i, this.input.mx, this.input.mz, twice);
    } else if (k === K_LET) {
      const m = sim.match;
      if (m && (m.state === 'rally' || m.state === 'dying')) m.appeal(i);
    }
  }

  releaseOk(k) {
    if (k < K_SHOT || k >= K_SHIFT) return true;
    const h = this.sim.hold;
    return !(h && h.who === this.i && h.state === 'toss' && this.sim.time < (h.tossAt + h.tc) / 2);
  }

  release(k) {
    this.keys[k] = 0;
    if (k < K_SHOT || k >= K_SHIFT) return;
    const sim = this.sim, v = !!this.keys[K_SHIFT];
    if (this.i === 0) return sim.release(KEYS[k], v, 0, false);
    const P = sim.players;
    sim.players = [P[1], P[0]];
    try { sim.release(KEYS[k], v, 0, false); } finally { sim.players = P; }
  }

  fingers(steps) {
    const { keys, want, h } = this;
    this.bucket = Math.min(h.burst, this.bucket + h.rate);
    for (let k = 0; k < NK; k++) {
      if (keys[k] === want[k] || steps < this.readyAt[k] || this.bucket < 1) continue;
      if (keys[k] && (steps - this.downAt[k] < h.hold || !this.releaseOk(k))) continue;
      if (!keys[k] && steps - this.downAt[k] < h.repress) continue;
      this.bucket -= 1; this.events++;
      if (want[k]) {
        this.downAt[k] = steps; keys[k] = 1; this.press(k);
        if (k < 4 && this.oppStrikeAt !== null && this.wantAt[k] >= this.oppStrikeAt) { this.react.push((steps - this.oppStrikeAt) / HZ * 1000); this.oppStrikeAt = null; }
      } else this.release(k);
    }
  }

  setWant(a, steps) {
    const w = this.want, next = new Uint8Array(NK);
    next[0] = a[0] === 0; next[1] = a[0] === 2; next[2] = a[1] === 0; next[3] = a[1] === 2;
    if (a[2] > 0) next[K_SHOT + a[2] - 1] = 1;
    next[K_SHIFT] = a[3]; next[K_SPACE] = a[4]; next[K_LET] = a[5];
    for (let k = 0; k < NK; k++) {
      if (next[k] !== w[k]) { w[k] = next[k]; this.wantAt[k] = steps; this.readyAt[k] = steps + Math.max(4, this.h.motor + gauss() * this.h.jitter); }
    }
  }

  observe(names) {
    const env = this.env, frames = env.frames, s = this.i, o = this.i ^ 1, owl = env.owl, nz = this.h.noise;
    const vals = [], add = names ? (n, v) => { names.push(n); vals.push(v); } : (n, v) => { vals.push(v); };
    const top = frames.length - 13;
    const d = clamp(this.h.see + Math.round(gauss() * this.h.seeJit), 0, top);
    const F = frames[d], at = (k) => frames[clamp(k, 0, top)];
    const since = F.t - F.ls[o], catchT = owl / 2 + 5;
    const lagB = owl && F.m.by === o && F.ls[o] > -1e8 ? Math.round(since < owl ? since : owl * Math.max(0, 1 - (since - owl) / catchT)) : 0;
    const B = at(d + lagB), B2 = at(d + lagB + 12);
    const bn = () => nz * gauss();
    if (B.ball && B2.ball) {
      const vx = (B.ball[0] - B2.ball[0]) * HZ / 12, vy = (B.ball[1] - B2.ball[1]) * HZ / 12, vz = (B.ball[2] - B2.ball[2]) * HZ / 12, sane = Math.hypot(vx, vy, vz) < 80;
      add('ball.seen', 1); add('ball.x', (B.ball[0] + bn()) / C.hw); add('ball.y', (B.ball[1] + bn()) / 2); add('ball.z', (B.ball[2] + bn()) / C.length);
      add('ball.vx', sane ? vx / 15 + bn() : 0); add('ball.vy', sane ? vy / 15 + bn() : 0); add('ball.vz', sane ? vz / 15 + bn() : 0);
    } else {
      const b = B.ball;
      add('ball.seen', b ? 1 : 0); add('ball.x', b ? b[0] / C.hw : 0); add('ball.y', b ? b[1] / 2 : 0); add('ball.z', b ? b[2] / C.length : 0);
      add('ball.vx', 0); add('ball.vy', 0); add('ball.vz', 0);
    }
    const lagP = Math.round(owl * 0.3);
    const body = (who, pre, A, A2, Pose, noise) => {
      const a = A.p[who], a2 = A2.p[who], q = Pose.p[who];
      const vx = (a[0] - a2[0]) * HZ / 12, vz = (a[1] - a2[1]) * HZ / 12, sane = Math.hypot(vx, vz) < 20;
      add(pre + '.x', (a[0] + noise * gauss()) / C.hw); add(pre + '.z', (a[1] + noise * gauss()) / C.length);
      add(pre + '.vx', sane ? vx / 5 : 0); add(pre + '.vz', sane ? vz / 5 : 0);
      add(pre + '.yawSin', Math.sin(q[2])); add(pre + '.yawCos', Math.cos(q[2])); add(pre + '.crouch', q[3]);
      ['none', ...PHASES].forEach((ph, k) => add(pre + '.swing.' + ph, q[4] === k ? 1 : 0));
      add(pre + '.swingSide', q[5]); add(pre + '.lunge', q[6]); add(pre + '.dive', q[7]);
      return a;
    };
    const me = body(s, 'me', F, at(d + 12), F, 0);
    const op = body(o, 'opp', at(d + lagP), at(d + lagP + 12), at(d + owl), nz);
    add('gap.x', (me[0] - op[0]) / C.hw); add('gap.z', (me[1] - op[1]) / C.length);
    const M = F.m;
    ['?', ...STATES].forEach((st, k) => add('state.' + st, M.state === k - 1 ? 1 : 0));
    add('rally', M.rally ? 1 : 0); add('rally.byMe', M.by === s ? 1 : 0); add('rally.byOpp', M.by === o ? 1 : 0);
    add('rally.bounces', Math.min(3, M.bounces) / 3); add('rally.serve', M.serve ? 1 : 0); add('rally.over', M.over ? 1 : 0);
    add('hold.ready', M.hold === 'ready' ? 1 : 0); add('hold.toss', M.hold === 'toss' ? 1 : 0); add('hold.mine', M.holder === s ? 1 : 0); add('hold.opp', M.holder === o ? 1 : 0);
    const to = M.to, pm = M.points[s], po = M.points[o];
    add('pts.me', pm / to); add('pts.opp', po / to); add('pts.lead', (pm - po) / to); add('pts.gameBallMe', pm >= to - 1 ? 1 : 0); add('pts.gameBallOpp', po >= to - 1 ? 1 : 0);
    add('games.me', M.games[s]); add('games.opp', M.games[o]); add('server.me', M.server === s ? 1 : 0);
    const p = this.sim.players[s], a = p.arm;
    add('me.stamina', p.stamina ?? 1); add('me.cap', p.cap ?? 1); add('me.arm', a ? 1 : 0); add('me.armHeld', a && a.held ? 1 : 0);
    add('me.armHeldFor', a ? Math.min(1.5, this.sim.time - (a.c0 || a.t0)) : 0); add('me.recover', p.recover > 0 ? 1 : 0);
    add('me.sinceShotKey', clamp((this.sim.time - this.shotAt) / 2, 0, 1));
    for (let k = 0; k < NK; k++) add('key.' + KEYS[k], this.keys[k]);
    for (let k = 0; k < 4; k++) add('aimKey.' + KEYS[k], this.keys[k] && this.arrowAim[k] ? 1 : 0);
    add('ping', env.ping / 200);
    return vals;
  }
}

class Env {
  constructor(cfg, mode) { this.cfg = cfg; this.next = mode; this.reset(); }

  pickOpp() {
    const o = this.cfg.opp, lo = o.grade[0], hi = o.grade[1];
    const pool = SQ.RIVALS.filter((r) => r.grade >= lo && r.grade <= hi);
    if (pool.length && Math.random() < o.rivals) { const r = pool[irnd(0, pool.length - 1)]; return { opts: { rival: r.id }, grade: r.grade, name: r.id }; }
    const g = rnd(lo, hi);
    return { opts: { who: { kind: 'even', grade: g } }, grade: g, name: 'g' + g.toFixed(1) };
  }

  reset() {
    this.mode = this.next;
    const sim = this.sim = new SQ.Sim(rules(SQ, this.cfg.autoLunge));
    const pick = this.mode === CPU ? this.pickOpp() : { opts: { who: { kind: 'even', grade: 1 } }, grade: null, name: 'policy' };
    const to = [7, 9, 11, 11][irnd(0, 3)];
    sim.startMatch(Object.assign({ length: 'quick', to, first: 'random', warmup: false }, pick.opts));
    this.oppInfo = pick;
    this.seats = [new Seat(this, 0), new Seat(this, 1)];
    if (this.mode === POLICY) {
      const p1 = sim.players[1], m = sim.match;
      p1.ai = null; p1.posture = 'normal'; p1.fh = Math.random() < 0.85 ? 1 : -1;
      m.setupServe = function () { p1.ai = STUB_AI; try { return SETUP_SERVE.call(this); } finally { p1.ai = null; p1.posture = 'normal'; } };
      const in1 = this.seats[1].input;
      sim.updatePlayer = function (p, dt, input) { return UPDATE_PLAYER.call(this, p, dt, p.id === 1 ? in1 : input); };
    }
    this.ping = pingFor(this.cfg);
    this.owl = Math.round(this.ping / 2 / 1000 * HZ);
    this.steps = 0; this.max = 30 * 60 * HZ;
    this.lastStrike = [-1e9, -1e9];
    this.intervalAt = null; this.stall = 0;
    this.frames = [frame(sim, 0, this.lastStrike)];
    while (this.frames.length < HIST) this.frames.push(this.frames[0]);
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

  observe() { return [this.seats[0].observe(), this.mode === POLICY ? this.seats[1].observe() : new Array(DIM).fill(0)]; }

  step(acts, skip) {
    const sim = this.sim, m = sim.match, live = this.mode === POLICY ? [0, 1] : [0];
    const ev0 = this.seats.map((s) => s.events), r = [0, 0];
    let over = false;
    for (const i of live) this.seats[i].setWant(acts[i], this.steps);
    for (let j = 0; j < skip; j++) {
      for (const i of live) { this.seats[i].fingers(this.steps); this.seats[i].readInput(); }
      sim.update(DT, this.seats[0].input);
      this.referee();
      this.steps++;
      for (const e of sim.out) {
        if (e.type === 'point') { const w = e.winner === 0 ? 1 : -1; r[0] += RW.point * w; r[1] -= RW.point * w; }
        else if (e.type === 'strike' && !e.dead && (e.who === 0 || e.who === 1)) {
          const st = this.seats[e.who];
          this.lastStrike[e.who] = this.steps;
          st.strikes++; r[e.who] += RW.strike;
          if (e.label) st.labels[e.label] = (st.labels[e.label] || 0) + 1;
          this.seats[e.who ^ 1].oppStrikeAt = this.steps;
        } else if (e.type === 'matchover') over = true;
      }
      sim.out.length = 0;
      const h = sim.hold;
      for (const i of live) {
        const st = this.seats[i];
        if (h && h.who === i && h.state === 'ready') { if ((st.holdT += DT) > 4) r[i] -= RW.hold; } else st.holdT = 0;
      }
      this.frames.unshift(frame(sim, this.steps, this.lastStrike)); this.frames.length = HIST;
      if (over || m.state === 'over') { over = true; break; }
    }
    for (const i of [0, 1]) r[i] -= RW.key * (this.seats[i].events - ev0[i]);
    const trunc = !over && this.steps > this.max;
    let info = null;
    if (over || trunc) {
      const win = m.winner === 0 ? 1 : m.winner === 1 ? -1 : Math.sign(m.points[0] - m.points[1]);
      if (over) { r[0] += RW.win * win; r[1] -= RW.win * win; }
      const seat = (x) => ({ events: x.events, strikes: x.strikes, labels: x.labels, react: x.react, h: x.h });
      info = { mode: this.mode, win, score: [m.points[0], m.points[1]], to: m.to, grade: this.oppInfo.grade, opp: this.oppInfo.name, ping: this.ping,
        ticks: this.steps, trunc, seats: this.mode === POLICY ? [seat(this.seats[0]), seat(this.seats[1])] : [seat(this.seats[0])] };
      if (trunc) info.term = this.observe().map((o) => Buffer.from(new Float32Array(o).buffer).toString('base64'));
      this.reset();
    }
    if (this.mode !== POLICY) r[1] = 0;
    return { r, done: over || trunc, info };
  }
}

const NAMES = [];
new Env({ opp: { grade: [0, 0], rivals: 0 }, autoLunge: false, offline: 1, ping: [0, 0] }, POLICY).seats[0].observe(NAMES);
const DIM = NAMES.length;
if (new Set(NAMES).size !== DIM) throw new Error('duplicate obs names');

let envs = [];
const pack = (rows) => Buffer.from(new Float32Array(rows.flat()).buffer).toString('base64');
const obsAll = () => pack(envs.flatMap((e) => e.observe()));
const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  const msg = JSON.parse(line);
  try {
    if (msg.cmd === 'make') {
      envs = msg.modes.map((md) => new Env(msg.cfg, md));
      out({ obs: obsAll(), names: NAMES, heads: HEADS, mode: envs.map((e) => e.mode) });
    } else if (msg.cmd === 'cfg') {
      for (const e of envs) e.cfg = msg.cfg;
      out({ ok: true });
    } else if (msg.cmd === 'step') {
      const res = envs.map((e, k) => { e.next = msg.next[k]; return e.step([msg.act[2 * k], msg.act[2 * k + 1]], msg.skip || 12); });
      for (const e of envs) for (const o of e.observe()) if (o.length !== DIM) throw new Error(`obs length ${o.length} != ${DIM}`);
      out({ obs: obsAll(), rew: res.flatMap((x) => x.r), done: res.map((x) => x.done), info: res.map((x) => x.info), mode: envs.map((e) => e.mode) });
    } else if (msg.cmd === 'close') break;
  } catch (e) { out({ err: String(e?.stack || e).slice(0, 2000) }); }
}
process.exit(0);
