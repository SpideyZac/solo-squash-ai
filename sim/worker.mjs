import readline from 'node:readline';
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
console.log = console.info = console.warn = console.error = console.debug = () => {};
const { load, rules } = await import('./game.mjs');

const HZ = 240, DT = 1 / HZ, HIST = 112;
const { SQ, shots: SHOTS } = load();
if (process.env.SQ_AHEAD !== '1') SQ.Sim.prototype.planAhead = function () {};
const C = SQ.Physics.COURT;
// still: per second an arrow is held with no ball live (stand and celebrate, don't wander). flip: per direction change (Seat.setWant),
// 3x for a turn straight round. let: a let or stroke given on your own appeal; noLet: a no let on one
// Losing counts more than winning (lose: x on a point or the match lost). rally: per second of live rally, so neither drags it out
// timing: a stroke you let go of yourself in the game's Perfect window earns this; outside it, up to timing/2 is taken off
// the further out (over 0.1 s past the window). Strike quality only showed up seconds later in the point otherwise.
const RW = { point: 1, win: 2, lose: 1.5, rally: 0.01, strike: 0.05, timing: 0.04, key: 0.0005, hold: 0.002, still: 0.04, flip: 0.0015, let: 0.2, noLet: 0.3 };
const pay = (r, w, v) => { r[w] += v; r[w ^ 1] -= v * RW.lose; };
const CPU = 0, POLICY = 1;
const pingFor = (cfg) => (Math.random() < cfg.offline ? 0 : Math.round(rnd(cfg.ping[0], cfg.ping[1])));
const { makeAgent } = await import('./agent.mjs');
const { KEYS, HEADS, WHEN, frame, human, Seat, gauss } = makeAgent(SQ, SHOTS);
const rnd = (a, b) => a + Math.random() * (b - a);
const irnd = (a, b) => Math.floor(rnd(a, b + 1));

/* The teacher: what the game's own assists would have done for a seat right now, as labels for the policy's heads, to imitate
   early in training (train.py --bc). Seen from the true state, not the seat's delayed sight. [move_x, move_z, shot, shift, space, let, when], -1 = no say:
   - feet: footwork 'full' (sim.js updatePlayer: run to p.spot, where the ball is best met) while the ball is yours to play,
     and autoT (match.clearSpot, the T or out of the way) once you have played it.
   - shot key: 1 = hold some shot key, 0 = none. Which shot stays the policy's. Pressed as soon as there is a ball to play or a
     serve to toss; let go where the assisted swing would start (sim.js updateArm: contact - lead), early by the seat's own
     finger delay: on the last decision before that moment, with when = the ticks to wait within the decision so the key
     comes up on it, not up to 50 ms late. With no ball coming and no serve, no key.
   - Shift, Space: no say in a rally (the variant, a lunge, a dive, the clear: no assist presses them right, left to the policy
     and the reward; labelling them up every decision kept pushing them down and the bot never dived); up with no live ball.
   - F: down while the game's let cue would show in a rally (officiating.js offering(), for either seat): something to ask about
     that has lasted a moment (Watch.stillThere) and an appeal is allowed now; or, with the ball dead and the point lost, only
     if there was something a moment before (Watch.worst at level 2, a real case), not on every lost point as the cue does.
   - No live ball for you (between points, the referee, an interval): stand still, no keys.
   Feet have hysteresis (start beyond MOVE_GO, stop inside MOVE_STOP) so the labels don't flicker around the goal. */
const MOVE_GO = 0.3, MOVE_STOP = 0.1, READY_AT = 0.8;
function teach(env, i) {
  const sim = env.sim, m = sim.match, p = sim.players[i], h = sim.hold, r = sim.rally, sw = p.swing, seat = env.seats[i];
  const out = [-1, -1, -1, -1, -1, 0, -1];
  if (p.ai || m.state === 'over') return [-1, -1, -1, -1, -1, -1, -1];
  const prev = env.taught[i];
  if (seat.dead()) {
    out[0] = out[1] = 1; out[2] = out[3] = out[4] = 0; prev[0] = prev[1] = 1;
    const w = m.state === 'dying' && m.dead && m.dead.winner !== i && m.canAppeal(i) ? m.watch.worst(m.dead.at, m.watch.reachBack(p)) : null;
    out[5] = w && w.level >= 2 ? 1 : 0;
    return out;
  }
  const lead = sw && sw.kind && SQ.Swings[sw.kind] ? SQ.Swings[sw.kind].lead : 0.11;
  // let go now (out[2] = 0) when the key should come up before the next decision; when = the wait that puts it on time.
  // (left: seconds until the key should come up, finger delay taken off)
  const letGo = (left) => {
    const ticks = left * HZ - seat.h.motor;
    if (ticks >= env.skip) return false;
    if (seat.shotsDown()) { let k = 0; for (let j = 1; j < WHEN.length; j++) if (WHEN[j] <= ticks) k = j; out[6] = k; }
    return true;
  };
  if (h) {
    out[3] = out[4] = 0;
    if (h.who === i) out[2] = h.state === 'toss' && letGo(h.tc - sim.time - lead) ? 0 : 1;
    return out;
  }
  if (!r || r.over || m.state !== 'rally') return out;
  out[5] = r.by === 1 - i && m.watch.stillThere(sim.time) && m.canAppeal(i) ? 1 : 0;
  const win = sim.legalWindow(i);
  let goal = null;
  if (win) {
    goal = p.spot;
    // (the key goes down once the ball is within reach of a swing soon: a racket held ready slows your feet)
    // (timed to the sweet spot the game judges a release by, sim.js timingError: p.ideal, else the contact found)
    const c = sw && sw.phase === 'prep' ? sw.contact : sw ? null : sim.findContact(p, win);
    const tc = c && p.ideal && Math.abs(p.ideal.t - c.t) <= 0.2 ? p.ideal.t : c ? c.t : null, dt = tc !== null ? tc - sim.time : Infinity;
    out[2] = sw && sw.phase !== 'prep' ? 0 : dt < Infinity && letGo(dt - lead) ? 0 : dt < READY_AT ? 1 : 0;
  } else {
    out[2] = 0;
    if (r.by === i) goal = m.clearSpot(i);
  }
  if (goal) {
    const axis = (d, k) => { const was = prev[k], go = (s) => (was === 1 + s ? MOVE_STOP : MOVE_GO); return d < -go(-1) ? 0 : d > go(1) ? 2 : 1; };
    out[0] = prev[0] = axis(goal.x - p.x, 0);
    out[1] = prev[1] = axis(goal.z - p.z, 1);
  } else prev[0] = prev[1] = 1;
  return out;
}

const STUB_AI = { serveHabit: () => null, rememberServe: () => {}, serveDelay: 0 };
const UPDATE_PLAYER = SQ.Sim.prototype.updatePlayer;
const SETUP_SERVE = SQ.Match.prototype.setupServe;

class Env {
  constructor(cfg, mode) { this.cfg = cfg; this.next = mode; this.skip = 12; this.reset(); }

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
    this.taught = [[1, 1], [1, 1]];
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

  teach() { return [teach(this, 0), this.mode === POLICY ? teach(this, 1) : [-1, -1, -1, -1, -1, -1, -1]]; }

  step(acts, skip) {
    const sim = this.sim, m = sim.match, live = this.mode === POLICY ? [0, 1] : [0];
    this.skip = skip;
    const ev0 = this.seats.map((s) => s.events), fl0 = this.seats.map((s) => s.flips), r = [0, 0];
    let over = false;
    for (const i of live) this.seats[i].setWant(acts[i], this.steps);
    for (let j = 0; j < skip; j++) {
      for (const i of live) { this.seats[i].fingers(this.steps); this.seats[i].readInput(); }
      sim.update(DT, this.seats[0].input);
      this.referee();
      this.steps++;
      for (const e of sim.out) {
        if (e.type === 'point') { if (e.winner === 0 || e.winner === 1) pay(r, e.winner, RW.point); }
        else if (e.type === 'strike' && !e.dead && (e.who === 0 || e.who === 1)) {
          const st = this.seats[e.who];
          this.lastStrike[e.who] = this.steps;
          st.strikes++; r[e.who] += RW.strike;
          const tm = e.timing;
          if (tm && !st.sim.players[e.who].ai) {
            const off = Math.abs(tm.err) - tm.window;
            if (!e.serve) { st.errN++; st.errS += tm.err; st.errQ += tm.err * tm.err; }
            r[e.who] += off <= 0 ? RW.timing : -RW.timing / 2 * Math.min(1, off / 0.1);
          }
          if (e.label) st.labels[e.label] = (st.labels[e.label] || 0) + 1;
          this.seats[e.who ^ 1].oppStrikeAt = this.steps;
        } else if (e.type === 'decision' && (e.appeal === 0 || e.appeal === 1) && this.seats[e.appeal].appealed) {
          const st = this.seats[e.appeal]; st.appealed = false;
          if (e.call === 'NO LET') r[e.appeal] -= RW.noLet;
          else if (e.call === 'LET' || e.call === 'STROKE') { r[e.appeal] += RW.let; st.granted++; if (st.appealedDying) st.grantedDying++; }
        } else if ((e.type === 'dive' || e.type === 'scramble' || e.type === 'lunge') && (e.who === 0 || e.who === 1)) this.seats[e.who][e.type === 'lunge' ? 'lunges' : 'dives']++;
        else if (e.type === 'matchover') over = true;
      }
      sim.out.length = 0;
      const h = sim.hold;
      if (m.state === 'rally' && sim.rally && !sim.rally.over) { r[0] -= RW.rally * DT; r[1] -= RW.rally * DT; }
      for (const i of live) {
        const st = this.seats[i];
        if (h && h.who === i && h.state === 'ready') { if ((st.holdT += DT) > 4) r[i] -= RW.hold; } else st.holdT = 0;
        if ((st.keys[0] || st.keys[1] || st.keys[2] || st.keys[3]) && st.dead()) { r[i] -= RW.still * DT; st.wander += DT; }
      }
      this.frames.unshift(frame(sim, this.steps, this.lastStrike)); this.frames.length = HIST;
      if (over || m.state === 'over') { over = true; break; }
    }
    for (const i of [0, 1]) r[i] -= RW.key * (this.seats[i].events - ev0[i]) + RW.flip * (this.seats[i].flips - fl0[i]);
    const trunc = !over && this.steps > this.max;
    let info = null;
    if (over || trunc) {
      const win = m.winner === 0 ? 1 : m.winner === 1 ? -1 : Math.sign(m.points[0] - m.points[1]);
      if (over && win) pay(r, win > 0 ? 0 : 1, RW.win);
      const seat = (x) => ({ events: x.events, strikes: x.strikes, labels: x.labels, react: x.react, h: x.h, reviews: x.reviews, reviewsWon: m.tally[x.i].reviewsWon,
        flips: x.flips, wander: x.wander, appeals: x.appeals, granted: x.granted, appealsDying: x.appealsDying, grantedDying: x.grantedDying, dives: x.dives, lunges: x.lunges, err: [x.errN, x.errS, x.errQ] });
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
const teachAll = () => envs.flatMap((e) => e.teach()).flat();
const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  const msg = JSON.parse(line);
  try {
    if (msg.cmd === 'make') {
      envs = msg.modes.map((md) => new Env(msg.cfg, md));
      out({ obs: obsAll(), teach: teachAll(), names: NAMES, heads: HEADS, mode: envs.map((e) => e.mode) });
    } else if (msg.cmd === 'cfg') {
      for (const e of envs) e.cfg = msg.cfg;
      out({ ok: true });
    } else if (msg.cmd === 'step') {
      const res = envs.map((e, k) => { e.next = msg.next[k]; return e.step([msg.act[2 * k], msg.act[2 * k + 1]], msg.skip || 12); });
      for (const e of envs) for (const o of e.observe()) if (o.length !== DIM) throw new Error(`obs length ${o.length} != ${DIM}`);
      out({ obs: obsAll(), teach: teachAll(), rew: res.flatMap((x) => x.r), done: res.map((x) => x.done), info: res.map((x) => x.info), mode: envs.map((e) => e.mode) });
    } else if (msg.cmd === 'close') break;
  } catch (e) { out({ err: String(e?.stack || e).slice(0, 2000) }); }
}
process.exit(0);
