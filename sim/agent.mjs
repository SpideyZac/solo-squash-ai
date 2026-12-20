export function makeAgent(SQ, SHOTS) {
  const HZ = 240;
  const C = SQ.Physics.COURT;
  const ARROWS = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'];
  const ARROW_AIM = [[-1, 0], [1, 0], [0, 1], [0, -1]];
  const KEYS = [...ARROWS, ...SHOTS.map((s) => s.code), 'ShiftLeft', 'Space', 'KeyF'];
  const NK = KEYS.length, K_SHOT = 4, K_SHIFT = 4 + SHOTS.length, K_SPACE = K_SHIFT + 1, K_LET = K_SHIFT + 2;
  const WHEN = [0, 2, 4, 6, 8, 10];
  const HEADS = [
    { name: 'move_x', opts: ['left', 'none', 'right'] },
    { name: 'move_z', opts: ['up', 'none', 'down'] },
    { name: 'shot', opts: ['none', ...SHOTS.map((s) => `${s.code}:${s.shot}:${s.aim}`)] },
    { name: 'shift', opts: ['up', 'down'] },
    { name: 'space', opts: ['up', 'down'] },
    { name: 'let', opts: ['up', 'down'] },
    // ticks to wait, on top of the finger delay, before this decision's shot key change: a person lets go when they mean to,
    // not on a 50 ms grid (decisions come every --skip 12 ticks; the Perfect window is +-35 ms)
    { name: 'when', opts: WHEN.map(String) },
  ];
  const STATES = ['ready', 'rally', 'dying', 'pause', 'asked', 'decision', 'review', 'interval', 'over'];
  const PHASES = ['prep', 'forward', 'follow'];
  const AIM_GRACE = 0.13, DOUBLE_TAP = 0.4;
  const CALL_KEY = { 'NO LET': 'N', LET: 'L', STROKE: 'S' };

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
      this.events = 0; this.strikes = 0; this.labels = {}; this.react = []; this.oppStrikeAt = null; this.holdT = 0; this.wander = 0; this.dives = 0; this.lunges = 0;
      this.reviews = 0; this.revFor = null; this.revAt = null;
      this.appeals = 0; this.granted = 0; this.appealed = false; this.appealsDying = 0; this.grantedDying = 0; this.appealedDying = false;
      this.dir = [1, 1]; this.lastDir = [0, 0]; this.dirAt = [-1e9, -1e9]; this.flips = 0;
      this.won = 0; this.lost = 0; this.cheerAt = null; this.cheerKind = null;
      this.lastErr = 0; this.lastErrT = -1e9; this.seenStruck = null; this.errN = 0; this.errS = 0; this.errQ = 0;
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
        const dying = m && m.state === 'dying';
        if (m && (m.state === 'rally' || dying) && m.appeal(i)) { this.appeals++; this.appealed = true; this.appealedDying = dying; if (dying) this.appealsDying++; }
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

    /** Should we send this decision upstairs? Only from what the decision card shows a person: the call, who it is for, the
        "of 10 referees" split, reviews left and the score. The split stands in for the chance of each true call. Upheld or
        overturned against us loses the review; a call the split favours at least as much as the truth comes back
        inconclusive half the time (officiating.js lookAgain), and an inconclusive one is kept and changes nothing. */
    wantsReview(m, d) {
      const Ref = SQ.Referee, i = this.i, ten = SQ.Reasons.ten(d), now = d.call && d.call.call;
      if (!ten || !(now in CALL_KEY)) return false;
      const p = {}; for (const c in CALL_KEY) p[c] = ten[CALL_KEY[c]] / 10;
      const cur = Ref.liking(d.winner, i);
      let gain = 0, lose = p[now];
      for (const c in CALL_KEY) {
        if (c === now) continue;
        const flip = p[c] * (p[now] >= p[c] ? 0.5 : 1), v = Ref.liking(Ref.winnerOf({ call: c, to: 'striker' }, d.striker), i);
        gain += flip * (v - cur);
        if (v < cur) lose += flip;
      }
      const late = Math.max(m.points[0], m.points[1]) >= m.to - 1;
      const worth = late ? 0 : m.reviews[i] === 1 ? 0.6 : 0.3; // in liking units (2 = the point)
      return gain > lose * worth;
    }

    /** Reviews: decided once per decision, asked after the sight and finger delay of a key plus a person's moment to think
        it over (0.5-2.2 s, never past the review window, d.window, less 0.5 s). */
    referee(steps) {
      const m = this.sim.match, d = m && m.pending;
      if (!d || !m.canReviewNow || !m.canReviewNow(this.i)) return;
      if (this.revFor !== d) { this.revFor = d; this.revAt = this.wantsReview(m, d) ? steps + this.h.see + this.h.motor + Math.round(rnd(0.5, Math.max(0.6, Math.min(2.2, (d.window || 2.8) - 0.5 - (this.h.see + this.h.motor) / HZ))) * HZ) : null; }
      if (this.revAt !== null && steps >= this.revAt) { this.revAt = null; if (m.review(this.i)) this.reviews++; }
    }

    /** After a point: now and then a gesture, as a person would (between.js ask, the same call as the 1-5 keys).
        Seen after the same sight and finger delay as a key. Not a policy action. */
    cheer(steps) {
      const m = this.sim.match, t = m && m.tally;
      if (!t) return;
      const won = t[this.i].rallies || 0, lost = t[this.i ^ 1].rallies || 0;
      if (won !== this.won || lost !== this.lost) {
        const roll = Math.random(), pick = (l) => l[Math.floor(Math.random() * l.length)];
        this.cheerKind = won > this.won ? (roll < 0.5 ? pick(['fist', 'fist', 'thumb', 'wave', 'dust']) : null) : lost > this.lost && roll < 0.15 ? pick(['clap', 'thumb', 'shrug']) : null;
        this.cheerAt = this.cheerKind ? steps + this.h.see + this.h.motor + irnd(0, 60) : null;
        this.won = won; this.lost = lost;
      }
      if (this.cheerAt !== null && steps >= this.cheerAt) {
        this.cheerAt = null;
        if (SQ.Between && SQ.Between.may(this.sim)) SQ.Between.ask(this.sim, this.sim.players[this.i], this.cheerKind);
      }
    }

    /** No live ball for this seat to play or serve: between points, waiting on the referee, an interval. */
    dead() {
      const m = this.sim.match, h = this.sim.hold;
      return !!m && m.state !== 'rally' && !h;
    }

    fingers(steps) {
      this.referee(steps);
      this.cheer(steps);
      const { keys, want, h } = this;
      this.bucket = Math.min(h.burst, this.bucket + h.rate);
      for (let k = 0; k < NK; k++) {
        if (keys[k] === want[k] || steps < this.readyAt[k] || this.bucket < 1) continue;
        if (keys[k] && (steps - this.downAt[k] < h.hold || !this.releaseOk(k))) continue;
        if (!keys[k] && steps - this.downAt[k] < h.repress) continue;
        this.bucket -= 1; this.events++;
        if (want[k]) {
          this.downAt[k] = steps; this.press(k); keys[k] = 1;
          if (k < 4 && this.oppStrikeAt !== null && this.wantAt[k] >= this.oppStrikeAt) { this.react.push((steps - this.oppStrikeAt) / HZ * 1000); this.oppStrikeAt = null; }
        } else this.release(k);
      }
    }

    setWant(a, steps) {
      const w = this.want, next = new Uint8Array(NK);
      next[0] = a[0] === 0; next[1] = a[0] === 2; next[2] = a[1] === 0; next[3] = a[1] === 2;
      if (a[2] > 0) next[K_SHOT + a[2] - 1] = 1;
      next[K_SHIFT] = a[3]; next[K_SPACE] = a[4]; next[K_LET] = a[5];
      // direction changes, for smoothness: a start or stop is 1, a turn straight round (or back the way you just came) is 3
      for (let ax = 0; ax < 2; ax++) {
        const v = a[ax], was = this.dir[ax];
        if (v === was) continue;
        const now = v - 1, old = was - 1;
        const back = now !== 0 && (old === -now || (old === 0 && this.lastDir[ax] === -now && steps - this.dirAt[ax] < 48));
        if (old) { this.lastDir[ax] = old; this.dirAt[ax] = steps; }
        this.dir[ax] = v; this.flips += back ? 3 : 1;
      }
      const late = WHEN[a[6] || 0];
      for (let k = 0; k < NK; k++) {
        if (next[k] !== w[k]) { w[k] = next[k]; this.wantAt[k] = steps; this.readyAt[k] = steps + (k >= K_SHOT && k < K_SHIFT ? late : 0) + Math.max(4, this.h.motor + gauss() * this.h.jitter); }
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
      // how your last stroke was timed, once you have seen it (the game shows Early / Perfect / Late on every one)
      const st = this.sim.struck, now = this.sim.time;
      if (st && st !== this.seenStruck && st.who === s && st.timing && now - st.t >= this.h.see / HZ) { this.seenStruck = st; this.lastErr = st.timing.err; this.lastErrT = now; }
      add('me.lastTiming', clamp(this.lastErr / 0.1, -1, 1)); add('me.lastTimingAge', clamp((now - this.lastErrT) / 5, 0, 1));
      add('me.motor', this.h.motor / 22); add('me.see', this.h.see / 46); // (your own finger and eye lag: a person knows theirs from practice)
      add('me.sinceShotKey', clamp((this.sim.time - this.shotAt) / 2, 0, 1));
      for (let k = 0; k < NK; k++) add('key.' + KEYS[k], this.keys[k]);
      for (let k = 0; k < 4; k++) add('aimKey.' + KEYS[k], this.keys[k] && this.arrowAim[k] ? 1 : 0);
      add('ping', env.ping / 200);
      return vals;
    }
  }

  return { KEYS, NK, HEADS, WHEN, ARROW_AIM, AIM_GRACE, K_SHOT, K_SHIFT, K_SPACE, K_LET, frame, human, Seat, clamp, gauss };
}
