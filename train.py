import argparse, collections, copy, os, random, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import common
from common import CPU, POLICY, TEACH, Bank, Net, Workers, adopt, load, save


def main():
    cpus = os.cpu_count() or 4
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, cpus // 2 - 1), help="node sim processes")
    ap.add_argument("--per", type=int, default=8, help="matches per worker")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=min(8, cpus))
    ap.add_argument("--skip", type=int, default=12, help="sim ticks (240 Hz) per decision: 12 = 50 ms")
    ap.add_argument("--cpu-share", type=float, default=0.4, help="share of matches vs the game's CPU")
    ap.add_argument("--snap-share", type=float, default=0.3, help="share of matches vs a frozen past snapshot (the rest is self-play, both seats learn)")
    ap.add_argument("--snap-every", type=int, default=25, help="iterations between snapshots")
    ap.add_argument("--pool", type=int, default=30, help="snapshots kept")
    ap.add_argument("--export-every", type=int, default=10, help="iterations between policy.pt exports (weights only, for watch.py)")
    ap.add_argument("--grade", type=float, default=-1.0, help="starting CPU grade (game scale: -0.75 starter, 0 beginner, 1 club, 2 strong, 3 pro, 4.3 best)")
    ap.add_argument("--span", type=float, default=0.75, help="CPU opponents are drawn from [grade - span, grade]")
    ap.add_argument("--rivals", type=float, default=0.3, help="share of CPU matches vs a named rival in that grade range")
    ap.add_argument("--promote", type=float, default=0.6, help="raise the CPU grade by --step once the win rate over the last 200 CPU matches reaches this")
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--ping", default="10,200", help="round-trip ms range for simulated online matches (ranked calls off over 200)")
    ap.add_argument("--offline", type=float, default=0.15, help="share of matches with no ping (vs the CPU on your own machine)")
    ap.add_argument("--auto-lunge", action="store_true", help="allow Auto-lunge (ranked allows it; off by default)")
    ap.add_argument("--T", type=int, default=128, help="rollout steps per env")
    ap.add_argument("--L", type=int, default=32, help="BPTT chunk length")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=128, help="sequences per minibatch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.003, help="entropy bonus (summed over the 6 heads; 0.01 made entropy climb once the imitation faded)")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--bc", type=float, default=1.0, help="starting weight of the imitation loss toward the game's own assists (worker teach(): feet and when to let go of the shot key)")
    ap.add_argument("--bc-min", type=float, default=0.1, help="the imitation weight never fades below this (a floor that keeps feet, timing and lets anchored)")
    ap.add_argument("--bc-timing", type=float, default=0.5, help="the imitation weight on when to let go of the shot key (shot key down/up and the when head) never falls below this: the teacher times swings better than the policy has learned to")
    ap.add_argument("--bc-fade", type=float, default=2.0, help="the imitation weight falls linearly to 0 as the CPU grade climbs this far above where it started (0 = off at once)")
    ap.add_argument("--bc-feet", type=float, default=1.0, help="scale on the feet part of the imitation (footwork to the ball, autoT back to the T after you play): 0 = feet are the policy's own, where it stands is left to the points it wins")
    ap.add_argument("--cut", type=float, default=common.CUT, help="never sample an action option under this chance (common.CUT); 0 = sample everything")
    a = ap.parse_args()
    assert a.T % a.L == 0
    common.CUT = a.cut
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    ck_path, pool_path = os.path.join(a.out, "ckpt.pt"), os.path.join(a.out, "pool.pt")
    dev = torch.device(a.device)
    ping = [float(x) for x in a.ping.split(",")]

    meta = {"steps": 0, "episodes": 0, "grade": a.grade, "it": 0, "next_id": 1, "snap": {}}
    old = torch.load(ck_path, map_location="cpu", weights_only=False) if a.resume and os.path.exists(ck_path) else None
    if old: meta.update(old.get("meta") or {})
    meta.setdefault("bc_from", meta["grade"])  # (the grade the imitation fades from: where this run began with it)
    bc_w = lambda: max(min(a.bc, a.bc_min), a.bc * (max(0.0, 1 - (meta["grade"] - meta["bc_from"]) / a.bc_fade) if a.bc_fade > 0 else 0.0))
    cfg = lambda: {"opp": {"grade": [meta["grade"] - a.span, meta["grade"]], "rivals": a.rivals}, "autoLunge": a.auto_lunge, "offline": a.offline, "ping": ping}

    G = a.workers * a.per
    R = 2 * G
    kind = np.full(G, CPU, np.int64); snap = np.zeros(G, np.int64)
    nk = np.zeros(G, np.int64); ns = np.zeros(G, np.int64)
    pool = []

    def roll(i):
        u = random.random()
        if u < a.cpu_share: nk[i], ns[i] = CPU, 0
        elif u < a.cpu_share + a.snap_share and pool:
            cand = pool[-5:] if random.random() < 0.5 else pool
            w = [(1 - meta["snap"].get(str(p["id"]), 0.5)) ** 2 + 0.05 for p in cand]
            nk[i], ns[i] = POLICY, random.choices(cand, weights=w)[0]["id"]
        else: nk[i], ns[i] = POLICY, -1
    for i in range(G): roll(i)
    kind[:], snap[:] = nk, ns

    W = Workers(a.workers, a.per, cfg(), nk.tolist())
    names, heads = W.names, W.heads
    if old:
        net, ck = load(ck_path, dev, names, heads)
        opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
        if ck["changed"]: print(f"MIGRATED checkpoint: {ck['changed']}. Optimizer state reset.", flush=True)
        elif ck.get("opt"):
            opt.load_state_dict(ck["opt"])
            for g in opt.param_groups: g["lr"] = a.lr  # (--lr wins over the saved one, so a resume can lower it)
        if os.path.exists(pool_path):
            pool = torch.load(pool_path, map_location="cpu", weights_only=False)
            for p in pool: p["sd"], p["names"], p["heads"] = adopt(p, names, heads, net.hidden), names, heads
        print(f"resumed {ck_path} at {meta['steps']} steps, pool {len(pool)}", flush=True)
    else:
        net = Net(names, heads).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    hidden = net.hidden
    actor = copy.deepcopy(net).eval()
    print(f"workers={a.workers} envs={G} seats={R} obs={len(names)} heads={[(h['name'], len(h['opts'])) for h in heads]} device={dev} "
          f"grade={meta['grade']:.2f} ping={ping} offline={a.offline} auto_lunge={a.auto_lunge}", flush=True)

    bank = [None]

    def update(obs_b, act_b, lp_b, adv, ret, st_b, m_b, h0, y_b, bw):
        tu = time.time()
        C = a.T // a.L
        seq = lambda z: z.reshape(C, a.L, R, *z.shape[2:]).transpose(0, 1).reshape(a.L, C * R, *z.shape[2:])
        O, A, LP, ADV, RET, ST, M, Y = map(seq, (obs_b, act_b, lp_b, adv, ret, st_b, m_b, y_b))
        hh = torch.stack([h for h, _ in h0]).reshape(C * R, -1); cc = torch.stack([c for _, c in h0]).reshape(C * R, -1)
        use = torch.nonzero(M.sum(0) > 0).squeeze(1)
        am, asd = ADV[M > 0].mean(), ADV[M > 0].std() + 1e-8
        stats = collections.defaultdict(list)
        for _ in range(a.epochs):
            for idx in use[torch.randperm(len(use), device=dev)].split(a.chunks):
                logits, v = net.seq(O[:, idx], (hh[idx], cc[idx]), ST[:, idx])
                lp, ent = net.evaluate(logits, A[:, idx])
                mk = M[:, idx]; n = mk.sum().clamp(min=1)
                ad = (ADV[:, idx] - am) / asd
                ratio = torch.exp(lp - LP[:, idx])
                pl = -(torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad) * mk).sum() / n
                vl = 0.5 * (((v - RET[:, idx]) ** 2) * mk).sum() / n
                en = (ent * mk).sum() / n
                rest, tim = net.imitate(logits, Y[:, idx], a.bc_feet)
                bc = (rest * mk).sum() / n; bt = (tim * mk).sum() / n
                loss = pl + 0.5 * vl - a.ent * en + bw * bc + max(bw, a.bc_timing) * bt
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                stats["pl"].append(pl.item()); stats["vl"].append(vl.item()); stats["ent"].append(en.item()); stats["bc"].append(bc.item()); stats["bt"].append(bt.item())
                stats["kl"].append((((LP[:, idx] - lp) * mk).sum() / n).item())
        stats["n"] = m_b.sum().item()
        net.norm.update(obs_b[m_b > 0])
        return stats, time.time() - tu

    H = len(heads)
    ex, fut, stats, upd_s = ThreadPoolExecutor(1), None, None, 0.0
    state, ostate = net.init_state(R, dev), net.init_state(R, dev)
    start = torch.ones(R, device=dev)
    rec_cpu, rec_snap, rec_self = collections.deque(maxlen=200), collections.deque(maxlen=200), collections.deque(maxlen=200)
    t0 = time.time()
    seat1 = np.arange(1, R, 2)
    try:
        while time.time() - t0 < a.minutes * 60:
            obs_b = torch.zeros(a.T, R, len(names), device=dev); act_b = torch.zeros(a.T, R, H, dtype=torch.long, device=dev)
            lp_b = torch.zeros(a.T, R, device=dev); v_b = torch.zeros(a.T, R, device=dev); r_b = torch.zeros(a.T, R, device=dev)
            st_b = torch.zeros(a.T, R, device=dev); d_b = torch.zeros(a.T, R, device=dev); m_b = torch.zeros(a.T, R, device=dev)
            y_b = torch.full((a.T, R, TEACH), -1, dtype=torch.long, device=dev)
            h0 = []
            tr = time.time()
            with torch.no_grad():
                for t in range(a.T):
                    if t % a.L == 0: h0.append((state[0].clone(), state[1].clone()))
                    x = torch.as_tensor(W.obs, device=dev); y_b[t] = torch.as_tensor(W.teach, device=dev)
                    logits, v, state = actor.step(x, state, start)
                    act, lp = actor.sample(logits)
                    learn = np.ones(R, bool); learn[seat1] = (kind == POLICY) & (snap < 0)
                    ostart = start.clone()
                    vs = (kind == POLICY) & (snap > 0)
                    if vs.any():
                        if bank[0] is None: bank[0] = Bank(pool, net.sizes, dev)
                        rows = torch.as_tensor(seat1[vs], device=dev)
                        act[rows], ostate[0][rows], ostate[1][rows] = bank[0].step(x[rows], ostate[0][rows], ostate[1][rows], ostart[rows], np.array([bank[0].at[i] for i in snap[vs]]))
                    _, rew, done, info = W.step(act.cpu().numpy(), nk, a.skip)
                    obs_b[t], act_b[t], lp_b[t], v_b[t], st_b[t] = x, act, lp, v, start
                    m_b[t] = torch.as_tensor(learn, dtype=torch.float32, device=dev)
                    r_b[t] = torch.as_tensor(rew, device=dev)
                    d_b[t] = torch.as_tensor(np.repeat(done, 2), dtype=torch.float32, device=dev)
                    start = d_b[t].clone()
                    for i in np.flatnonzero(done):
                        e = info[i]; meta["episodes"] += 1
                        if kind[i] == CPU: rec_cpu.append(e)
                        elif snap[i] > 0:
                            rec_snap.append(e)
                            k = str(snap[i]); meta["snap"][k] = 0.8 * meta["snap"].get(k, 0.5) + 0.2 * (e["win"] > 0)
                        else: rec_self.append(e)
                        kind[i], snap[i] = nk[i], ns[i]
                        roll(i)
                _, last_v, _ = actor.step(torch.as_tensor(W.obs, device=dev), state, start)
                adv = torch.zeros_like(r_b); g = torch.zeros(R, device=dev)
                for t in reversed(range(a.T)):
                    nv = last_v if t == a.T - 1 else v_b[t + 1]
                    nd = 1 - d_b[t]
                    g = r_b[t] + a.gamma * nv * nd - v_b[t] + a.gamma * a.lam * nd * g
                    adv[t] = g
                ret = adv + v_b
            roll_s = time.time() - tr

            if fut is not None:
                stats, upd_s = fut.result()
                actor.load_state_dict(net.state_dict())
            if stats is None:
                fut = ex.submit(update, obs_b, act_b, lp_b, adv, ret, st_b, m_b, h0, y_b, bc_w()); continue
            meta["it"] += 1; meta["steps"] += int(stats["n"])

            if meta["it"] % a.snap_every == 0:
                pool.append({"id": meta["next_id"], "sd": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, "names": names, "heads": heads})
                meta["next_id"] += 1
                used = set(snap.tolist()) | set(ns.tolist())
                drop = [j for j in range(len(pool) - 5) if pool[j]["id"] not in used]
                if len(pool) > a.pool and drop:
                    gone = pool.pop(random.choice(drop))["id"]; meta["snap"].pop(str(gone), None)
                bank[0] = None
                torch.save(pool, pool_path + ".part"); os.replace(pool_path + ".part", pool_path)
            save(ck_path, net, opt, meta)
            if meta["it"] % a.export_every == 0: save(os.path.join(a.out, "policy.pt"), net, None, meta)
            fut = ex.submit(update, obs_b, act_b, lp_b, adv, ret, st_b, m_b, h0, y_b, bc_w())

            rc = list(rec_cpu)
            win = np.mean([e["win"] > 0 for e in rc]) if rc else 0
            sc = np.mean([e["score"][0] - e["score"][1] for e in rc]) if rc else 0
            allm = rc + list(rec_snap) + list(rec_self)
            seats = [s for e in rc + list(rec_snap) for s in e["seats"][:1]] + [s for e in rec_self for s in e["seats"]]
            kps = np.mean([e["seats"][0]["events"] / (e["ticks"] / 240) for e in allm]) if allm else 0
            hits = np.mean([e["seats"][0]["strikes"] for e in rc]) if rc else 0
            lab = collections.Counter()
            for s in seats: lab.update(s["labels"])
            tot = sum(lab.values()) or 1
            lat = [x for s in seats for x in s["react"]]
            rt = f"{np.percentile(lat, 10):.0f}/{np.median(lat):.0f}" if lat else "-"
            sw = np.mean([e["win"] > 0 for e in rec_snap]) if rec_snap else 0
            secs = sum(e["ticks"] for e in allm) / 240 or 1
            turns = sum(e["seats"][0].get("flips", 0) for e in allm) / secs
            wand = sum(e["seats"][0].get("wander", 0) for e in allm) / secs
            asked = sum(s.get("appeals", 0) for s in seats); given = sum(s.get("granted", 0) for s in seats)
            en_, es_, eq_ = np.sum([s.get("err", [0, 0, 0]) for s in seats], 0) if seats else (0, 0, 0)
            em = es_ / max(en_, 1); esd = np.sqrt(max(0, eq_ / max(en_, 1) - em * em))
            dives = sum(s.get("dives", 0) for s in seats) / max(len(seats), 1); lunges = sum(s.get("lunges", 0) for s in seats) / max(len(seats), 1)
            dasked = sum(s.get("appealsDying", 0) for s in seats); dgiven = sum(s.get("grantedDying", 0) for s in seats)
            print(f"[{(time.time() - t0) / 60:.1f} min] it {meta['it']} steps {meta['steps']} eps {meta['episodes']} | {a.T * R / roll_s:.0f} seat-dec/s | "
                  f"VS CPU grade {meta['grade']:.2f} (last {len(rc)}): win {win:.0%} pt-diff {sc:+.1f} hits {hits:.1f} | vs snaps {sw:.0%} ({len(rec_snap)}, pool {len(pool)}) | self {len(rec_self)} | "
                  f"keys/s {kps:.1f} turns/s {turns:.2f} idle-walk {wand:.0%} lets rally {given - dgiven}/{asked - dasked} dead {dgiven}/{dasked} dives/lunges {dives:.2f}/{lunges:.1f} react p10/med {rt} ms | timing " + " ".join(f"{k}:{v / tot:.0%}" for k, v in lab.most_common(3)) + f" err {em * 1000:+.0f}+-{esd * 1000:.0f}ms | "
                  f"upd {upd_s:.1f}s | ent {np.mean(stats['ent']):.2f} bc {np.mean(stats['bc']):.2f}x{bc_w():.2f} time {np.mean(stats['bt']):.2f}x{max(bc_w(), a.bc_timing):.2f} vl {np.mean(stats['vl']):.3f} kl {np.mean(stats['kl']):.4f}", flush=True)
            if len(rc) >= 200 and win >= a.promote and meta["grade"] < 4.3:
                meta["grade"] = round(min(4.3, meta["grade"] + a.step), 2)
                meta.setdefault("promoted", {})[str(meta["grade"])] = meta["steps"]
                W.set_cfg(cfg()); rec_cpu.clear()
                print(f"PROMOTED: CPU opponents now grade {meta['grade'] - a.span:.2f}..{meta['grade']:.2f}", flush=True)
    finally:
        if fut is not None:
            fut.result(); meta["it"] += 1; save(ck_path, net, opt, meta)
        W.close()


if __name__ == "__main__":
    main()
