import argparse, collections, json, os, time
import numpy as np
import torch
from common import Workers, Net, save, load


def main():
    cpus = os.cpu_count() or 4
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, cpus // 2 - 1), help="node sim processes")
    ap.add_argument("--per", type=int, default=4, help="matches per worker")
    ap.add_argument("--grade", type=float, default=-1.0, help="starting opponent grade (game scale: -0.75 starter, 0 beginner, 1 club, 2 strong, 3 pro, 4.3 best)")
    ap.add_argument("--span", type=float, default=0.75, help="opponents are drawn from [grade - span, grade]")
    ap.add_argument("--rivals", type=float, default=0.3, help="share of matches vs a named rival in that grade range (own style and signature)")
    ap.add_argument("--promote", type=float, default=0.6, help="raise the grade by --step once the win rate over the last 200 matches reaches this")
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--skip", type=int, default=12, help="sim ticks (240 Hz) per decision: 12 = 50 ms")
    ap.add_argument("--auto-lunge", action="store_true", help="allow Auto-lunge (ranked allows it; off by default)")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=min(8, cpus))
    ap.add_argument("--T", type=int, default=128, help="rollout steps per env")
    ap.add_argument("--L", type=int, default=32, help="BPTT chunk length")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=16, help="sequences per minibatch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    a = ap.parse_args()
    assert a.T % a.L == 0
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    ck_path = os.path.join(a.out, "ckpt.pt")
    dev = torch.device(a.device)

    meta = {"steps": 0, "episodes": 0, "grade": a.grade}
    if a.resume and os.path.exists(ck_path): meta["grade"] = (torch.load(ck_path, map_location="cpu", weights_only=False).get("meta") or {}).get("grade", a.grade)
    opp = lambda g: {"grade": [g - a.span, g], "rivals": a.rivals}
    W = Workers(a.workers, a.per, opp(meta["grade"]), a.auto_lunge)
    N = W.n
    if a.resume and os.path.exists(ck_path):
        net, ck = load(ck_path, dev)
        if ck["dim"] != W.dim or ck["heads"] != W.heads: raise SystemExit(f"checkpoint obs/heads ({ck['dim']}, {ck['heads']}) != sim ({W.dim}, {W.heads}): retrain without --resume")
        opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
        if ck.get("opt"): opt.load_state_dict(ck["opt"])
        meta.update(ck.get("meta") or {})
        print(f"resumed {ck_path} at {meta['steps']} steps", flush=True)
    else:
        net = Net(W.dim, W.heads).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    print(f"workers={a.workers} envs={N} obs={W.dim} heads={W.heads} device={dev} grade={meta['grade']:.2f} auto_lunge={a.auto_lunge}", flush=True)

    H = len(W.heads)
    state = net.init_state(N, dev)
    start = torch.ones(N, device=dev)
    recent = collections.deque(maxlen=200)
    t0 = time.time(); it = 0
    try:
        while time.time() - t0 < a.minutes * 60:
            obs_b = torch.zeros(a.T, N, W.dim, device=dev); act_b = torch.zeros(a.T, N, H, dtype=torch.long, device=dev)
            lp_b = torch.zeros(a.T, N, device=dev); v_b = torch.zeros(a.T, N, device=dev); r_b = torch.zeros(a.T, N, device=dev)
            st_b = torch.zeros(a.T, N, device=dev); d_b = torch.zeros(a.T, N, device=dev)
            h0 = []
            tr = time.time()
            with torch.no_grad():
                for t in range(a.T):
                    if t % a.L == 0: h0.append((state[0].clone(), state[1].clone()))
                    x = torch.as_tensor(W.obs, device=dev)
                    logits, v, state = net.step(x, state, start)
                    act, lp = net.sample(logits)
                    _, rew, done, info = W.step(act.cpu().numpy(), a.skip)
                    obs_b[t], act_b[t], lp_b[t], v_b[t], st_b[t] = x, act, lp, v, start
                    r_b[t] = torch.as_tensor(rew, device=dev); d_b[t] = torch.as_tensor(done, dtype=torch.float32, device=dev)
                    start = d_b[t].clone()
                    for i in info:
                        if i: recent.append(i); meta["episodes"] += 1
                _, last_v, _ = net.step(torch.as_tensor(W.obs, device=dev), state, start)
                adv = torch.zeros_like(r_b); g = torch.zeros(N, device=dev)
                for t in reversed(range(a.T)):
                    nv = last_v if t == a.T - 1 else v_b[t + 1]
                    nd = 1 - d_b[t]
                    g = r_b[t] + a.gamma * nv * nd - v_b[t] + a.gamma * a.lam * nd * g
                    adv[t] = g
                ret = adv + v_b
            roll_s = time.time() - tr

            C = a.T // a.L
            seq = lambda z: z.reshape(C, a.L, N, *z.shape[2:]).transpose(0, 1).reshape(a.L, C * N, *z.shape[2:])
            O, A, LP, ADV, RET, ST = map(seq, (obs_b, act_b, lp_b, adv, ret, st_b))
            hh = torch.stack([h for h, _ in h0]).reshape(C * N, -1); cc = torch.stack([c for _, c in h0]).reshape(C * N, -1)
            stats = collections.defaultdict(list)
            for _ in range(a.epochs):
                for idx in torch.randperm(C * N, device=dev).split(a.chunks):
                    logits, v = net.seq(O[:, idx], (hh[idx], cc[idx]), ST[:, idx])
                    lp, ent = net.evaluate(logits, A[:, idx])
                    ad = ADV[:, idx]; ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    ratio = torch.exp(lp - LP[:, idx])
                    pl = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
                    vl = 0.5 * ((v - RET[:, idx]) ** 2).mean()
                    loss = pl + 0.5 * vl - a.ent * ent.mean()
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                    stats["pl"].append(pl.item()); stats["vl"].append(vl.item()); stats["ent"].append(ent.mean().item())
                    stats["kl"].append((LP[:, idx] - lp).mean().item())
            net.norm.update(obs_b.reshape(-1, W.dim))
            it += 1; meta["steps"] += a.T * N
            save(ck_path, net, opt, meta)

            rec = list(recent)
            win = np.mean([e["win"] > 0 for e in rec]) if rec else 0
            sc = np.mean([(e["score"][0] - e["score"][1]) for e in rec]) if rec else 0
            kps = np.mean([e["events"] / (e["ticks"] / 240) for e in rec]) if rec else 0
            hits = np.mean([e["strikes"][0] for e in rec]) if rec else 0
            lab = collections.Counter()
            for e in rec: lab.update(e["labels"])
            tot = sum(lab.values()) or 1
            lat = [x for e in rec for x in e["react"]]
            rt = f"{np.percentile(lat, 10):.0f}/{np.median(lat):.0f}" if lat else "-"
            print(f"[{(time.time() - t0) / 60:.1f} min] it {it} steps {meta['steps']} eps {meta['episodes']} | {a.T * N / roll_s:.0f} dec/s | "
                  f"grade {meta['grade']:.2f} (last {len(rec)}): win {win:.0%} pt-diff {sc:+.1f} hits/match {hits:.1f} keys/s {kps:.1f} react p10/med {rt} ms | "
                  f"timing " + " ".join(f"{k}:{v / tot:.0%}" for k, v in lab.most_common(4)) + " | "
                  f"ent {np.mean(stats['ent']):.2f} vl {np.mean(stats['vl']):.3f} kl {np.mean(stats['kl']):.4f}", flush=True)
            if len(rec) >= 200 and win >= a.promote and meta["grade"] < 4.3:
                meta["grade"] = round(min(4.3, meta["grade"] + a.step), 2)
                meta.setdefault("promoted", {})[str(meta["grade"])] = meta["steps"]
                W.set_opp(opp(meta["grade"])); recent.clear()
                save(ck_path, net, opt, meta)
                print(f"PROMOTED: opponents now grade {meta['grade'] - a.span:.2f}..{meta['grade']:.2f}", flush=True)
    finally:
        W.close()


if __name__ == "__main__":
    main()
