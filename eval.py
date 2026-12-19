import argparse, collections, os
import numpy as np
import torch
from common import CPU, POLICY, Workers, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/main/ckpt.pt")
    ap.add_argument("--vs", default="cpu", help="cpu, or a second checkpoint path to play against")
    ap.add_argument("--grade", type=float, default=None, help="CPU grade (default: the checkpoint's current grade)")
    ap.add_argument("--rivals", type=float, default=0.0)
    ap.add_argument("--ping", default="10,200")
    ap.add_argument("--offline", type=float, default=0.15)
    ap.add_argument("--n", type=int, default=24, help="matches")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2 - 1))
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--skip", type=int, default=12)
    ap.add_argument("--auto-lunge", action="store_true")
    ap.add_argument("--greedy", action="store_true")
    a = ap.parse_args()
    meta = torch.load(a.ckpt, map_location="cpu", weights_only=False)["meta"]
    g = a.grade if a.grade is not None else meta.get("grade", 0.0)
    mode = CPU if a.vs == "cpu" else POLICY
    cfg = {"opp": {"grade": [g, g], "rivals": a.rivals}, "autoLunge": a.auto_lunge, "offline": a.offline, "ping": [float(x) for x in a.ping.split(",")]}
    W = Workers(a.workers, a.per, cfg, [mode] * (a.workers * a.per))
    net, ck = load(a.ckpt, names=W.names, heads=W.heads)
    opp = load(a.vs, names=W.names, heads=W.heads)[0] if mode == POLICY else None
    if ck["changed"]: print("checkpoint migrated:", ck["changed"])
    R = 2 * W.n
    state, ostate, start, eps = net.init_state(R), net.init_state(R), torch.ones(R), []
    with torch.no_grad():
        while len(eps) < a.n:
            x = torch.as_tensor(W.obs)
            logits, _, state = net.step(x, state, start)
            act, _ = net.sample(logits, a.greedy)
            if opp is not None:
                lo, _, ostate = opp.step(x, ostate, start)
                act[1::2] = opp.sample(lo, a.greedy)[0][1::2]
            _, _, done, info = W.step(act.numpy(), [mode] * W.n, a.skip)
            start = torch.as_tensor(np.repeat(done, 2), dtype=torch.float32)
            eps += [i for i in info if i]
    W.close()
    eps = eps[:a.n]
    w = np.mean([e["win"] > 0 for e in eps])
    vs = f"CPU grade {g:.2f}" if mode == CPU else a.vs
    print(f"{a.ckpt} ({meta.get('steps', 0)} steps) vs {vs}, {len(eps)} matches: win {w:.0%} "
          f"pt-diff {np.mean([e['score'][0] - e['score'][1] for e in eps]):+.1f} hits/match {np.mean([e['seats'][0]['strikes'] for e in eps]):.1f} "
          f"keys/s {np.mean([e['seats'][0]['events'] / (e['ticks'] / 240) for e in eps]):.1f}")
    lab = collections.Counter()
    for e in eps: lab.update(e["seats"][0]["labels"])
    tot = sum(lab.values()) or 1
    print("  stroke timing: " + " ".join(f"{k} {v / tot:.0%}" for k, v in lab.most_common()))
    lat = np.array([x for e in eps for x in e["seats"][0]["react"]])
    if len(lat): print(f"  first move after opponent's stroke, ms: p10 {np.percentile(lat, 10):.0f} median {np.median(lat):.0f} min {lat.min():.0f} (n {len(lat)})")
    for lo_, hi_ in ((0, 1), (1, 80), (80, 140), (140, 201)):
        sub = [e for e in eps if lo_ <= e["ping"] < hi_]
        if sub: print(f"  ping {lo_}-{hi_ - 1} ms: {len(sub)} matches, win {np.mean([e['win'] > 0 for e in sub]):.0%}")


if __name__ == "__main__":
    main()
