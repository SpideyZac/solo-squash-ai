import argparse, collections, os
import numpy as np
import torch
from common import Workers, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/main/ckpt.pt")
    ap.add_argument("--grade", type=float, default=None, help="opponent grade (default: the checkpoint's current grade)")
    ap.add_argument("--rivals", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=24, help="matches")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2 - 1))
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--skip", type=int, default=12)
    ap.add_argument("--auto-lunge", action="store_true")
    ap.add_argument("--greedy", action="store_true")
    a = ap.parse_args()
    net, ck = load(a.ckpt)
    net.eval()
    g = a.grade if a.grade is not None else ck["meta"].get("grade", 0.0)
    W = Workers(a.workers, a.per, {"grade": [g, g], "rivals": a.rivals}, a.auto_lunge)
    state, start, eps = net.init_state(W.n), torch.ones(W.n), []
    with torch.no_grad():
        while len(eps) < a.n:
            logits, _, state = net.step(torch.as_tensor(W.obs), state, start)
            act, _ = net.sample(logits, a.greedy)
            _, _, done, info = W.step(act.numpy(), a.skip)
            start = torch.as_tensor(done, dtype=torch.float32)
            eps += [i for i in info if i]
    W.close()
    eps = eps[:a.n]
    w = np.mean([e["win"] > 0 for e in eps])
    print(f"{a.ckpt} ({ck['meta'].get('steps', 0)} steps) vs grade {g:.2f}, {len(eps)} matches: win {w:.0%} "
          f"pt-diff {np.mean([e['score'][0] - e['score'][1] for e in eps]):+.1f} hits/match {np.mean([e['strikes'][0] for e in eps]):.1f} "
          f"keys/s {np.mean([e['events'] / (e['ticks'] / 240) for e in eps]):.1f}")
    lab = collections.Counter()
    for e in eps: lab.update(e["labels"])
    tot = sum(lab.values()) or 1
    print("  stroke timing: " + " ".join(f"{k} {v / tot:.0%}" for k, v in lab.most_common()))
    lat = np.array([x for e in eps for x in e["react"]])
    if len(lat): print(f"  first move after opponent's stroke, ms: p10 {np.percentile(lat, 10):.0f} median {np.median(lat):.0f} min {lat.min():.0f} (n {len(lat)})")


if __name__ == "__main__":
    main()
