import hashlib, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = "let s = +process.env.SEED >>> 0;\nMath.random = () => ((s = (Math.imul(s ^ (s >>> 15), 1 | s) + 0x6d2b79f5) >>> 0) / 4294967296);\nawait import('./worker.mjs');\n"


def run(seed, ahead, steps):
    p = subprocess.Popen(["node", "--input-type=module", "-e", SEED], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                         cwd=os.path.join(ROOT, "sim"), env=dict(os.environ, SEED=str(seed), SQ_AHEAD=ahead))
    def call(m):
        p.stdin.write(json.dumps(m) + "\n"); p.stdin.flush(); r = json.loads(p.stdout.readline())
        if "err" in r: sys.exit(r["err"])
        return r
    modes = [1, 1, 0, 0]
    call({"cmd": "make", "modes": modes, "cfg": {"opp": {"grade": [0, 2], "rivals": 0.3}, "autoLunge": False, "offline": 0.15, "ping": [10, 200]}})
    h, x, t0 = hashlib.sha1(), seed, time.time()
    for _ in range(steps):
        act = []
        for _ in range(8):
            x = (x * 1103515245 + 12345) & 0x7fffffff
            act.append([x % 3, (x >> 3) % 3, [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7][(x >> 6) % 13], int((x >> 10) % 20 == 0), int((x >> 15) % 20 == 0), 0])
        h.update(call({"cmd": "step", "act": act, "skip": 12, "next": modes})["obs"].encode())
    p.stdin.write('{"cmd":"close"}\n'); p.stdin.flush(); p.wait()
    return h.hexdigest(), time.time() - t0


if __name__ == "__main__":
    ok = True
    for seed in (1, 2, 3):
        (a, ta), (b, tb) = run(seed, "1", 3000), run(seed, "0", 3000)
        ok &= a == b
        print(f"seed {seed}: game planAhead {ta:.1f}s, skipped {tb:.1f}s, identical {a == b}")
    print("OK: skipping planAhead changes nothing" if ok else "DIFFERS: set SQ_AHEAD=1 in sim/worker.mjs runs until fixed")
    sys.exit(0 if ok else 1)
