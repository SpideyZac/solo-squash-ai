import argparse, difflib, hashlib, json, os, re, shutil, subprocess, sys, time, urllib.request

SITE = "https://solosquash.com/"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "game")
UA = {"User-Agent": "Mozilla/5.0 (snapshot script)"}
BROWSER = re.compile(r"\b(document|navigator|THREE|requestAnimationFrame|HTMLElement|AudioContext)\b")


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def pull():
    new = os.path.join(ROOT, "new")
    shutil.rmtree(new, ignore_errors=True); os.makedirs(new)
    html = get(SITE).decode("utf8")
    open(os.path.join(new, "index.html"), "w", encoding="utf8").write(html)
    order = re.findall(r'<script[^>]*\bsrc="([^"]+\.js)"', html)
    man = {}
    for f in order:
        try: data = get(SITE + f)
        except Exception as e: print("skip", f, str(e)[:80]); continue
        p = os.path.join(new, f); os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(data)
        man[f] = hashlib.sha256(data).hexdigest()
    json.dump({"order": order, "sha256": man}, open(os.path.join(new, "manifest.json"), "w"), indent=1)
    cur = os.path.join(ROOT, "current")
    if os.path.exists(cur):
        old = json.load(open(os.path.join(cur, "manifest.json")))
        if old["sha256"] == man and old["order"] == order:
            shutil.rmtree(new); print(f"no change ({len(man)} files)")
            if not os.path.exists(os.path.join(cur, "sim.json")): build()
            return
        shutil.rmtree(os.path.join(ROOT, "prev"), ignore_errors=True)
        os.replace(cur, os.path.join(ROOT, "prev"))
    os.replace(new, cur)
    open(os.path.join(cur, "pulled.txt"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"saved {len(man)} files to game/current")
    build()
    if os.path.exists(os.path.join(ROOT, "prev")): diff()
    if shutil.which("codegraph"): subprocess.run(["codegraph", "sync", os.path.dirname(ROOT)], check=False)


def build():
    cur = os.path.join(ROOT, "current")
    man = json.load(open(os.path.join(cur, "manifest.json")))
    sim = [f for f in man["order"] if f in man["sha256"] and not BROWSER.search(open(os.path.join(cur, f), encoding="utf8", errors="replace").read())]
    json.dump(sim, open(os.path.join(cur, "sim.json"), "w"), indent=1)
    print(f"{len(sim)} of {len(man['order'])} scripts have no browser globals -> game/current/sim.json")


def diff():
    prev, cur = os.path.join(ROOT, "prev"), os.path.join(ROOT, "current")
    if not os.path.exists(prev): sys.exit("no game/prev yet: pull twice across a game update")
    mp, mc = json.load(open(os.path.join(prev, "manifest.json"))), json.load(open(os.path.join(cur, "manifest.json")))
    sp = json.load(open(os.path.join(cur, "sim.json")))
    dd = os.path.join(ROOT, "diff"); shutil.rmtree(dd, ignore_errors=True); os.makedirs(dd)
    when = lambda d: open(os.path.join(d, "pulled.txt")).read() if os.path.exists(os.path.join(d, "pulled.txt")) else "?"
    out = [f"# game diff: prev ({when(prev)}) -> current ({when(cur)})", ""]
    a, b = set(mp["sha256"]), set(mc["sha256"])
    if b - a: out.append("new files: " + ", ".join(sorted(b - a)))
    if a - b: out.append("removed files: " + ", ".join(sorted(a - b)))
    if mp["order"] != mc["order"]: out.append("script order changed")
    rd = lambda d, f: open(os.path.join(d, f), encoding="utf8", errors="replace").read().splitlines()
    for f in mc["order"]:
        if f not in a or mp["sha256"][f] == mc["sha256"].get(f) or f.startswith("vendor/"): continue
        ud = list(difflib.unified_diff(rd(prev, f), rd(cur, f), "prev/" + f, "current/" + f, n=2, lineterm=""))
        n = sum(1 for l in ud if l[:1] in "+-" and l[:3] not in ("+++", "---"))
        open(os.path.join(dd, f.replace("/", "_") + ".diff"), "w", encoding="utf8").write("\n".join(ud))
        out.append(f"{'SIM ' if f in sp else ''}{f}: {n} changed lines -> game/diff/{f.replace('/', '_')}.diff")
    open(os.path.join(ROOT, "diff.md"), "w", encoding="utf8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pull", "build", "diff"])
    x = ap.parse_args()
    {"pull": pull, "build": build, "diff": diff}[x.cmd]()
