import argparse, base64, getpass, hashlib, os, socket, time
from playwright.sync_api import sync_playwright
from common import ROOT, load

ap = argparse.ArgumentParser(description="Watch the policy play the game's CPU in a real browser on solosquash.com")
ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "main", "policy.pt"), help="local policy (ignored with --remote)")
ap.add_argument("--remote", default=os.environ.get("SQ_REMOTE"), help="training PC's policy.pt over SSH, user@host:path (or set SQ_REMOTE)")
ap.add_argument("--poll", type=float, default=30, help="seconds between --remote fetches")
ap.add_argument("--greedy", action="store_true", help="always the most likely action (default: sample, as in training)")
ap.add_argument("--headless", action="store_true")
a = ap.parse_args()

HOOK = open(os.path.join(ROOT, "sim", "agent.mjs")).read().replace("export function makeAgent", "function makeAgent") + "\n" + open(os.path.join(ROOT, "sim", "watch_hook.js")).read()
KEYS = ["norm.mean", "norm.var", "enc.0.weight", "enc.0.bias", "enc.2.weight", "enc.2.bias", "lstm.weight_ih", "lstm.weight_hh", "lstm.bias_ih", "lstm.bias_hh", "pi.weight", "pi.bias"]
local = os.path.join(ROOT, "runs", "watch", "policy.pt") if a.remote else a.ckpt
sftp, fetched = [None], [0.0, None]
if a.remote:
    ruser, _, rest = a.remote.partition("@"); rhost, _, rpath = rest.partition(":")
    rpath = rpath.replace("\\", "/")
    rpass = getpass.getpass(f"SSH password for {ruser}@{rhost}: ")
    os.makedirs(os.path.dirname(local), exist_ok=True)


def fetch():
    if not a.remote or time.time() - fetched[0] < a.poll: return
    fetched[0] = time.time()
    try:
        if sftp[0] is None:
            import paramiko
            c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(socket.getaddrinfo(rhost, 22, socket.AF_INET)[0][4][0], username=ruser, password=rpass, timeout=10)
            sftp[0] = c.open_sftp()
        sftp[0].get(rpath, local + ".part")
    except Exception as e:
        sftp[0] = None; print("fetch skipped:", str(e)[:100]); return
    h = hashlib.sha256(open(local + ".part", "rb").read()).hexdigest()
    if h != fetched[1]: os.replace(local + ".part", local); fetched[1] = h


def export(names, heads):
    net, ck = load(local, names=names, heads=heads)
    if ck["changed"]: print("policy migrated to this game version:", ck["changed"])
    sd = net.state_dict()
    m = ck.get("meta") or {}
    print(time.strftime("%H:%M:%S"), f"policy loaded: {m.get('steps', 0)} steps, it {m.get('it', 0)}, CPU grade {m.get('grade', 0):.2f}")
    return {"hidden": net.hidden, "sizes": net.sizes, "w": {k: base64.b64encode(sd[k].float().contiguous().numpy().tobytes()).decode() for k in KEYS}}


with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(os.path.join(ROOT, "runs", "browser"), headless=a.headless, no_viewport=True, bypass_csp=True)
    pg = ctx.pages[0] if ctx.pages else ctx.new_page()
    pg.on("pageerror", lambda e: print("PAGEERR", str(e)[:200]))
    pg.goto("https://solosquash.com/", wait_until="commit", timeout=120000)
    print("Start a single player match (Play > Single player match). The AI plays you, the near player, against the CPU.")
    print("Keep your hands off the keyboard while it plays. Online matches are never driven. Ctrl+C to quit.")
    seen, spec = None, None
    try:
        while True:
            try:
                fetch()
                if not pg.evaluate("!!window.__sqAI"):
                    if not pg.evaluate("!!(window.SQUASH && window.SQUASH.app && window.SQ && window.SQ.Keys)"):
                        time.sleep(1); continue
                    pg.add_script_tag(content=HOOK)
                    spec, seen = pg.evaluate("[__sqAI.names, __sqAI.heads]"), None
                    pg.evaluate("g => { __sqAI.greedy = g }", a.greedy)
                if os.path.exists(local) and os.path.getmtime(local) != seen:
                    seen = os.path.getmtime(local)
                    pg.evaluate("p => __sqAI.load(p)", export(*spec))
                for line in pg.evaluate("__sqAI.log.splice(0)"): print(time.strftime("%H:%M:%S"), line)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print("page changed, re-attaching:", str(e).splitlines()[0][:120]); time.sleep(1.5)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    ctx.close()
