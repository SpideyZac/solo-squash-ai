import base64, json, os, subprocess, sys, threading, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(ROOT, "sim", "worker.mjs")
CPU, POLICY = 0, 1


def unpack(s, n):
    return np.frombuffer(base64.b64decode(s), np.float32).reshape(n, -1)


class Workers:
    def __init__(self, workers, per, cfg, modes):
        self.per, self.W = per, workers
        self.procs = [subprocess.Popen(["node", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True, bufsize=1, cwd=ROOT) for _ in range(workers)]
        for p in self.procs: threading.Thread(target=self._err, args=(p,), daemon=True).start()
        modes = list(modes)
        rs = self._all([{"cmd": "make", "modes": modes[i * per:(i + 1) * per], "cfg": cfg} for i in range(workers)])
        self.names, self.heads = rs[0]["names"], rs[0]["heads"]
        self.dim, self.n = len(self.names), workers * per
        self.obs = np.concatenate([unpack(r["obs"], 2 * per) for r in rs])
        self.mode = np.array([m for r in rs for m in r["mode"]])

    def _err(self, p):
        for line in p.stderr:
            if line.strip(): print("[sim]", line.rstrip(), file=sys.stderr, flush=True)

    def _all(self, msgs):
        for p, m in zip(self.procs, msgs): p.stdin.write(json.dumps(m) + "\n"); p.stdin.flush()
        out = []
        for p in self.procs:
            line = p.stdout.readline()
            if not line: raise RuntimeError("sim worker died")
            r = json.loads(line)
            if "err" in r: raise RuntimeError("sim worker: " + r["err"])
            out.append(r)
        return out

    def set_cfg(self, cfg):
        self._all([{"cmd": "cfg", "cfg": cfg}] * self.W)

    def step(self, act, nxt, skip=12):
        act, nxt, P = np.asarray(act).tolist(), np.asarray(nxt).tolist(), self.per
        rs = self._all([{"cmd": "step", "act": act[i * 2 * P:(i + 1) * 2 * P], "next": nxt[i * P:(i + 1) * P], "skip": skip} for i in range(self.W)])
        self.obs = np.concatenate([unpack(r["obs"], 2 * P) for r in rs])
        self.mode = np.array([m for r in rs for m in r["mode"]])
        rew = np.array([x for r in rs for x in r["rew"]], np.float32)
        done = np.array([x for r in rs for x in r["done"]], bool)
        info = [x for r in rs for x in r["info"]]
        return self.obs, rew, done, info

    def close(self):
        for p in self.procs:
            try: p.stdin.write('{"cmd":"close"}\n'); p.stdin.flush()
            except Exception: pass
        for p in self.procs:
            try: p.wait(timeout=10)
            except Exception: p.kill()


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d)); self.register_buffer("var", torch.ones(d)); self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        m, v, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d, tot = m - self.mean, self.count + n
        self.mean += d * n / tot
        self.var.copy_((self.var * self.count + v * n + d * d * self.count * n / tot) / tot)
        self.count.fill_(tot)

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10, 10)


def head_sizes(heads):
    return [len(h["opts"]) for h in heads]


def head_bias(heads):
    b = []
    for h in heads:
        n = len(h["opts"])
        b += [0.0] * n if n == 3 else [0.0] + [-2.0] * (n - 1)
    return torch.tensor(b)


class Net(nn.Module):
    def __init__(self, names, heads, hidden=256):
        super().__init__()
        self.names, self.heads, self.hidden = list(names), [dict(h) for h in heads], hidden
        self.sizes = head_sizes(heads)
        d = len(names)
        self.norm = Norm(d)
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.lstm = nn.LSTMCell(hidden, hidden)
        self.pi = nn.Linear(hidden, sum(self.sizes))
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        with torch.no_grad(): self.pi.bias.copy_(head_bias(heads))

    def init_state(self, n, device="cpu"):
        return torch.zeros(n, self.hidden, device=device), torch.zeros(n, self.hidden, device=device)

    def step(self, x, state, start):
        h, c = state
        keep = (1 - start.float()).unsqueeze(-1)
        h, c = self.lstm(self.enc(self.norm(x)), (h * keep, c * keep))
        return self.pi(h), self.v(h).squeeze(-1), (h, c)

    def seq(self, x, state, starts):
        logits, values = [], []
        for t in range(x.shape[0]):
            l, v, state = self.step(x[t], state, starts[t])
            logits.append(l); values.append(v)
        return torch.stack(logits), torch.stack(values)

    def dist(self, logits):
        return [torch.distributions.Categorical(logits=l) for l in torch.split(logits, self.sizes, -1)]

    def sample(self, logits, greedy=False):
        ds = self.dist(logits)
        a = torch.stack([d.probs.argmax(-1) if greedy else d.sample() for d in ds], -1)
        return a, sum(d.log_prob(a[..., i]) for i, d in enumerate(ds))

    def evaluate(self, logits, a):
        ds = self.dist(logits)
        return sum(d.log_prob(a[..., i]) for i, d in enumerate(ds)), sum(d.entropy() for d in ds)


def head_keys(heads):
    return [(h["name"], o) for h in heads for o in h["opts"]]


def describe_change(old_names, old_heads, names, heads):
    add = [n for n in names if n not in old_names]; rem = [n for n in old_names if n not in names]
    ok, nk = head_keys(old_heads), head_keys(heads)
    aadd = [f"{a}={b}" for a, b in nk if (a, b) not in ok]; arem = [f"{a}={b}" for a, b in ok if (a, b) not in nk]
    if not (add or rem or aadd or arem) and old_names == names and ok == nk: return None
    return f"obs {len(old_names)} -> {len(names)} (added {add or '-'} removed {rem or '-'}), actions {len(ok)} -> {len(nk)} (added {aadd or '-'} removed {arem or '-'})"


def migrate(sd, old_names, old_heads, names, heads, hidden):
    net = Net(names, heads, hidden)
    new = net.state_dict()
    at = {n: i for i, n in enumerate(old_names)}
    cols = torch.tensor([at.get(n, -1) for n in names])
    have = cols >= 0
    ok = {k: i for i, k in enumerate(head_keys(old_heads))}
    rows = torch.tensor([ok.get(k, -1) for k in head_keys(heads)])
    hr = rows >= 0
    for k, t in new.items():
        if k not in sd: continue
        u = sd[k].to(t.dtype)
        if k in ("norm.mean", "norm.var"):
            t[have] = u[cols[have]]
        elif k == "norm.count":
            t.copy_(torch.clamp(u, max=1e5))
        elif k == "enc.0.weight":
            t.zero_(); t[:, have] = u[:, cols[have]]
        elif k == "pi.weight":
            t.zero_(); t[hr] = u[rows[hr]]
        elif k == "pi.bias":
            t[hr] = u[rows[hr]]
        elif u.shape == t.shape:
            t.copy_(u)
        else:
            raise SystemExit(f"can't migrate {k}: {tuple(u.shape)} -> {tuple(t.shape)} (hidden size changed: retrain)")
    return new


def save(path, net, opt, meta, pool=None):
    tmp = path + ".part"
    torch.save({"net": net.state_dict(), "opt": opt.state_dict() if opt else None, "names": net.names, "heads": net.heads, "hidden": net.hidden, "meta": meta}, tmp)
    for k in range(40):
        try: return os.replace(tmp, path)
        except PermissionError:
            if k == 39: print(f"save skipped: {path} is held open by another process", flush=True)
            else: time.sleep(0.25)


def load(path, device="cpu", names=None, heads=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd, on, oh = ck["net"], ck["names"], ck["heads"]
    names, heads = names or on, heads or oh
    ck["changed"] = describe_change(on, oh, names, heads)
    if ck["changed"]: sd = migrate(sd, on, oh, names, heads, ck["hidden"])
    net = Net(names, heads, ck["hidden"])
    net.load_state_dict(sd)
    return net.to(device), ck


def adopt(entry, names, heads, hidden):
    if entry["names"] == names and entry["heads"] == heads: return entry["sd"]
    return migrate(entry["sd"], entry["names"], entry["heads"], names, heads, hidden)
