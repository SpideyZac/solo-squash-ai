import base64, json, math, os, subprocess, sys, threading, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(ROOT, "sim", "worker.mjs")
CPU, POLICY = 0, 1
TEACH = 7  # worker teach(): labels for heads move_x, move_z, shot (0 none, 1 any key), shift, space, let, when; -1 = no label
# Play never picks an option under this chance (its head renormalized over the rest; the likeliest always stays). A person
# doesn't hit Shift by accident: at 20 decisions/s the 0.1% stray presses added up, and sampling everything won 41% where
# greedy won 79% (grade 1.75); a 3% cut won 56%, 10% won 67%. The variety left comes from the options above it and the per-match human model.
# PPO's logprobs stay those of the whole distribution (slightly off-policy, like the one-update-behind actor).
CUT = 0.1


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
        self.teach = np.array([x for r in rs for x in r["teach"]], np.int64).reshape(-1, TEACH)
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
        self.teach = np.array([x for r in rs for x in r["teach"]], np.int64).reshape(-1, TEACH)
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
        return sample_heads(logits, self.sizes, greedy)

    def evaluate(self, logits, a):
        ds = self.dist(logits)
        return sum(d.log_prob(a[..., i]) for i, d in enumerate(ds)), sum(d.entropy() for d in ds)

    def imitate(self, logits, y, feet=1.0):
        """Cross-entropy toward the teacher's labels y [..., TEACH] (worker teach()); -1 = none. feet scales the move heads' part
        (train.py --bc-feet). Returns (feet/buttons/let, timing):
        timing is the shot head as key or no key (the log of the whole chance of some key, or of option 0) plus the when head."""
        ls = torch.split(logits, self.sizes, -1)
        ce = lambda i: -torch.log_softmax(ls[i], -1).gather(-1, y[..., i].clamp(min=0).unsqueeze(-1)).squeeze(-1) * (y[..., i] >= 0)
        rest = feet * (ce(0) + ce(1)) + sum(ce(i) for i in (3, 4, 5))
        s = torch.log_softmax(ls[2], -1)
        key = torch.logsumexp(s[..., 1:], -1)
        timing = -torch.where(y[..., 2] == 1, key, s[..., 0]) * (y[..., 2] >= 0) + ce(6)
        return rest, timing


def sample_heads(logits, sizes, greedy=False):
    """Returns (actions, logprob under the whole distribution). Sampling drops options under CUT (see there)."""
    acts, lp = [], 0
    for l in torch.split(logits, sizes, -1):
        ls = torch.log_softmax(l, -1)
        cut = ls if CUT <= 0 else ls.masked_fill((ls < math.log(CUT)) & (ls < ls.max(-1, keepdim=True).values), -1e9)
        a = ls.argmax(-1) if greedy else (cut - torch.log(-torch.log(torch.rand_like(ls).clamp_(1e-10, 1.0)))).argmax(-1)
        acts.append(a); lp = lp + ls.gather(-1, a.unsqueeze(-1)).squeeze(-1)
    return torch.stack(acts, -1), lp


class Bank:
    KEYS = ["norm.mean", "norm.var", "enc.0.weight", "enc.0.bias", "enc.2.weight", "enc.2.bias",
            "lstm.weight_ih", "lstm.weight_hh", "lstm.bias_ih", "lstm.bias_hh", "pi.weight", "pi.bias"]

    def __init__(self, pool, sizes, dev):
        self.at = {p["id"]: k for k, p in enumerate(pool)}
        self.sizes = sizes
        self.w = {k: torch.stack([p["sd"][k].float() for p in pool]).to(dev) for k in self.KEYS} if pool else {}

    def step(self, x, h, c, start, k):
        u, g = np.unique(k, return_inverse=True)
        order = np.argsort(g, kind="stable"); pos = np.empty_like(order)
        cnt = np.bincount(g); pos[order] = np.arange(len(g)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        dev = x.device
        G, P, U = torch.as_tensor(g, device=dev), torch.as_tensor(pos, device=dev), torch.as_tensor(u, device=dev)
        pad = lambda v: v.new_zeros(len(u), int(cnt.max()), v.shape[-1]).index_put_((G, P), v)
        w = {n: t[U] for n, t in self.w.items()}
        lin = lambda W, b, v: torch.baddbmm(w[b].unsqueeze(1), v, w[W].transpose(1, 2))
        keep = (1 - start).unsqueeze(-1)
        X, Hh, Cc = pad(x), pad(h * keep), pad(c * keep)
        z = ((X - w["norm.mean"].unsqueeze(1)) / torch.sqrt(w["norm.var"].unsqueeze(1) + 1e-8)).clamp(-10, 10)
        e = torch.tanh(lin("enc.2.weight", "enc.2.bias", torch.tanh(lin("enc.0.weight", "enc.0.bias", z))))
        gt = lin("lstm.weight_ih", "lstm.bias_ih", e) + lin("lstm.weight_hh", "lstm.bias_hh", Hh)
        i, f, gg, o = gt.chunk(4, -1)
        Cc = torch.sigmoid(f) * Cc + torch.sigmoid(i) * torch.tanh(gg)
        Hh = torch.sigmoid(o) * torch.tanh(Cc)
        logits = lin("pi.weight", "pi.bias", Hh)[G, P]
        return sample_heads(logits, self.sizes)[0], Hh[G, P], Cc[G, P]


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
