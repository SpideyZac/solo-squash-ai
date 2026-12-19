import base64, json, os, subprocess, sys, threading
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(ROOT, "sim", "worker.mjs")


def unpack(s, n):
    return np.frombuffer(base64.b64decode(s), np.float32).reshape(n, -1)


class Workers:
    def __init__(self, workers, per, opp, auto_lunge=False):
        self.per = per
        self.procs = [subprocess.Popen(["node", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True, bufsize=1, cwd=ROOT) for _ in range(workers)]
        for p in self.procs: threading.Thread(target=self._err, args=(p,), daemon=True).start()
        rs = self._all([{"cmd": "make", "n": per, "opp": opp, "autoLunge": auto_lunge}] * workers)
        self.dim, self.heads = rs[0]["dim"], rs[0]["heads"]
        self.n = workers * per
        self.obs = np.concatenate([unpack(r["obs"], per) for r in rs])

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

    def set_opp(self, opp):
        self._all([{"cmd": "opp", "opp": opp}] * len(self.procs))

    def step(self, act, skip=12):
        act = np.asarray(act).tolist()
        rs = self._all([{"cmd": "step", "act": act[i * self.per:(i + 1) * self.per], "skip": skip} for i in range(len(self.procs))])
        self.obs = np.concatenate([unpack(r["obs"], self.per) for r in rs])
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


class Net(nn.Module):
    def __init__(self, dim, heads, hidden=256):
        super().__init__()
        self.dim, self.heads, self.hidden = dim, list(heads), hidden
        self.norm = Norm(dim)
        self.enc = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.lstm = nn.LSTMCell(hidden, hidden)
        self.pi = nn.Linear(hidden, sum(heads))
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01); nn.init.zeros_(self.pi.bias)
        with torch.no_grad():
            off = 0
            for n in heads:
                if n == 2: self.pi.bias[off + 1] = -2.0
                elif n > 3: self.pi.bias[off + 1:off + n] = -2.0
                off += n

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
        return [torch.distributions.Categorical(logits=l) for l in torch.split(logits, self.heads, -1)]

    def sample(self, logits, greedy=False):
        ds = self.dist(logits)
        a = torch.stack([d.probs.argmax(-1) if greedy else d.sample() for d in ds], -1)
        return a, sum(d.log_prob(a[..., i]) for i, d in enumerate(ds))

    def evaluate(self, logits, a):
        ds = self.dist(logits)
        return sum(d.log_prob(a[..., i]) for i, d in enumerate(ds)), sum(d.entropy() for d in ds)


def save(path, net, opt, meta):
    tmp = path + ".part"
    torch.save({"net": net.state_dict(), "opt": opt.state_dict() if opt else None, "dim": net.dim, "heads": net.heads, "hidden": net.hidden, "meta": meta}, tmp)
    os.replace(tmp, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = Net(ck["dim"], ck["heads"], ck["hidden"]).to(device)
    net.load_state_dict(ck["net"])
    return net, ck
