"""PPO (numpy thuan, khong can torch) huan luyen chinh sach phoi hop hai tay + tranh va cham.

Chay:  python ppo_phoihop.py --iters 200 --out models/ppo_phoihop.npz
"""
import sys, os, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import env_phoihop as E

HERE = os.path.dirname(os.path.abspath(__file__))


class MLP:
    def __init__(self, sizes, rng, out_scale=0.01):
        self.W, self.b = [], []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            sc = out_scale if i == len(sizes) - 2 else np.sqrt(2.0 / a)
            self.W.append(rng.normal(0, 1, (a, b)) * sc); self.b.append(np.zeros(b))

    def forward(self, x):
        hs = [x]
        for i in range(len(self.W) - 1):
            hs.append(np.tanh(hs[-1] @ self.W[i] + self.b[i]))
        return hs[-1] @ self.W[-1] + self.b[-1], hs

    def backward(self, hs, dout):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        d = dout
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = hs[i].T @ d; gb[i] = d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * (1 - hs[i] ** 2)
        return gW, gb

    def params(self):
        return self.W + self.b


class Adam:
    def __init__(self, params, lr=3e-4):
        self.p, self.lr = params, lr
        self.m = [np.zeros_like(x) for x in params]; self.v = [np.zeros_like(x) for x in params]; self.t = 0

    def step(self, grads, clip=0.5):
        gn = np.sqrt(sum((g ** 2).sum() for g in grads))
        sc = min(1.0, clip / (gn + 1e-8))
        self.t += 1
        for i, (p, g) in enumerate(zip(self.p, grads)):
            g = g * sc
            self.m[i] = 0.9 * self.m[i] + 0.1 * g; self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t); vh = self.v[i] / (1 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


class Agent:
    def __init__(self, obs_dim, act_dim, seed=0):
        rng = np.random.default_rng(seed)
        self.pi = MLP([obs_dim, 64, 64, act_dim], rng); self.vf = MLP([obs_dim, 64, 64, 1], rng, out_scale=1.0)
        self.logstd = np.full(act_dim, -1.2)
        self.mean = np.zeros(obs_dim); self.var = np.ones(obs_dim); self.cnt = 1e-4
        self.opt = Adam(self.pi.params() + self.vf.params() + [self.logstd], lr=3e-4)

    def norm(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -8, 8)

    def update_norm(self, X):
        bm, bv, bc = X.mean(0), X.var(0), len(X)
        d = bm - self.mean; tot = self.cnt + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.cnt + bv * bc + d ** 2 * self.cnt * bc / tot) / tot; self.cnt = tot

    def act(self, obs, deterministic=False, rng=None):
        mu, _ = self.pi.forward(self.norm(obs)[None])
        mu = mu[0]
        if deterministic:
            return mu, mu
        a = mu + np.exp(self.logstd) * rng.normal(size=mu.shape)
        return a, mu

    def value(self, X):
        return self.vf.forward(self.norm(X))[0][:, 0]

    def save(self, path):
        np.savez(path, **{f'piW{i}': w for i, w in enumerate(self.pi.W)}, **{f'pib{i}': b for i, b in enumerate(self.pi.b)},
                 **{f'vfW{i}': w for i, w in enumerate(self.vf.W)}, **{f'vfb{i}': b for i, b in enumerate(self.vf.b)},
                 logstd=self.logstd, mean=self.mean, var=self.var)

    def load(self, path):
        z = np.load(path)
        for i in range(len(self.pi.W)):
            self.pi.W[i][...] = z[f'piW{i}']; self.pi.b[i][...] = z[f'pib{i}']; self.vf.W[i][...] = z[f'vfW{i}']; self.vf.b[i][...] = z[f'vfb{i}']
        self.logstd[...] = z['logstd']; self.mean = z['mean']; self.var = z['var']


def rollout(env, agent, n_steps, rng, p_cross):
    O, A, LP, R, D, V, MU = [], [], [], [], [], [], []
    infos = []
    obs = env.reset(scenario=('narrow' if rng.random() < p_cross else 'fwd'))
    while len(O) < n_steps:
        a, mu = agent.act(obs, rng=rng)
        std = np.exp(agent.logstd)
        lp = (-0.5 * ((a - mu) / std) ** 2 - agent.logstd - 0.5 * np.log(2 * np.pi)).sum()
        nobs, r, done, info = env.step(np.clip(a, -1, 1) if False else a)
        O.append(obs); A.append(a); LP.append(lp); R.append(r); D.append(done); MU.append(mu)
        if done:
            infos.append(dict(info, scenario=env.scenario))
            obs = env.reset(scenario=('narrow' if rng.random() < p_cross else 'fwd'))
        else:
            obs = nobs
    O = np.array(O); V = agent.value(O); last_v = agent.value(obs[None])[0]
    return O, np.array(A), np.array(LP), np.array(R), np.array(D), V, last_v, infos


def gae(R, D, V, last_v, gamma=0.99, lam=0.95):
    n = len(R); adv = np.zeros(n); last = 0.0
    for t in range(n - 1, -1, -1):
        nv = last_v if t == n - 1 else V[t + 1]
        nonterm = 0.0 if D[t] else 1.0
        delta = R[t] + gamma * nv * nonterm - V[t]
        last = delta + gamma * lam * nonterm * last; adv[t] = last
    return adv, adv + V


def ppo_update(agent, O, A, LP, adv, ret, epochs=6, mb=512, clip=0.2, ent=0.003, rng=None):
    n = len(O); On = agent.norm(O)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, mb):
            b = idx[s:s + mb]; x, a, lp0, ad, rt = On[b], A[b], LP[b], adv[b], ret[b]
            mu, hs = agent.pi.forward(x); std = np.exp(agent.logstd)
            lp = (-0.5 * ((a - mu) / std) ** 2 - agent.logstd - 0.5 * np.log(2 * np.pi)).sum(1)
            r = np.exp(np.clip(lp - lp0, -10, 10))
            act = ~(((r > 1 + clip) & (ad > 0)) | ((r < 1 - clip) & (ad < 0)))
            dlogp = -(ad * r * act) / len(b)                         # dL/dlogp
            dmu = dlogp[:, None] * (a - mu) / std ** 2
            dls = (dlogp[:, None] * (((a - mu) / std) ** 2 - 1)).sum(0) - ent * np.ones_like(agent.logstd)
            gW, gb = agent.pi.backward(hs, dmu)
            v, hv = agent.vf.forward(x)
            dv = ((v[:, 0] - rt) / len(b))[:, None]
            vW, vb = agent.vf.backward(hv, dv)
            agent.opt.step(gW + gb + vW + vb + [dls])
            agent.logstd[...] = np.clip(agent.logstd, -2.5, -0.1)


def evaluate(env, policy, refs, scenarios=('fwd', 'narrow'), n=20):
    """policy(obs) -> hanh dong thuc (dict) hoac vector. Tra ve dict thong ke."""
    out = {}
    for sc in scenarios:
        rows = []
        for k in range(min(n, len(refs))):
            obs = env.reset(ref=refs[k], scenario=sc); done = False; info = {}
            while not done:
                act = policy(obs, env)
                obs, r, done, info = env.step(None, act=act) if isinstance(act, dict) else env.step(act)
            rows.append(info)
        g = lambda key, f=np.mean: float(f([x[key] for x in rows]))
        out[sc] = dict(n=len(rows), complete=float(np.mean([bool(x.get('complete')) for x in rows])),
                       acc_ok=float(np.mean([bool(x.get('acc_ok')) for x in rows])),
                       crash=float(np.mean([bool(x.get('crash')) for x in rows])),
                       T=g('T'), min_clear_mm=1000 * g('min_clear', np.min), min_clear_mean_mm=1000 * g('min_clear'),
                       n_close=g('n_close'), n_clip=g('n_clip'), max_err_mm=1000 * g('max_err'), sync=g('sync'))
    return out


def load_refs():
    refs = list(np.load(os.path.join(HERE, 'refs_a.npy'), allow_pickle=True)) + list(np.load(os.path.join(HERE, 'refs_b.npy'), allow_pickle=True))
    return refs[:60], refs[60:]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--steps', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--p_cross', type=float, default=0.5)
    ap.add_argument('--out', default=os.path.join(HERE, 'models', 'ppo_phoihop.npz'))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    train, test = load_refs()
    rng = np.random.default_rng(a.seed)
    env = E.DualEnv(train, scenarios=('fwd', 'narrow'), seed=a.seed, xml=None, unit_cwd=None)
    envt = E.DualEnv(test, seed=1, xml=None, unit_cwd=None)
    agent = Agent(E.OBS_DIM, E.ACT_DIM, seed=a.seed)
    t0 = time.time(); log = []
    for it in range(a.iters):
        O, A, LP, R, D, V, last_v, infos = rollout(env, agent, a.steps, rng, a.p_cross)
        agent.update_norm(O)
        adv, ret = gae(R, D, V, last_v)
        ppo_update(agent, O, A, LP, adv, ret, rng=rng)
        comp = {s: np.mean([bool(i.get('complete')) for i in infos if i['scenario'] == s]) if any(i['scenario'] == s for i in infos) else float('nan') for s in ('fwd', 'narrow')}
        crash = np.mean([bool(i.get('crash')) for i in infos]) if infos else float('nan')
        Tm = {s: np.mean([i['T'] for i in infos if i['scenario'] == s and i.get('complete')]) if any(i['scenario'] == s and i.get('complete') for i in infos) else float('nan') for s in ('fwd', 'narrow')}
        line = dict(it=it, ret=float(R.sum() / max(1, len(infos))), eps=len(infos), comp_fwd=float(comp['fwd']), comp_narrow=float(comp['narrow']), crash=float(crash),
                    T_fwd=float(Tm['fwd']), T_narrow=float(Tm['narrow']), std=float(np.exp(agent.logstd).mean()), t=round(time.time() - t0))
        log.append(line)
        if it % 5 == 0 or it == a.iters - 1:
            print(json.dumps(line), flush=True)
            agent.save(a.out)
        if (it + 1) % 50 == 0:
            ev = evaluate(envt, lambda o, e: agent.act(o, deterministic=True)[0], test, n=20)
            print('EVAL', json.dumps(ev), flush=True)
    json.dump(log, open(a.out.replace('.npz', '_log.json'), 'w'))
    agent.save(a.out)
