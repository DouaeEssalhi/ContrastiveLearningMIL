"""NumPy contrastive pretraining of the claim encoder (projection head, NT-Xent, Adam). Labels are never used.

Objectives (views -> pooling of each view):
  claim_contrast    one random claim, two copies masked to zero at rate `corruption` -> the claim itself
  bag_contrast      two sub-bags of `subbag` claims (disjoint when the bag allows)  -> mean
  bag_sum_contrast  two disjoint random halves of the bag                          -> log(1 + sum)
  tailored          two disjoint random halves; bags with fewer than `small_bag` claims give two
                    copies corrupted by same-type donor claims (SCARF-style)      -> [log(1 + sum), mean]
                    batches optionally drawn from a single billing decile ("matched").
"""
from .inputs import *
from .config import *
from .model import _u, encode, init_params

import time
import numpy as np

ENC = ('W0', 'b0', 'W2', 'b2')
PROJ = ('P1', 'pb1', 'P2', 'pb2')
VIEW_POOLING = {'claim_contrast': 'single', 'bag_contrast': 'mean', 'bag_sum_contrast': 'log_sum', 'tailored': 'sum_mean'}

def init_pretrain(seed, in_dim, hidden, pooling, proj_out):
    p = {k: v for k, v in init_params(seed, in_dim, 0, 'sum_count', hidden).items() if k in ENC}
    d = hidden[1] * (2 if pooling == 'sum_mean' else 1)
    r = np.random.default_rng([seed, 5]); b = 1 / np.sqrt(d)
    p.update({'P1': _u(r, b, (d, d)), 'pb1': _u(r, b, d), 'P2': _u(r, b, (proj_out, d)), 'pb2': _u(r, b, proj_out)})
    return p

def pool_views(h2, local, counts, pooling):
    if pooling == 'single':
        return h2, None
    S = np.add.reduceat(h2, local, axis=0)
    if pooling == 'mean': return S / counts[:, None], S
    if pooling == 'log_sum': return np.log1p(S), S
    return np.concatenate([np.log1p(S), S / counts[:, None]], 1), S

def unpool_views(dP, S, seg, counts, pooling, h):
    if pooling == 'single': return dP
    if pooling == 'mean': return (dP / counts[:, None])[seg]
    if pooling == 'log_sum': return (dP / (1 + S))[seg]
    return (dP[:, :h] / (1 + S) + dP[:, h:] / counts[:, None])[seg]

def nt_xent(za, zb, tau):
    """NT-Xent over 2n views; returns the loss and its gradients with respect to za and zb."""
    n = len(za)
    na = np.maximum(np.linalg.norm(za, axis=1, keepdims=True), 1e-12)
    nb = np.maximum(np.linalg.norm(zb, axis=1, keepdims=True), 1e-12)
    z = np.vstack([za / na, zb / nb]).astype('float64')
    sim = z @ z.T / tau; np.fill_diagonal(sim, -np.inf)
    target = np.r_[np.arange(n, 2 * n), np.arange(n)]
    sim -= sim.max(1, keepdims=True); e = np.exp(sim); P = e / e.sum(1, keepdims=True)
    loss = -np.mean(np.log(P[np.arange(2 * n), target]))
    dsim = P; dsim[np.arange(2 * n), target] -= 1; dsim /= 2 * n
    dz = (dsim + dsim.T) @ z / tau
    ua, ub = z[:n], z[n:]; da, db = dz[:n], dz[n:]
    dza = (da - ua * np.sum(ua * da, 1, keepdims=True)) / na
    dzb = (db - ub * np.sum(ub * db, 1, keepdims=True)) / nb
    return float(loss), dza.astype(za.dtype), dzb.astype(zb.dtype)

def project(p, P):
    q = P @ p['P1'].T + p['pb1']; r = np.maximum(q, 0)
    return r @ p['P2'].T + p['pb2'], (P, q, r)

def unproject(p, dz, cache, grads):
    P, q, r = cache
    grads['P2'] = grads.get('P2', 0) + dz.T @ r; grads['pb2'] = grads.get('pb2', 0) + dz.sum(0)
    dq = (dz @ p['P2']) * (q > 0)
    grads['P1'] = grads.get('P1', 0) + dq.T @ P; grads['pb1'] = grads.get('pb1', 0) + dq.sum(0)
    return dq @ p['P1']

def encoder_backward(p, cache, dh2, grads):
    X, a1, h1, a2, h2 = cache
    da2 = dh2 * (a2 > 0)
    grads['W2'] = grads.get('W2', 0) + da2.T @ h1; grads['b2'] = grads.get('b2', 0) + da2.sum(0)
    da1 = (da2 @ p['W2']) * (a1 > 0)
    grads['W0'] = grads.get('W0', 0) + da1.T @ X; grads['b0'] = grads.get('b0', 0) + da1.sum(0)

def loss_and_grads(p, views_a, views_b, pooling, tau):
    """views_*: (X, local, counts) for the n views of each side. Returns loss and gradients."""
    grads = {}; outs = []
    for X, local, counts in (views_a, views_b):
        a1, h1, a2, h2 = encode(p, X)
        seg = np.repeat(np.arange(len(counts)), counts)
        P, S = pool_views(h2, local, counts, pooling)
        z, pc = project(p, P)
        outs.append((z, pc, (X, a1, h1, a2, h2), S, seg, counts))
    loss, dza, dzb = nt_xent(outs[0][0], outs[1][0], tau)
    for (z, pc, enc_cache, S, seg, counts), dz in zip(outs, (dza, dzb)):
        dP = unproject(p, dz, pc, grads)
        dh2 = unpool_views(dP, S, seg, counts, pooling, p['W2'].shape[0])
        encoder_backward(p, enc_cache, dh2, grads)
    return loss, grads

def make_batches(pool_rows, deciles, matched, batch, rng):
    """pool_rows: provider rows; deciles: billing decile per row (only used when matched)."""
    if matched:
        out = []
        for d in range(10):
            members = pool_rows[deciles == d]; members = members[rng.permutation(len(members))]
            out += [members[i:i + batch] for i in range(0, len(members), batch)]
        return [out[i] for i in rng.permutation(len(out))]
    perm = pool_rows[rng.permutation(len(pool_rows))]
    return [perm[i:i + batch] for i in range(0, len(perm), batch)]

class Donors:
    """Same-type donor claims (inpatient / outpatient) from the pretraining pool, for typed corruption."""
    def __init__(self, X, types, claim_rows):
        t = types[claim_rows]
        self.X = X; self.types = types
        self.rows = {1: claim_rows[t == 1], 0: claim_rows[t == 0]}

    def corrupt(self, rows, rng, rmask, rate):
        x = self.X[rows]; donors = np.empty_like(x); t = self.types[rows]
        for flag in (0, 1):
            sel = np.flatnonzero(t == flag)
            if len(sel): donors[sel] = self.X[self.rows[flag][rng.integers(0, len(self.rows[flag]), len(sel))]]
        return np.where(rmask.random(x.shape) < rate, donors, x).astype('float32')

def build_views(objective, members, A, rng, rmask, cfg, donors, counter):
    xa, xb, na, nb = [], [], [], []
    for r in members:
        start, n = A.starts[r], A.counts[r]; rows = np.arange(start, start + n)
        if objective == 'claim_contrast':
            k = rows[rng.integers(n)]; c = A.X[k:k + 1]
            xa.append(c * (rmask.random(c.shape) >= cfg['corruption'])); xb.append(c * (rmask.random(c.shape) >= cfg['corruption']))
        elif objective == 'bag_contrast':
            sub = cfg['subbag']
            if n >= 2 * sub:
                perm = rng.permutation(n)[:2 * sub]; ia, ib = perm[:sub], perm[sub:]
            else:
                counter['small'] += 1; ia = rng.integers(0, n, min(sub, n)); ib = rng.integers(0, n, min(sub, n))
            xa.append(A.X[rows[ia]]); xb.append(A.X[rows[ib]])
        elif objective == 'bag_sum_contrast':
            if n >= 2:
                perm = rng.permutation(n); h = n // 2; ia, ib = perm[:h], perm[h:2 * h]
            else:
                counter['small'] += 1; ia = ib = np.zeros(1, dtype=int)
            xa.append(A.X[rows[ia]]); xb.append(A.X[rows[ib]])
        else:  # tailored
            if n >= cfg['small_bag']:
                perm = rng.permutation(n); h = n // 2
                xa.append(A.X[rows[perm[:h]]]); xb.append(A.X[rows[perm[h:2 * h]]])
            else:
                counter['small'] += 1
                xa.append(donors.corrupt(rows, rng, rmask, cfg['corruption'])); xb.append(donors.corrupt(rows, rng, rmask, cfg['corruption']))
        na.append(len(xa[-1])); nb.append(len(xb[-1]))
    pack = lambda xs, ns: (np.vstack(xs).astype('float32'), np.r_[0, np.cumsum(ns)[:-1]], np.array(ns))
    return pack(xa, na), pack(xb, nb)

def pretrain(objective, A, pool_rows, seed, cfg, matched=False, deciles=None, types=None, log=None):
    """A: np_core.Arrays for the pretraining inputs; pool_rows: provider rows used (labels unused)."""
    t0 = time.time(); pooling = VIEW_POOLING[objective]
    p = init_pretrain(seed, A.X.shape[1], tuple(cfg['hidden']), pooling, cfg['projection_dim'])
    start_enc = {k: p[k].copy() for k in ENC}
    rng = np.random.default_rng(seed + 40000); rmask = np.random.default_rng(seed + 30000)
    donors = None
    if objective == 'tailored':
        claim_rows = np.concatenate([np.arange(A.starts[r], A.starts[r] + A.counts[r]) for r in pool_rows])
        donors = Donors(A.X, types, claim_rows)
    m = {k: np.zeros_like(v) for k, v in p.items()}; v = {k: np.zeros_like(x) for k, x in p.items()}
    t = 0; history = []; counter = {'small': 0}
    for epoch in range(1, cfg['epochs'] + 1):
        losses = []
        for members in make_batches(pool_rows, deciles, matched, cfg['batch'], rng):
            if len(members) < 2: continue
            va, vb = build_views(objective, members, A, rng, rmask, cfg, donors, counter)
            loss, grads = loss_and_grads(p, va, vb, pooling, cfg['temperature'])
            norm = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
            scale = min(1.0, cfg['clip'] / (norm + 1e-6)); t += 1
            for k in p:
                gk = grads[k] * scale + cfg['weight_decay'] * p[k]
                m[k] = .9 * m[k] + .1 * gk; v[k] = .999 * v[k] + .001 * gk * gk
                p[k] = (p[k] - cfg['lr'] / (1 - .9 ** t) * m[k] / (np.sqrt(v[k]) / np.sqrt(1 - .999 ** t) + 1e-8)).astype('float32')
            losses.append(loss)
        history.append(dict(epoch=epoch, loss=float(np.mean(losses))))
        if log: log(f'  pretrain {objective} seed{seed} epoch {epoch}: loss={history[-1]["loss"]:.4f}')
    enc = {k: p[k] for k in ENC}
    record = dict(objective=objective, matched=bool(matched), seed=seed, in_dim=int(A.X.shape[1]),
                  pool_providers=int(len(pool_rows)), steps=t, first_epoch_loss=history[0]['loss'],
                  last_epoch_loss=history[-1]['loss'], chance_loss=float(np.log(2 * cfg['batch'] - 1)),
                  max_weight_change=float(max(np.abs(enc[k] - start_enc[k]).max() for k in ENC)),
                  small_bag_views=int(counter['small']), seconds=time.time() - t0)
    return enc, record, history
