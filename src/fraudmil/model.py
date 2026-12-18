"""NumPy ProviderNet: fine-tuning (cold or warm start) and frozen-encoder probes."""
from .inputs import *
from .config import *

import time
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression

ENC = ('W0', 'b0', 'W2', 'b2')
ATT = ('Va', 'bva', 'Ua', 'bua', 'wa', 'ba')
HEAD = ('w', 'c')
POOLINGS = ('sum_count', 'max_count', 'attention_count')
# 'identity': one row per provider (the provider summaries), used for the aggregate MLP.

def _u(rng, bound, shape):
    return rng.uniform(-bound, bound, shape).astype('float32')

def encoder_from_torch_state(state):
    """torch nn.Sequential(Linear, ReLU, Linear, ReLU).state_dict() -> numpy encoder dict."""
    key = lambda name: [k for k in state if k.endswith(name)][0]
    return {'W0': np.asarray(state[key('0.weight')], 'float32'), 'b0': np.asarray(state[key('0.bias')], 'float32'),
            'W2': np.asarray(state[key('2.weight')], 'float32'), 'b2': np.asarray(state[key('2.bias')], 'float32')}

def init_params(seed, in_dim, d_extra, pooling, hidden=(64, 32), d_att=16, encoder=None):
    """Separate random streams for encoder, attention and head, so head initialisation matches across conditions."""
    h1, h2 = hidden
    re, ra, rh = (np.random.default_rng([seed, i]) for i in (1, 2, 3))
    p = {'W0': _u(re, 1 / np.sqrt(in_dim), (h1, in_dim)), 'b0': _u(re, 1 / np.sqrt(in_dim), h1),
         'W2': _u(re, 1 / np.sqrt(h1), (h2, h1)), 'b2': _u(re, 1 / np.sqrt(h1), h2)}
    if encoder is not None:
        for k in ENC:
            assert encoder[k].shape == p[k].shape, (k, encoder[k].shape, p[k].shape)
            p[k] = np.array(encoder[k], dtype='float32', copy=True)
    if pooling == 'attention_count':
        b = 1 / np.sqrt(h2)
        p.update({'Va': _u(ra, b, (d_att, h2)), 'bva': _u(ra, b, d_att), 'Ua': _u(ra, b, (d_att, h2)),
                  'bua': _u(ra, b, d_att), 'wa': _u(ra, 1 / np.sqrt(d_att), d_att), 'ba': _u(ra, 1 / np.sqrt(d_att), 1)})
    b = 1 / np.sqrt(h2 + d_extra)
    p['w'] = _u(rh, b, h2 + d_extra); p['c'] = _u(rh, b, 1)
    return p

def encode(p, X):
    a1 = X @ p['W0'].T + p['b0']; h1 = np.maximum(a1, 0)
    a2 = h1 @ p['W2'].T + p['b2']; h2 = np.maximum(a2, 0)
    return a1, h1, a2, h2

def attn_pool(p, h2, local, seg):
    tv = np.tanh(h2 @ p['Va'].T + p['bva'])
    gu = 1 / (1 + np.exp(-(h2 @ p['Ua'].T + p['bua'])))
    s = (tv * gu) @ p['wa'] + p['ba'][0]
    e = np.exp(s - np.maximum.reduceat(s, local)[seg])
    a = e / np.add.reduceat(e, local)[seg]
    return np.add.reduceat(h2 * a[:, None], local, axis=0), (tv, gu, a)

def attn_backward(p, h2, dpooled, local, seg, cache, grads):
    tv, gu, a = cache
    dP = dpooled[seg]
    da = np.sum(h2 * dP, 1)
    ds = a * (da - np.add.reduceat(a * da, local)[seg])
    grads['wa'] = (tv * gu).T @ ds; grads['ba'] = np.array([ds.sum()], dtype='float32')
    dtg = np.outer(ds, p['wa'])
    dv = dtg * gu * (1 - tv ** 2); du = dtg * tv * gu * (1 - gu)
    grads['Va'] = dv.T @ h2; grads['bva'] = dv.sum(0); grads['Ua'] = du.T @ h2; grads['bua'] = du.sum(0)
    return a[:, None] * dP + dv @ p['Va'] + du @ p['Ua']

def pool(p, h2, local, seg, pooling):
    if pooling == 'sum_count':
        S = np.add.reduceat(h2, local, axis=0); return np.log1p(S), S
    if pooling == 'max_count':
        S = np.maximum.reduceat(h2, local, axis=0); return S, S
    if pooling == 'attention_count':
        return attn_pool(p, h2, local, seg)
    if pooling == 'identity':
        return h2, None
    raise ValueError(pooling)

def forward(p, X, E, local, seg, pooling, mask=None, keep=False):
    a1, h1, a2, h2 = encode(p, X)
    P, pc = pool(p, h2, local, seg, pooling)
    zd = np.concatenate([P, E], 1)
    if mask is not None: zd = zd * mask
    out = zd @ p['w'] + p['c'][0]
    return (out, (X, a1, h1, a2, h2, pc, zd, mask)) if keep else out

def backward(p, cache, g, local, seg, pooling, train_encoder=True):
    X, a1, h1, a2, h2, pc, zd, mask = cache
    grads = {'w': zd.T @ g, 'c': np.array([g.sum()], dtype='float32')}
    dP = (np.outer(g, p['w']) * mask)[:, :p['W2'].shape[0]]
    if pooling == 'sum_count':
        dh2 = (dP / (1 + pc))[seg]
    elif pooling == 'max_count':
        eq = (h2 == pc[seg]).astype('float32')
        dh2 = eq * (dP / np.maximum(np.add.reduceat(eq, local, axis=0), 1))[seg]
    elif pooling == 'identity':
        dh2 = dP
    else:
        dh2 = attn_backward(p, h2, dP, local, seg, pc, grads)
    if train_encoder:
        da2 = dh2 * (a2 > 0)
        grads['W2'] = da2.T @ h1; grads['b2'] = da2.sum(0)
        da1 = (da2 @ p['W2']) * (a1 > 0)
        grads['W0'] = da1.T @ X; grads['b0'] = da1.sum(0)
    return grads

class Arrays:
    """Claims of every provider stored contiguously in provider order; E holds provider scalars."""
    def __init__(self, X, E, counts, providers):
        self.X = np.ascontiguousarray(X, dtype='float32'); self.E = np.ascontiguousarray(E, dtype='float32')
        self.counts = np.asarray(counts); assert (self.counts > 0).all()
        self.starts = np.concatenate([[0], np.cumsum(self.counts)[:-1]])
        self.row = {p: i for i, p in enumerate(providers)}; self.providers = list(providers)
        assert len(self.X) == self.counts.sum() and len(self.E) == len(self.counts)

    def rows(self, ids):
        return np.array([self.row[p] for p in ids])

    def batch(self, rows):
        n = self.counts[rows]
        idx = np.concatenate([np.arange(self.starts[r], self.starts[r] + self.counts[r]) for r in rows])
        local = np.concatenate([[0], np.cumsum(n)[:-1]])
        return self.X[idx], self.E[rows], local, np.repeat(np.arange(len(rows)), n)

def predict(p, A, rows, pooling, chunk=512):
    out = np.empty(len(rows))
    for a in range(0, len(rows), chunk):
        X, E, local, seg = A.batch(rows[a:a + chunk])
        out[a:a + chunk] = forward(p, X, E, local, seg, pooling)
    return out

def warm_head(p, A, fit_rows, y_fit):
    """Head starts at the logistic model on the provider scalars; claim weights start at zero."""
    pw = (len(y_fit) - y_fit.sum()) / y_fit.sum()
    lr = LogisticRegression(C=1.0, max_iter=10000).fit(A.E[fit_rows], y_fit, sample_weight=np.where(y_fit == 1, pw, 1.0))
    d = A.E.shape[1]
    p['w'][:] = 0; p['w'][-d:] = lr.coef_[0]; p['c'][:] = lr.intercept_
    return p

def train(A, fit_rows, y_fit, sel_rows, y_sel, pooling, seed, cfg, encoder=None):
    """cfg: lr, lr_head, dropout, weight_decay, hidden, batch, clip, max_steps, every, floor, patience, start ('cold' or 'warm'), train_encoder (bool)."""
    t0 = time.time()
    y_fit = np.asarray(y_fit, dtype='float32'); y_sel = np.asarray(y_sel)
    p = init_params(seed, A.X.shape[1], A.E.shape[1], pooling, tuple(cfg['hidden']), encoder=encoder)
    if cfg['start'] == 'warm': warm_head(p, A, fit_rows, y_fit)
    keys = [k for k in p if cfg['train_encoder'] or k not in ENC]
    lrs = {k: (cfg['lr_head'] if k in HEAD else cfg['lr']) for k in keys}
    m = {k: np.zeros_like(p[k]) for k in keys}; v = {k: np.zeros_like(p[k]) for k in keys}
    pw = np.float32((len(y_fit) - y_fit.sum()) / y_fit.sum())
    rng = np.random.default_rng([seed, 4]); keep = 1 - cfg['dropout']
    best = dict(score=-np.inf, params=None, step=0); stale = 0; history = []; t = 0

    def evaluate(step):
        nonlocal stale
        score = average_precision_score(y_sel, predict(p, A, sel_rows, pooling)); history.append((step, score))
        if score > best['score']:
            best.update(score=score, params={k: x.copy() for k, x in p.items()}, step=step); stale = 0
        else:
            stale += 1

    if cfg['start'] == 'warm': evaluate(0)
    order = rng.permutation(len(fit_rows)); off = 0
    while t < cfg['max_steps']:
        if off >= len(order): order = rng.permutation(len(fit_rows)); off = 0
        ix = order[off:off + cfg['batch']]; off += cfg['batch']
        X, E, local, seg = A.batch(fit_rows[ix])
        mask = ((rng.random((len(ix), p['w'].shape[0])) < keep) / keep).astype('float32')
        z, cache = forward(p, X, E, local, seg, pooling, mask=mask, keep=True)
        s = 1 / (1 + np.exp(-np.clip(z, -50, 50))); y = y_fit[ix]
        g = ((pw * y * (s - 1) + (1 - y) * s) / len(ix)).astype('float32')
        grads = backward(p, cache, g, local, seg, pooling, train_encoder=cfg['train_encoder'])
        norm = np.sqrt(sum(float(np.sum(grads[k] ** 2)) for k in keys))
        scale = min(1.0, cfg['clip'] / (norm + 1e-6)); t += 1
        for k in keys:
            gk = grads[k] * scale + cfg['weight_decay'] * p[k]
            m[k] = .9 * m[k] + .1 * gk; v[k] = .999 * v[k] + .001 * gk * gk
            p[k] = p[k] - lrs[k] / (1 - .9 ** t) * m[k] / (np.sqrt(v[k]) / np.sqrt(1 - .999 ** t) + 1e-8)
        if t % cfg['every'] == 0 and t >= cfg['floor']:
            evaluate(t)
            if stale >= cfg['patience']: break
    info = dict(selection_ap=best['score'], best_step=best['step'], steps=t,
                capped=bool(t >= cfg['max_steps'] and stale < cfg['patience']), seconds=time.time() - t0)
    return best['params'], info, history

def frozen_embeddings(A, encoder, kinds=('log_sum', 'mean', 'max'), chunk=512):
    """Pooled embeddings of a frozen encoder for every provider (provider order)."""
    out = {k: [] for k in kinds}
    for a in range(0, len(A.counts), chunk):
        rows = np.arange(a, min(a + chunk, len(A.counts)))
        X, _, local, _ = A.batch(rows)
        h2 = encode(encoder, X)[3].astype('float64')
        S = np.add.reduceat(h2, local, axis=0)
        if 'log_sum' in out: out['log_sum'].append(np.log1p(S))
        if 'mean' in out: out['mean'].append(S / A.counts[rows][:, None])
        if 'max' in out: out['max'].append(np.maximum.reduceat(h2, local, axis=0))
    return {k: np.vstack(v) for k, v in out.items()}

def fast_ap(y, score):
    """Average precision (same definition as sklearn: step-wise, ties broken by score order)."""
    order = np.argsort(-score, kind='mergesort'); ys = y[order]; s = score[order]
    tp = np.cumsum(ys); n_pos = tp[-1]
    # treat tied scores as one threshold, like sklearn
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp_t = tp[last]; fp_t = (last + 1) - tp_t
    precision = tp_t / (tp_t + fp_t); recall = tp_t / n_pos
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))
