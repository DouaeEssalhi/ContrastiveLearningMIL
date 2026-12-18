"""Implementation checks run before any training."""
from .inputs import *
from .config import *
from .model import backward, fast_ap, forward, init_params, predict, train
from .data import billing_deciles, enriched_matrix, fold_inputs
from .pretraining import Donors, init_pretrain, loss_and_grads, make_batches, pretrain

def _grad_error(loss, p, grads):
    worst = 0.0
    for k in grads:
        for i in np.ndindex(p[k].shape):
            q = {a: b.copy() for a, b in p.items()}; q[k][i] += 1e-6; up = loss(q); q[k][i] -= 2e-6; dn = loss(q)
            worst = max(worst, abs((up - dn) / 2e-6 - grads[k][i]))
    return worst

def implementation_checks(data, extras, ids):
    """Run before any training; the run stops if one fails."""
    rows = []; rng = np.random.default_rng(0)
    # 1. Analytic gradients of the downstream network match finite differences (float64).
    for pooling in list(POOLINGS) + ['identity']:
        n_in = 14 if pooling == 'identity' else 9
        p = {k: v.astype('float64') for k, v in init_params(1, n_in, 4, pooling, hidden=(6, 5), d_att=3).items()}
        counts = np.ones(3, int) if pooling == 'identity' else np.array([4, 5, 2])
        X = rng.normal(size=(counts.sum(), n_in)); E = rng.normal(size=(3, 4))
        local = np.r_[0, np.cumsum(counts)[:-1]]; seg = np.repeat(np.arange(3), counts)
        mask = (rng.random((3, 9)) >= .2) / .8; y = np.array([1., 0., 1.]); pw = 3.0
        def loss(q):
            s = 1 / (1 + np.exp(-forward(q, X, E, local, seg, pooling, mask=mask)))
            return np.mean(-(pw * y * np.log(s) + (1 - y) * np.log(1 - s)))
        z, cache = forward(p, X, E, local, seg, pooling, mask=mask, keep=True); s = 1 / (1 + np.exp(-z))
        err = _grad_error(loss, p, backward(p, cache, (pw * y * (s - 1) + (1 - y) * s) / 3, local, seg, pooling))
        rows.append(dict(check=f'gradient_downstream_{pooling}', value=err, passed=bool(err < 1e-6)))
    # 2. Same for the contrastive loss through every view pooling.
    for pooling in ('single', 'mean', 'log_sum', 'sum_mean'):
        p = {k: v.astype('float64') for k, v in init_pretrain(2, 9, (6, 5), pooling, 4).items()}
        ca = np.ones(4, int) if pooling == 'single' else np.array([3, 2, 4, 1])
        cb = np.ones(4, int) if pooling == 'single' else np.array([2, 2, 3, 1])
        va = (rng.normal(size=(ca.sum(), 9)), np.r_[0, np.cumsum(ca)[:-1]], ca)
        vb = (rng.normal(size=(cb.sum(), 9)), np.r_[0, np.cumsum(cb)[:-1]], cb)
        _, G = loss_and_grads(p, va, vb, pooling, .2)
        err = _grad_error(lambda q: loss_and_grads(q, va, vb, pooling, .2)[0], p, G)
        rows.append(dict(check=f'gradient_pretraining_{pooling}', value=err, passed=bool(err < 1e-6)))
    # 3. The fast AP used by the bootstrap equals sklearn's, ties included.
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(5, 300)); yy = (rng.random(n) < .2).astype(int); yy[0] = 1
        sc = np.round(rng.normal(size=n), int(rng.integers(0, 3)))
        worst = max(worst, abs(fast_ap(yy, sc) - average_precision_score(yy, sc)))
    rows.append(dict(check='fast_ap_equals_sklearn', value=worst, passed=bool(worst < 1e-12)))
    # 4. Strict enrichment: scrambling evaluation providers' claims leaves every pool claim's inputs unchanged.
    pool = ids['pool']; pool_set = set(pool)
    base = enriched_matrix(extras, pool)
    scr = extras.copy(); is_ev = ~scr.Provider.isin(pool_set).to_numpy()
    scr.loc[is_ev, 'Physician'] = scr.loc[is_ev, 'Physician'].sample(frac=1, random_state=1).to_numpy()
    scr.loc[is_ev, 'BeneID'] = 'SCRAMBLED_' + scr.loc[is_ev, 'BeneID'].astype(str)
    diff = float(np.abs(enriched_matrix(scr, pool)[~is_ev] - base[~is_ev]).max())
    rows.append(dict(check='strict_enrichment_pool_rows_unchanged', value=diff, passed=bool(diff == 0)))
    # 5. Matched batches hold one billing decile each; random batches mix deciles.
    pool_rows = np.arange(len(pool)); dec = billing_deciles(data, pool)
    mb = make_batches(pool_rows, dec, True, 64, np.random.default_rng(1))
    rb = make_batches(pool_rows, dec, False, 64, np.random.default_rng(1))
    rows.append(dict(check='matched_batches_single_decile', value=max(len(set(dec[b])) for b in mb),
                     passed=bool(all(len(set(dec[b])) == 1 for b in mb) and max(len(set(dec[b])) for b in rb) > 1)))
    # 6. Typed corruption keeps the claim type (column 0, inpatient) and changes some values.
    inp = fold_inputs(data, extras, pool); A = inp['A16']; prow = A.rows(pool)
    claim_rows = np.concatenate([np.arange(A.starts[r], A.starts[r] + A.counts[r]) for r in prow])
    donors = Donors(A.X, inp['types'], claim_rows); some = claim_rows[:500]
    x = donors.corrupt(some, np.random.default_rng(2), np.random.default_rng(3), .2)
    rows.append(dict(check='typed_corruption_keeps_type', value=float(np.abs(x[:, 0] - A.X[some, 0]).max()),
                     passed=bool(np.allclose(x[:, 0], A.X[some, 0]) and (x != A.X[some]).any())))
    # 7. Each pooling can fit 8 providers (loss falls by half, 7 of 8 correct).
    fit = ids['budgets'][budget_tag(BUDGETS[0])]['fit']; tiny = []
    for cls in (0, 1):
        tiny += sorted([q for q in fit if data['target'][q] == cls], key=lambda q: (len(data['positions'][q]), q))[:4]
    yt = np.array([data['target'][q] for q in tiny], dtype='float32'); A9 = inp['A9']; tr = A9.rows(tiny)
    for pooling in POOLINGS:
        cfg = dict(TRAIN, start='cold', lr=1e-2, lr_head=1e-2, dropout=0.0, max_steps=300, every=300, floor=300, patience=1)
        p0 = init_params(5, 9, 4, pooling, tuple(TRAIN['hidden']))
        X, Et, local, seg = A9.batch(tr)
        bce = lambda q: float(np.mean(np.logaddexp(0, -forward(q, X, Et, local, seg, pooling)) * yt +
                                      np.logaddexp(0, forward(q, X, Et, local, seg, pooling)) * (1 - yt)))
        p1, _, _ = train(A9, tr, yt, tr, yt.astype(int), pooling, 5, cfg)
        acc = float(np.mean((predict(p1, A9, tr, pooling) > 0) == yt))
        rows.append(dict(check=f'overfit_8_providers_{pooling}', value=[bce(p0), bce(p1), acc],
                         passed=bool(bce(p1) < .5 * bce(p0) and acc >= .875)))
    # 8. Training is deterministic for a given seed.
    cfg = dict(TRAIN, **PROTOCOLS['cold'], max_steps=60, every=30, floor=30, patience=5)
    sel = ids['budgets'][budget_tag(BUDGETS[0])]['selection']
    runs = [train(A9, A9.rows(fit), np.array([data['target'][q] for q in fit]), A9.rows(sel),
                  np.array([data['target'][q] for q in sel]), 'sum_count', 9, cfg)[0] for _ in range(2)]
    same = all(np.array_equal(runs[0][k], runs[1][k]) for k in runs[0])
    rows.append(dict(check='deterministic_training', value=same, passed=bool(same)))
    # 8b. The warm start reproduces the logistic model on the four scalars exactly.
    fr, sr = A9.rows(fit), A9.rows(sel); yf = np.array([data['target'][q] for q in fit], dtype='float32')
    pw_ = (len(yf) - yf.sum()) / yf.sum()
    ref = LogisticRegression(C=1.0, max_iter=10000).fit(A9.E[fr], yf, sample_weight=np.where(yf == 1, pw_, 1.0))
    pw0, _, _ = train(A9, fr, yf, sr, np.array([data['target'][q] for q in sel]), 'max_count', 3,
                      dict(TRAIN, **PROTOCOLS['warm'], max_steps=0))
    gap = float(np.abs(predict(pw0, A9, sr, 'max_count') - ref.decision_function(A9.E[sr])).max())
    rows.append(dict(check='warm_start_equals_scalar_logistic', value=gap, passed=bool(gap < 1e-4)))
    # 9. Every pretraining objective lowers its loss within 5 epochs on a quarter of the pool.
    sub = np.sort(np.random.default_rng(4).choice(len(prow), len(prow) // 4, replace=False))
    for arm in [a for a in ARMS if ARMS[a]['objective']]:
        spec = ARMS[arm]; Ain = inp['A16'] if spec['enriched'] else inp['A9']
        _, rec, hist = pretrain(spec['objective'], Ain, prow[sub], 7, dict(PRETRAIN, epochs=5), matched=spec['matched'],
                                deciles=billing_deciles(data, pool)[sub], types=inp['types'])
        rows.append(dict(check=f'pretraining_loss_falls_{arm}', value=[hist[0]['loss'], hist[-1]['loss'], rec['chance_loss']],
                         passed=bool(hist[-1]['loss'] < hist[0]['loss'] < rec['chance_loss'] + .1)))
    for r in rows: print('Check:', r, flush=True)
    write_json(OUT / 'implementation_checks.json', rows)
    failed = [r['check'] for r in rows if not r['passed']]
    assert not failed, f'Implementation checks failed: {failed}'
    return rows
