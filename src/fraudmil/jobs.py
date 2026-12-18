"""Experiment jobs: pretraining, fine-tuning, probes, tuned models, XGBoost and baselines, run in worker processes."""
from .inputs import *
from .config import *
from .model import ENC, frozen_embeddings, init_params, predict, train
from .data import billing_deciles, fold_inputs
from .pretraining import ENC, pretrain

CTX = {}          # inputs of the current training pool, shared with worker processes (fork)

def _worker_init():
    if threadpool_limits is not None: threadpool_limits(1)

def parallel(fn, jobs, label):
    """Run jobs in worker processes (Linux fork shares CTX); results come back in submission order."""
    jobs = list(jobs); out = []; t0 = time.time()
    def progress(i):
        if (i + 1) % max(1, len(jobs) // 10) == 0 or i + 1 == len(jobs):
            el = time.time() - t0
            print(f'  {label}: {i + 1}/{len(jobs)} done, {el / 60:.1f} min elapsed, '
                  f'~{el / (i + 1) * (len(jobs) - i - 1) / 60:.1f} min left', flush=True)
    global WORKERS
    if WORKERS > 1 and len(jobs) > 1:
        ex = ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context('fork'), initializer=_worker_init)
        try:
            futures = [ex.submit(fn, j) for j in jobs]
            for i, f in enumerate(futures): out.append(f.result(timeout=1800)); progress(i)
            ex.shutdown(wait=True)
            return out
        except Exception as e:
            # finished jobs are on disk, so the serial fallback only costs time
            print(f'  Parallel execution failed ({type(e).__name__}: {e}); continuing in one process.', flush=True)
            for proc in list(getattr(ex, '_processes', {}).values()):
                try: proc.terminate()
                except Exception: pass
            ex.shutdown(wait=False, cancel_futures=True)
            WORKERS = 1; out = []
    for i, j in enumerate(jobs): out.append(fn(j)); progress(i)
    return out

def y_of(ids): return np.array([CTX['target'][p] for p in ids])

def eval_ap(scores):
    """AP on the evaluation providers, or None when their labels are hidden (test notebook)."""
    return None if CTX['y_ev'] is None else float(average_precision_score(CTX['y_ev'], scores))

def save_run(path, record, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix('.npy'), np.asarray(scores, dtype='float64'))
    write_json(path, record)                       # written last: its presence marks a finished run

def done(path): return path.exists() and path.with_suffix('.npy').exists()

def run_dir(kind): return OUT / 'runs' / CTX['split'] / kind

def encoder_file(arm, seed): return OUT / 'encoders' / CTX['split'] / f'{arm}_seed{seed}.npz'

def inputs_for(arm): return CTX['A16'] if ARMS[arm]['enriched'] else CTX['A9']

def encoder_for(arm, seed):
    """Pretrained encoder, or the random initialisation used by the no-pretraining arm."""
    if ARMS[arm]['objective'] is None:
        A = inputs_for(arm)
        return {k: v for k, v in init_params(seed, A.X.shape[1], A.E.shape[1], 'sum_count', tuple(TRAIN['hidden'])).items() if k in ENC}
    with np.load(encoder_file(arm, seed)) as z: return {k: z[k] for k in z.files}

def pretrain_job(job):
    arm, seed = job; spec = ARMS[arm]; path = encoder_file(arm, seed); marker = path.with_suffix('.json')
    if marker.exists() and path.exists(): return json.loads(marker.read_text())
    enc, record, history = pretrain(spec['objective'], inputs_for(arm), CTX['pool_rows'], seed, PRETRAIN,
                                    matched=spec['matched'], deciles=CTX['deciles'], types=CTX['types'])
    path.parent.mkdir(parents=True, exist_ok=True); np.savez(path, **enc)
    pd.DataFrame(history).to_csv(path.with_name(path.stem + '_history.csv'), index=False)
    record.update(split=CTX['split'], arm=arm); write_json(marker, record); return record

def finetune_job(job):
    arm, pooling, protocol, btag, seed = job
    path = run_dir('finetune') / f'{arm}__{pooling}__{protocol}__{btag}__s{seed}.json'
    if done(path): return json.loads(path.read_text())
    A = inputs_for(arm); ids = CTX['budgets'][btag]
    cfg = dict(TRAIN, **PROTOCOLS[protocol])
    enc = None if ARMS[arm]['objective'] is None else encoder_for(arm, seed)
    p, info, _ = train(A, A.rows(ids['fit']), y_of(ids['fit']), A.rows(ids['selection']), y_of(ids['selection']),
                       pooling, seed, cfg, encoder=enc)
    scores = predict(p, A, CTX['ev_rows'], pooling)
    rec = dict(split=CTX['split'], arm=arm, pooling=pooling, protocol=protocol, budget=BUDGET_OF[btag], seed=seed,
               average_precision=eval_ap(scores), **info)
    save_run(path, rec, scores); return rec

def tuned_job(job):
    model, btag = job; pooling = TUNED_MODELS[model]
    path = run_dir('tuned') / f'{model}__{btag}.json'
    if done(path): return json.loads(path.read_text())
    A = CTX['AS'] if pooling == 'identity' else CTX['A9']; ids = CTX['budgets'][btag]
    fit, sel = A.rows(ids['fit']), A.rows(ids['selection']); yf, ys = y_of(ids['fit']), y_of(ids['selection'])
    candidates = []; best = None
    for start, lr, dropout in itertools.product(TUNE_SPACE['start'], TUNE_SPACE['lr'], TUNE_SPACE['dropout']):
        cfg = dict(TRAIN, start=start, lr=lr, lr_head=(1e-2 if start == 'cold' else lr), dropout=dropout)
        p, info, _ = train(A, fit, yf, sel, ys, pooling, CONFIG['tuned_seed'], cfg)
        scores = predict(p, A, CTX['ev_rows'], pooling)
        cand = dict(start=start, lr=lr, dropout=dropout, selection_ap=info['selection_ap'],
                    evaluation_ap=eval_ap(scores),
                    steps=info['steps'], best_step=info['best_step'], capped=info['capped'])
        candidates.append(cand)
        if best is None or cand['selection_ap'] > best[0]['selection_ap']: best = (cand, scores)
    rec = dict(split=CTX['split'], model=model, budget=BUDGET_OF[btag], selection_ap=best[0]['selection_ap'],
               average_precision=best[0]['evaluation_ap'], chosen=best[0], candidates=candidates)
    save_run(path, rec, best[1]); return rec

def xgb_job(btag):
    path = run_dir('tuned') / f'xgboost__{btag}.json'
    if done(path): return json.loads(path.read_text())
    ids = CTX['budgets'][btag]; XA = CTX['XA']
    y, sy = y_of(ids['fit']), y_of(ids['selection'])
    dfit = xgb.DMatrix(XA.loc[ids['fit']], label=y, nthread=1); dsel = xgb.DMatrix(XA.loc[ids['selection']], label=sy, nthread=1)
    dev = xgb.DMatrix(XA.loc[CTX['ev_ids']], nthread=1)
    ap_metric = lambda pred, dm: ('AP', float(average_precision_score(dm.get_label(), pred)))
    candidates = []; best = None
    for depth, eta, child in itertools.product(XGB['depth'], XGB['eta'], XGB['child']):
        params = dict(objective='binary:logistic', tree_method='hist', max_depth=depth, eta=eta, min_child_weight=child,
                      subsample=1., colsample_bytree=1., reg_lambda=1., reg_alpha=0., gamma=0., max_bin=256, base_score=.5,
                      scale_pos_weight=float((len(y) - y.sum()) / y.sum()), seed=CTX['xgb_seed'], nthread=1,
                      disable_default_eval_metric=1)
        model = xgb.train(params, dfit, num_boost_round=XGB['rounds'], evals=[(dsel, 'selection')], custom_metric=ap_metric,
                          maximize=True, early_stopping_rounds=XGB['patience'], verbose_eval=False)
        rounds = int(model.best_iteration) + 1
        s_ap = float(average_precision_score(sy, model.predict(dsel, iteration_range=(0, rounds))))
        scores = model.predict(dev, iteration_range=(0, rounds))
        cand = dict(depth=depth, eta=eta, child=child, rounds=rounds, selection_ap=s_ap,
                    evaluation_ap=eval_ap(scores))
        candidates.append(cand)
        if best is None or s_ap > best[0]['selection_ap']: best = (cand, scores)
    rec = dict(split=CTX['split'], model='xgboost', budget=BUDGET_OF[btag], selection_ap=best[0]['selection_ap'],
               average_precision=best[0]['evaluation_ap'], chosen=best[0], candidates=candidates)
    save_run(path, rec, best[1]); return rec

def _probe_fit(F, btag):
    """L2 logistic regression on frozen features; C chosen on the selection set."""
    ids = CTX['budgets'][btag]; A = CTX['A9']
    fit, sel = A.rows(ids['fit']), A.rows(ids['selection']); best = None
    for C in PROBE_C:
        m = LogisticRegression(C=C, class_weight='balanced', max_iter=5000).fit(F[fit], y_of(ids['fit']))
        s = average_precision_score(y_of(ids['selection']), m.decision_function(F[sel]))
        if best is None or s > best[0]: best = (s, C, m)
    return best[1], best[0], best[2].decision_function(F[CTX['ev_rows']])

def _standardise(F):
    sc = StandardScaler().fit(F[CTX['pool_rows']]); return sc.transform(F)

def probe_job(job):
    arm, seed = job; out = []
    A = inputs_for(arm); emb = frozen_embeddings(A, encoder_for(arm, seed), PROBE_KINDS)
    for kind in PROBE_KINDS:
        F = np.hstack([_standardise(emb[kind]), A.E])
        for btag in CTX['budgets']:
            path = run_dir('probe') / f'{arm}__{kind}__{btag}__s{seed}.json'
            if done(path): out.append(json.loads(path.read_text())); continue
            C, s_ap, scores = _probe_fit(F, btag)
            rec = dict(split=CTX['split'], arm=arm, kind=kind, budget=BUDGET_OF[btag], seed=seed, C=C, selection_ap=s_ap,
                       average_precision=eval_ap(scores))
            save_run(path, rec, scores); out.append(rec)
    return out

def baseline_runs():
    """Untrained rankers, and logistic models without selection (C=1) or with the probe's C selection."""
    out = []; agg = CTX['aggregates']
    for name in TRIVIAL_BASELINES:
        path = run_dir('baseline') / f'rank_{name}.json'
        scores = agg.loc[CTX['ev_ids'], name].to_numpy(dtype=float)
        rec = dict(split=CTX['split'], model=f'rank_{name}', budget=None, average_precision=eval_ap(scores))
        save_run(path, rec, scores); out.append(rec)
    A, AS = CTX['A9'], CTX['AS']
    for btag, ids in CTX['budgets'].items():
        fit = A.rows(ids['fit'])
        for name, F in (('logistic_scalars', A.E), ('logistic_summaries', AS.X)):
            m = LogisticRegression(C=1.0, class_weight='balanced', max_iter=10000).fit(F[fit], y_of(ids['fit']))
            scores = m.decision_function(F[CTX['ev_rows']])
            rec = dict(split=CTX['split'], model=name, budget=BUDGET_OF[btag], average_precision=eval_ap(scores))
            save_run(run_dir('baseline') / f'{name}__{btag}.json', rec, scores); out.append(rec)
        C, s_ap, scores = _probe_fit(A.E, btag)       # the reference for the probes: same C selection
        rec = dict(split=CTX['split'], model='probe_scalars_only', budget=BUDGET_OF[btag], C=C, selection_ap=s_ap,
                   average_precision=eval_ap(scores))
        save_run(run_dir('baseline') / f'probe_scalars_only__{btag}.json', rec, scores); out.append(rec)
    return out

def set_context(split, data, extras, pool_ids, eval_ids, budgets, targets, xgb_seed):
    inp = fold_inputs(data, extras, pool_ids)
    CTX.clear()
    CTX.update(inp, split=split, budgets=budgets, target=targets, aggregates=data['aggregates'],
               pool_rows=inp['A9'].rows(pool_ids), ev_ids=list(eval_ids), ev_rows=inp['A9'].rows(eval_ids),
               y_ev=(np.array([targets[p] for p in eval_ids]) if all(p in targets for p in eval_ids) else None), deciles=billing_deciles(data, pool_ids), xgb_seed=xgb_seed)

def run_split():
    """Everything for the current CTX: pretraining, fine-tuning, probes, tuned models, baselines."""
    pre_jobs = [(a, s) for a in ARMS if ARMS[a]['objective'] for s in SEEDS]
    parallel(pretrain_job, pre_jobs, f'{CTX["split"]} pretraining')
    # longest jobs first
    order = {'attention_count': 0, 'max_count': 1, 'sum_count': 2}
    ft_jobs = sorted([(a, p, pr, bt, s) for a in ARMS for p in POOLINGS for pr in PROTOCOLS for bt in CTX['budgets'] for s in SEEDS],
                     key=lambda j: (order[j[1]], -BUDGET_OF[j[3]]))
    parallel(finetune_job, ft_jobs, f'{CTX["split"]} fine-tuning')
    parallel(probe_job, [(a, s) for a in ARMS for s in SEEDS], f'{CTX["split"]} probes')
    tuned = [(m, bt) for m in TUNED_MODELS for bt in CTX['budgets']]
    parallel(tuned_job, sorted(tuned, key=lambda j: (j[0] != 'mil_attention', -BUDGET_OF[j[1]])), f'{CTX["split"]} tuned models')
    parallel(xgb_job, list(CTX['budgets']), f'{CTX["split"]} xgboost')
    baseline_runs()
