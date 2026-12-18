"""Paired stratified bootstrap used in the analyses."""
from .inputs import *
from .config import *

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

B = CONFIG['bootstrap_replicates']; MARGIN = CONFIG['equivalence_margin']

B = CONFIG['bootstrap_replicates']; MARGIN = CONFIG['equivalence_margin']

def load_runs(kind):
    rows = []
    for f in sorted((OUT / 'runs').glob(f'*/{kind}/*.json')):
        r = json.loads(f.read_text()); r['scores_file'] = str(f.with_suffix('.npy')); rows.append(r)
    return pd.DataFrame(rows)

def boot_ap(y, s, idx):
    """AP of every bootstrap resample at once (sklearn's definition: tied scores form one threshold)."""
    Y = y[idx].astype(float); S = s[idx]
    o = np.argsort(-S, axis=1, kind='stable'); Ys = np.take_along_axis(Y, o, 1); Ss = np.take_along_axis(S, o, 1)
    n = Ys.shape[1]; tp = np.cumsum(Ys, 1)
    end = np.ones(Ys.shape, dtype=bool); end[:, :-1] = Ss[:, 1:] != Ss[:, :-1]
    ge = np.minimum.accumulate(np.where(end, np.arange(n)[None, :], n)[:, ::-1], axis=1)[:, ::-1]
    return (Ys * np.take_along_axis(tp, ge, 1) / (ge + 1)).sum(1) / Ys.sum(1)

class Bootstrap:
    """Stratified resamples of each split's evaluation providers, shared by every model (paired)."""
    def __init__(self, splits, labels):
        self.y = {}; self.idx = {}; self.cache = {}
        for k, (name, ev_ids) in enumerate(splits.items()):
            y = np.array([labels[p] for p in ev_ids]); self.y[name] = y
            rng = np.random.default_rng(CONFIG['bootstrap_seed'] + k)
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            self.idx[name] = np.hstack([rng.choice(pos, (B, len(pos))), rng.choice(neg, (B, len(neg)))])
    def reps(self, split, scores_file):
        if scores_file not in self.cache:
            self.cache[scores_file] = boot_ap(self.y[split], np.load(scores_file), self.idx[split])
        return self.cache[scores_file]
    def compare(self, pairs):
        """Mean paired difference over rows (split, ap_a, ap_b, file_a, file_b), with percentile intervals."""
        if not len(pairs): return {}
        d = np.mean([self.reps(r.split, r.file_a) - self.reps(r.split, r.file_b) for r in pairs.itertuples()], 0)
        est = float((pairs.ap_a - pairs.ap_b).mean())
        q = np.percentile(d, [2.5, 5, 95, 97.5])
        return dict(delta=est, ci95_low=q[0], ci95_high=q[3], ci90_low=q[1], ci90_high=q[2], n_pairs=len(pairs),
                    equivalent=bool(-MARGIN < q[1] and q[2] < MARGIN), above_zero=bool(q[0] > 0), below_zero=bool(q[3] < 0))

def pair_up(a, b, keys):
    m = a.merge(b, on=keys, suffixes=('_a', '_b'))
    return m.rename(columns={'average_precision_a': 'ap_a', 'average_precision_b': 'ap_b',
                             'scores_file_a': 'file_a', 'scores_file_b': 'file_b'})
