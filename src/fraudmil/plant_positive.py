"""Positive control (experiment 4): planting a 20-day, 9-diagnosis outpatient claim in flagged providers."""
from .inputs import *
from .config import *

STRENGTHS = [0.0, 0.01, 0.05, 0.20]
PLANT = dict(seed=20261122, claim_type='outpatient', duration_days=20, diagnosis_count=9,
             pattern_rule='outpatient claim, duration >= 20 days, >= 9 diagnosis codes')
def strength_tag(s): return f'p{int(round(s * 100)):03d}'

def load_plant_basis(data_source, data):
    """Raw claim values the plant rewrites, aligned row for row with data['features'] (same reading order as load_data)."""
    def read(prefix): return pd.read_csv(io.BytesIO(data_source.read(prefix)), low_memory=False)
    claims = pd.concat([read('Train_Inpatientdata'), read('Train_Outpatientdata')], ignore_index=True)
    claims = claims[claims.Provider.isin(set(data['dev'].Provider))].reset_index(drop=True)
    assert len(claims) == len(data['features']), 'claim count differs from load_data'
    amt = pd.to_numeric(claims.InscClaimAmtReimbursed, errors='coerce')
    check = (np.sign(amt) * np.log1p(np.abs(amt))).fillna(-999).to_numpy()
    assert np.allclose(check, data['features']['reimbursement'].fillna(-999).to_numpy()), 'claim order differs from load_data'
    duration = (pd.to_datetime(claims.ClaimEndDt, errors='coerce') - pd.to_datetime(claims.ClaimStartDt, errors='coerce')).dt.days
    return pd.DataFrame(dict(Provider=claims.Provider.to_numpy(),
                             inpatient=data['features']['inpatient'].to_numpy(dtype=int),
                             duration=duration.mask(duration < 0).to_numpy(dtype=float),
                             diagnosis_count=data['features']['diagnosis_count'].to_numpy(dtype=float)))

def pattern_rule(inpatient, duration, diagnosis_count):
    """Claims that look like the planted pattern, whether planted or natural."""
    return ((np.asarray(inpatient) == 0) & (np.nan_to_num(np.asarray(duration, dtype=float), nan=-1.0) >= PLANT['duration_days'])
            & (np.asarray(diagnosis_count, dtype=float) >= PLANT['diagnosis_count']))

def plant(data, basis, strength):
    """Copy of `data` with the positive-control plant at the given strength."""
    u = np.random.default_rng(PLANT['seed']).random(len(basis))        # one draw per claim: plants nest across strengths
    flagged = basis.Provider.map(data['target']).to_numpy() == 1
    hit = flagged & (basis.inpatient.to_numpy() == 0) & (u < strength)
    dur = basis.duration.to_numpy(dtype=float, copy=True); dx = basis.diagnosis_count.to_numpy(dtype=float, copy=True)
    dur[hit] = PLANT['duration_days']; dx[hit] = PLANT['diagnosis_count']
    f = data['features'].copy()
    f['duration'] = np.sign(dur) * np.log1p(np.abs(dur))
    f['duration_missing'] = np.isnan(dur).astype(float)
    f['diagnosis_count'] = dx
    agg = data['aggregates'].copy()
    g = pd.DataFrame(dict(Provider=basis.Provider.to_numpy(), duration=dur, diagnosis_count=dx)).groupby('Provider')
    agg['duration_mean'] = g.duration.mean().reindex(agg.index).to_numpy()
    agg['duration_max'] = g.duration.max().reindex(agg.index).to_numpy()
    agg['diagnosis_count_mean'] = g.diagnosis_count.mean().reindex(agg.index).to_numpy()
    out = dict(data); out.update(features=f, aggregates=agg)
    return out, hit

def _max_diff(a, b):
    """Largest absolute difference between two float arrays, NaN matching NaN; None if NaN positions differ."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if not np.array_equal(np.isnan(a), np.isnan(b)): return None
    d = np.abs(np.nan_to_num(a, nan=0.0) - np.nan_to_num(b, nan=0.0))
    return float(d.max()) if d.size else 0.0

def plant_checks(data, basis, planted):
    """Checks on the planted data; the run stops if one fails."""
    rows = []
    F0 = data['features'].to_numpy(dtype=float)
    p0 = planted[0.0][0]
    d = _max_diff(p0['features'].to_numpy(dtype=float), F0)
    rows.append(dict(check='strength_0_claim_inputs_identical', value=d, passed=bool(d == 0.0)))
    d = _max_diff(p0['aggregates'].to_numpy(dtype=float), data['aggregates'].to_numpy(dtype=float))
    rows.append(dict(check='strength_0_summaries_identical', value=d, passed=bool(d is not None and d < 1e-9)))
    flagged = basis.Provider.map(data['target']).to_numpy() == 1
    outpatient = basis.inpatient.to_numpy() == 0
    natural = pattern_rule(basis.inpatient, basis.duration, basis.diagnosis_count)
    summary = []; previous = None
    for s in STRENGTHS:
        pdata, hit = planted[s]; tag = strength_tag(s)
        same4 = bool(np.array_equal(pdata['aggregates'][EXTRA_COLS].to_numpy(dtype=float),
                                    data['aggregates'][EXTRA_COLS].to_numpy(dtype=float)))
        rows.append(dict(check=f'{tag}_four_scalars_identical', value=same4, passed=same4))
        wrong = int((hit & ~(flagged & outpatient)).sum())
        rows.append(dict(check=f'{tag}_planted_only_in_flagged_outpatient_claims', value=wrong, passed=wrong == 0))
        P = np.nan_to_num(pdata['features'].to_numpy(dtype=float), nan=-9.0); O = np.nan_to_num(F0, nan=-9.0)
        outside = int(np.setdiff1d(np.flatnonzero((P != O).any(axis=1)), np.flatnonzero(hit)).size)
        rows.append(dict(check=f'{tag}_only_planted_claims_change', value=outside, passed=outside == 0))
        share = float(hit[flagged & outpatient].mean())
        rows.append(dict(check=f'{tag}_planted_share_near_nominal', value=share, passed=bool(abs(share - s) < 0.005)))
        if previous is not None:
            nested = bool(not (previous & ~hit).any())
            rows.append(dict(check=f'{tag}_contains_every_weaker_plant', value=nested, passed=nested))
        previous = hit
        now = pattern_rule(basis.inpatient, np.where(hit, PLANT['duration_days'], basis.duration),
                           np.where(hit, PLANT['diagnosis_count'], basis.diagnosis_count))
        per_provider = pd.Series(hit.astype(int)).groupby(basis.Provider.to_numpy()).sum()
        fl = [p for p in per_provider.index if data['target'][p] == 1]
        summary.append(dict(strength=s, planted_claims=int(hit.sum()), flagged_providers=len(fl),
                            flagged_providers_with_a_planted_claim=int((per_provider.loc[fl] > 0).sum()),
                            median_planted_per_flagged_provider=float(per_provider.loc[fl].median()),
                            pattern_rate_flagged_outpatient=float(now[flagged & outpatient].mean()),
                            pattern_rate_other_outpatient=float(now[~flagged & outpatient].mean()),
                            natural_rate_flagged_outpatient=float(natural[flagged & outpatient].mean()),
                            natural_rate_other_outpatient=float(natural[~flagged & outpatient].mean())))
    for r in rows: print('Plant check:', r, flush=True)
    summary = pd.DataFrame(summary); print(summary.to_string(index=False), flush=True)
    summary.to_csv(OUT / 'plant_summary.csv', index=False); write_json(OUT / 'plant_checks.json', rows)
    failed = [r['check'] for r in rows if not r['passed']]
    assert not failed, f'Plant checks failed: {failed}'
    return rows
