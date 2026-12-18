"""Noisy positive control (experiment 5): the same plant, also given to a share q of unflagged providers."""
from .inputs import *
from .config import *

RATE = 0.05
CONTAMINATION = [0.0, 0.1, 1 / 3, 1.0]
PLANT = dict(seed=20261122, contamination_seed=20261123, rate=RATE, claim_type='outpatient', duration_days=20,
             diagnosis_count=9, pattern_rule='outpatient claim, duration >= 20 days, >= 9 diagnosis codes')
def cond_tag(q): return f'q{int(round(q * 100)):03d}'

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

def contamination_draws(data):
    """One uniform draw per unflagged development provider, in sorted provider order, from a fixed seed."""
    unflagged = np.array(sorted(p for p, y in data['target'].items() if y == 0))
    return pd.Series(np.random.default_rng(PLANT['contamination_seed']).random(len(unflagged)), index=unflagged)

def behaving_providers(data, q):
    """Providers carrying the pattern: every flagged provider plus unflagged ones whose draw is below q."""
    v = contamination_draws(data)
    return {p for p, y in data['target'].items() if y == 1} | set(v.index[v.to_numpy() < q])

def plant(data, basis, q):
    """Copy of `data` with the noisy-control plant at contamination level q."""
    u = np.random.default_rng(PLANT['seed']).random(len(basis))        # one draw per claim, the same as in v13
    behaving = behaving_providers(data, q)
    hit = basis.Provider.isin(behaving).to_numpy() & (basis.inpatient.to_numpy() == 0) & (u < RATE)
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
    return out, hit, behaving

def plant_checks(data, basis, planted):
    """Checks on the planted data; the run stops if one fails."""
    rows = []
    F0 = np.nan_to_num(data['features'].to_numpy(dtype=float), nan=-9.0)
    target = basis.Provider.map(data['target']).to_numpy()
    flagged = target == 1
    outpatient = basis.inpatient.to_numpy() == 0
    natural = pattern_rule(basis.inpatient, basis.duration, basis.diagnosis_count)
    unflagged_ids = [p for p, y in data['target'].items() if y == 0]
    hit0 = planted[0.0][1]
    u = np.random.default_rng(PLANT['seed']).random(len(basis))
    v13_rule = flagged & outpatient & (u < RATE)
    rows.append(dict(check='q000_equals_v13_plant_at_5pct', value=int((hit0 != v13_rule).sum()), passed=bool(np.array_equal(hit0, v13_rule))))
    summary, per_provider = [], {}
    previous = None
    for q in sorted(CONTAMINATION):
        pdata, hit, behaving = planted[q]; tag = cond_tag(q)
        same4 = bool(np.array_equal(pdata['aggregates'][EXTRA_COLS].to_numpy(dtype=float),
                                    data['aggregates'][EXTRA_COLS].to_numpy(dtype=float)))
        rows.append(dict(check=f'{tag}_four_scalars_identical', value=same4, passed=same4))
        in_behaving = basis.Provider.isin(behaving).to_numpy()
        wrong = int((hit & ~(in_behaving & outpatient)).sum())
        rows.append(dict(check=f'{tag}_planted_only_in_behaving_outpatient_claims', value=wrong, passed=wrong == 0))
        P = np.nan_to_num(pdata['features'].to_numpy(dtype=float), nan=-9.0)
        outside = int(np.setdiff1d(np.flatnonzero((P != F0).any(axis=1)), np.flatnonzero(hit)).size)
        rows.append(dict(check=f'{tag}_only_planted_claims_change', value=outside, passed=outside == 0))
        share = float(hit[in_behaving & outpatient].mean())
        rows.append(dict(check=f'{tag}_planted_share_near_{RATE:.0%}', value=share, passed=bool(abs(share - RATE) < 0.005)))
        same_flagged = bool(np.array_equal(hit & flagged, hit0 & flagged))
        rows.append(dict(check=f'{tag}_flagged_plants_identical_to_q000', value=same_flagged, passed=same_flagged))
        n_unfl = len([p for p in unflagged_ids if p in behaving])
        share_q = n_unfl / len(unflagged_ids)
        rows.append(dict(check=f'{tag}_contaminated_share_near_q', value=share_q, passed=bool(abs(share_q - q) < 0.03)))
        if q == 0.0: rows.append(dict(check='q000_no_unflagged_provider_contaminated', value=n_unfl, passed=n_unfl == 0))
        if q == 1.0: rows.append(dict(check='q100_every_unflagged_provider_contaminated', value=n_unfl, passed=n_unfl == len(unflagged_ids)))
        if previous is not None:
            nested = bool(previous[0] <= behaving and not (previous[1] & ~hit).any())
            rows.append(dict(check=f'{tag}_contains_every_smaller_q', value=nested, passed=nested))
        previous = (behaving, hit)
        now = pattern_rule(basis.inpatient, np.where(hit, PLANT['duration_days'], basis.duration),
                           np.where(hit, PLANT['diagnosis_count'], basis.diagnosis_count))
        counts = pd.Series(hit.astype(int)).groupby(basis.Provider.to_numpy()).sum()
        per_provider[tag] = counts
        fl = [p for p in counts.index if data['target'][p] == 1]; un = [p for p in counts.index if data['target'][p] == 0]
        fl_with = int((counts.loc[fl] > 0).sum()); un_with = int((counts.loc[un] > 0).sum())
        summary.append(dict(contamination=round(q, 4), unflagged_providers_contaminated=n_unfl,
                            planted_claims=int(hit.sum()), planted_claims_flagged=int((hit & flagged).sum()),
                            planted_claims_unflagged=int((hit & ~flagged).sum()),
                            flagged_providers_with_pattern=fl_with, unflagged_providers_with_pattern=un_with,
                            flagged_share_among_providers_with_pattern=(fl_with / (fl_with + un_with)) if fl_with + un_with else float('nan'),
                            median_planted_per_flagged_provider=float(counts.loc[fl].median()),
                            pattern_rate_flagged_outpatient=float(now[flagged & outpatient].mean()),
                            pattern_rate_other_outpatient=float(now[~flagged & outpatient].mean()),
                            natural_rate_flagged_outpatient=float(natural[flagged & outpatient].mean()),
                            natural_rate_other_outpatient=float(natural[~flagged & outpatient].mean())))
    for r in rows: print('Plant check:', r, flush=True)
    summary = pd.DataFrame(summary); print(summary.to_string(index=False), flush=True)
    summary.to_csv(OUT / 'plant_summary.csv', index=False); write_json(OUT / 'plant_checks.json', rows)
    providers = pd.DataFrame(dict(Provider=sorted(data['target'])))
    providers['target'] = providers.Provider.map(data['target'])
    providers['contamination_draw'] = providers.Provider.map(contamination_draws(data))
    providers['outpatient_claims'] = providers.Provider.map(pd.Series(outpatient.astype(int)).groupby(basis.Provider.to_numpy()).sum())
    for tag, counts in per_provider.items(): providers[f'planted_{tag}'] = providers.Provider.map(counts).fillna(0).astype(int)
    providers.to_csv(OUT / 'plant_providers.csv', index=False)
    failed = [r['check'] for r in rows if not r['passed']]
    assert not failed, f'Plant checks failed: {failed}'
    return rows
