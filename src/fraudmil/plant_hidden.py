"""Hidden-pattern control (experiment 6): swapping amounts between high-billed claims and simple visits, and the rule-aware reference."""
from .inputs import *
from .config import *
from .jobs import CTX, eval_ap, run_dir, save_run, y_of

THRESHOLD = 1000.0
STRENGTHS = [0.0, 0.25, 0.5, 1.0]
PLANT = dict(seed=20261124, pair_seed=20261125, threshold=THRESHOLD, claim_type='outpatient',
             recipient='same-day outpatient claim with exactly one diagnosis code and an amount below the threshold',
             donor='outpatient claim of the same provider with an amount at or above the threshold that is not itself such a visit',
             pattern_rule='outpatient claim, same day, exactly one diagnosis code, amount at or above the threshold')
def cond_tag(s): return f's{int(round(s * 100)):03d}'

def load_plant_basis(data_source, data):
    """Raw claim values the plant uses, aligned row for row with data['features'] (same reading order as load_data)."""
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
                             diagnosis_count=data['features']['diagnosis_count'].to_numpy(dtype=float),
                             amount=amt.to_numpy(dtype=float)))

def simple_visit(basis):
    """Same-day outpatient claims with exactly one diagnosis code and a recorded amount."""
    return ((basis.inpatient.to_numpy() == 0) & (np.nan_to_num(basis.duration.to_numpy(dtype=float), nan=-1.0) == 0)
            & (basis.diagnosis_count.to_numpy(dtype=float) == 1) & basis.amount.notna().to_numpy())

def pattern_rule(basis, amount):
    """Claims that look like the planted pattern, whether planted or natural: a simple visit billed at the threshold or more."""
    return simple_visit(basis) & (np.nan_to_num(np.asarray(amount, dtype=float), nan=-1.0) >= THRESHOLD)

def cell_counts(basis, amount):
    """Provider counts of outpatient claims by type (simple visit or other) and amount (above or below the threshold)."""
    simple = simple_visit(basis); outp = basis.inpatient.to_numpy() == 0
    hi = np.nan_to_num(np.asarray(amount, dtype=float), nan=-1.0) >= THRESHOLD
    prov = basis.Provider.to_numpy()
    cells = dict(simple_high=simple & hi, simple_low=simple & ~hi, other_high=outp & ~simple & hi, other_low=outp & ~simple & ~hi)
    return pd.DataFrame({k: pd.Series(v.astype(int)).groupby(prov).sum() for k, v in cells.items()})

def eligibility(data, basis):
    """Donors: high-billed non-simple outpatient claims of flagged providers. Recipients: their simple visits billed below the threshold."""
    flagged = basis.Provider.map(data['target']).to_numpy() == 1
    simple = simple_visit(basis); amt = np.nan_to_num(basis.amount.to_numpy(dtype=float), nan=-1.0)
    donor = flagged & (basis.inpatient.to_numpy() == 0) & (amt >= THRESHOLD) & ~simple
    recipient = flagged & simple & (amt < THRESHOLD)
    return donor, recipient

def swap_pairs(data, basis):
    """Fixed pairing of donors with recipients, independent of the strength."""
    u = np.random.default_rng(PLANT['seed']).random(len(basis))
    v = np.random.default_rng(PLANT['pair_seed']).random(len(basis))
    donor, recipient = eligibility(data, basis)
    rows = []
    for p, idx in basis.groupby('Provider').indices.items():
        d = idx[donor[idx]]; r = idx[recipient[idx]]
        d = d[np.argsort(u[d], kind='stable')]; r = r[np.argsort(v[r], kind='stable')]
        k = min(len(d), len(r))
        rows.append(pd.DataFrame(dict(Provider=p, donor=d[:k], recipient=r[:k], draw=u[d[:k]])))
    return pd.concat(rows, ignore_index=True)

def plant(data, basis, pairs, s):
    """Copy of `data` in which the pairs whose draw is below s swap their amounts."""
    move = pairs[pairs.draw.to_numpy() < s]
    d = move.donor.to_numpy(dtype=int); r = move.recipient.to_numpy(dtype=int)
    amt = basis.amount.to_numpy(dtype=float, copy=True)
    amt[d], amt[r] = basis.amount.to_numpy(dtype=float)[r], basis.amount.to_numpy(dtype=float)[d]
    changed = np.zeros(len(basis), dtype=bool); changed[d] = True; changed[r] = True
    f = data['features'].copy()
    col = f['reimbursement'].to_numpy(dtype=float, copy=True)
    col[changed] = np.sign(amt[changed]) * np.log1p(np.abs(amt[changed]))
    f['reimbursement'] = col
    out = dict(data); out.update(features=f)
    return out, changed, move, amt

def plant_checks(data, basis, pairs, planted):
    """Checks on the planted data; the run stops if one fails."""
    rows = []
    F0 = data['features']; cols = [c for c in F0.columns if c != 'reimbursement']
    target = basis.Provider.map(data['target']).to_numpy(); flagged = target == 1
    outpatient = basis.inpatient.to_numpy() == 0
    amt0 = basis.amount.to_numpy(dtype=float)
    natural = pattern_rule(basis, amt0)
    prov = basis.Provider.to_numpy()
    def per_provider_sorted(a):
        key = np.lexsort((np.nan_to_num(a, nan=-1.0), prov)); return np.nan_to_num(a, nan=-1.0)[key]
    sorted0 = per_provider_sorted(amt0)
    agg = data['aggregates']
    same_pair_provider = bool((basis.Provider.to_numpy()[pairs.donor.to_numpy(dtype=int)] == pairs.Provider.to_numpy()).all()
                              and (basis.Provider.to_numpy()[pairs.recipient.to_numpy(dtype=int)] == pairs.Provider.to_numpy()).all())
    rows.append(dict(check='pairs_within_one_provider', value=same_pair_provider, passed=same_pair_provider))
    distinct = bool(len(np.intersect1d(pairs.donor, pairs.recipient)) == 0 and pairs.donor.is_unique and pairs.recipient.is_unique)
    rows.append(dict(check='each_claim_in_at_most_one_pair', value=distinct, passed=distinct))
    flagged_only = bool(flagged[pairs.donor.to_numpy(dtype=int)].all())
    rows.append(dict(check='pairs_only_in_flagged_providers', value=flagged_only, passed=flagged_only))
    summary, per_provider = [], {}
    previous = None
    for s in sorted(STRENGTHS):
        pdata, changed, move, amt = planted[s]; tag = cond_tag(s)
        P = pdata['features']
        others_same = bool(all(np.array_equal(np.nan_to_num(P[c].to_numpy(dtype=float), nan=-9.0),
                                              np.nan_to_num(F0[c].to_numpy(dtype=float), nan=-9.0)) for c in cols))
        rows.append(dict(check=f'{tag}_other_claim_inputs_identical', value=others_same, passed=others_same))
        moved_rows = np.flatnonzero(np.nan_to_num(P['reimbursement'].to_numpy(dtype=float), nan=-9.0)
                                    != np.nan_to_num(F0['reimbursement'].to_numpy(dtype=float), nan=-9.0))
        outside = int(np.setdiff1d(moved_rows, np.flatnonzero(changed)).size)
        rows.append(dict(check=f'{tag}_only_swapped_claims_change', value=outside, passed=outside == 0))
        wrong = int((changed & ~(flagged & outpatient)).sum())
        rows.append(dict(check=f'{tag}_changes_only_in_flagged_outpatient_claims', value=wrong, passed=wrong == 0))
        same_multiset = bool(np.array_equal(per_provider_sorted(amt), sorted0))
        rows.append(dict(check=f'{tag}_each_provider_keeps_its_amounts', value=same_multiset, passed=same_multiset))
        g = pd.DataFrame(dict(Provider=prov, a=amt)).groupby('Provider').a
        worst = 0.0
        for name, new in (('reimbursement_sum', g.sum()), ('reimbursement_mean', g.mean()),
                          ('reimbursement_std', g.std()), ('reimbursement_max', g.max())):
            old = agg[name].to_numpy(dtype=float); new = new.reindex(agg.index).to_numpy(dtype=float)
            both = np.isfinite(old) & np.isfinite(new)
            worst = max(worst, float(np.max(np.abs(old[both] - new[both]) / np.maximum(1.0, np.abs(old[both])))) if both.any() else 0.0)
            assert np.array_equal(np.isfinite(old), np.isfinite(new)), name
        rows.append(dict(check=f'{tag}_amount_summaries_unchanged', value=worst, passed=worst < 1e-9))
        same_agg = pdata['aggregates'] is agg
        rows.append(dict(check=f'{tag}_provider_aggregates_identical', value=same_agg, passed=same_agg))
        d = move.donor.to_numpy(dtype=int); r = move.recipient.to_numpy(dtype=int)
        now_rule = pattern_rule(basis, amt)
        ok = bool(now_rule[r].all() and (amt[d] < THRESHOLD).all() and not now_rule[d].any())
        rows.append(dict(check=f'{tag}_recipients_match_rule_and_donors_fall_below', value=ok, passed=ok))
        share = float(len(move) / len(pairs)) if len(pairs) else 0.0
        rows.append(dict(check=f'{tag}_swapped_share_of_pairs_near_s', value=share, passed=bool(abs(share - s) < 0.02)))
        if s == 0.0:
            none = int(changed.sum()); rows.append(dict(check='s000_nothing_changes', value=none, passed=none == 0))
        if previous is not None:
            nested = bool(set(map(tuple, previous[['donor', 'recipient']].to_numpy())) <= set(map(tuple, move[['donor', 'recipient']].to_numpy())))
            rows.append(dict(check=f'{tag}_contains_every_smaller_strength', value=nested, passed=nested))
        previous = move
        everyone = sorted(data['target'])
        swaps = move.groupby('Provider').size().reindex(everyone).fillna(0).astype(int)
        rule_counts = pd.Series(now_rule.astype(int)).groupby(prov).sum().reindex(everyone).fillna(0).astype(int)
        per_provider[tag] = (swaps, rule_counts)
        fl_ids = [p for p in swaps.index if data['target'][p] == 1]
        summary.append(dict(strength=s, swaps=int(len(move)), claims_changed=int(changed.sum()),
                            flagged_providers_with_swap=int((swaps.loc[fl_ids] > 0).sum()),
                            median_swaps_per_flagged_provider=float(swaps.loc[fl_ids].median()),
                            rule_rate_flagged_outpatient=float(now_rule[flagged & outpatient].mean()),
                            rule_rate_other_outpatient=float(now_rule[~flagged & outpatient].mean()),
                            natural_rule_rate_flagged_outpatient=float(natural[flagged & outpatient].mean()),
                            natural_rule_rate_other_outpatient=float(natural[~flagged & outpatient].mean())))
    for r_ in rows: print('Plant check:', r_, flush=True)
    summary = pd.DataFrame(summary); print(summary.to_string(index=False), flush=True)
    summary.to_csv(OUT / 'plant_summary.csv', index=False); write_json(OUT / 'plant_checks.json', rows)
    providers = pd.DataFrame(dict(Provider=sorted(data['target'])))
    providers['target'] = providers.Provider.map(data['target'])
    providers['outpatient_claims'] = providers.Provider.map(pd.Series(outpatient.astype(int)).groupby(prov).sum())
    donor, recipient = eligibility(data, basis)
    providers['donors'] = providers.Provider.map(pd.Series(donor.astype(int)).groupby(prov).sum()).fillna(0).astype(int)
    providers['recipients'] = providers.Provider.map(pd.Series(recipient.astype(int)).groupby(prov).sum()).fillna(0).astype(int)
    providers['pairs'] = providers.Provider.map(pairs.groupby('Provider').size()).fillna(0).astype(int)
    for tag, (swaps, rule_counts) in per_provider.items():
        providers[f'swaps_{tag}'] = providers.Provider.map(swaps).fillna(0).astype(int)
        providers[f'rule_claims_{tag}'] = providers.Provider.map(rule_counts).fillna(0).astype(int)
    providers.to_csv(OUT / 'plant_providers.csv', index=False)
    failed = [r_['check'] for r_ in rows if not r_['passed']]
    assert not failed, f'Plant checks failed: {failed}'
    return rows, providers

def rule_aware_runs(cells):
    """Rule-aware reference: logistic model on the four scalars plus outpatient claim counts by type and amount."""
    A = CTX['A9']; out = []
    Z = np.log1p(cells.reindex(A.providers).to_numpy(dtype=float))
    Z = StandardScaler().fit(Z[CTX['pool_rows']]).transform(Z).astype('float32')
    F = np.hstack([A.E, Z])
    for btag, ids in CTX['budgets'].items():
        fit = A.rows(ids['fit'])
        m = LogisticRegression(C=1.0, class_weight='balanced', max_iter=10000).fit(F[fit], y_of(ids['fit']))
        scores = m.decision_function(F[CTX['ev_rows']])
        rec = dict(split=CTX['split'], model='rule_aware_logistic', budget=BUDGET_OF[btag], average_precision=eval_ap(scores),
                   cell_coefficients=dict(zip(cells.columns, np.round(m.coef_[0, -cells.shape[1]:], 4).tolist())))
        save_run(run_dir('baseline') / f'rule_aware_logistic__{btag}.json', rec, scores); out.append(rec)
    return out
