"""Loading the claims, provider summaries, folds and nested label budgets."""
from .inputs import *
from .config import *
from .model import Arrays

# SHA-256 of the Kaggle training CSVs
EXPECTED_FILE_SHA256={
 'Train-':'09315a0e0c262ddfb91df15df76b196a80de2ff1001fad46b362b562df2e7e43',
 'Train_Inpatientdata':'395bc2d01a102bf44a26ba4b36c63e7086943eaf2d5d1489c776bf47d1613ac0',
 'Train_Outpatientdata':'f532ed7e25f50d6abf3ba89ceeb2a23e2a352792f90d086b13999a561fd23889',
}

def load_data(data_source, base_source):
    meta=json.loads(base_source.read('experiment_metadata.json'))
    for prefix,expected in EXPECTED_FILE_SHA256.items():
        actual=hashlib.sha256(data_source.read(prefix)).hexdigest()
        assert actual==expected, f'{prefix}: dataset file differs from the one used in earlier runs'
    if data_source.is_zip:
        zip_sha=hashlib.sha256(Path(data_source.zip_path).read_bytes()).hexdigest()
        assert zip_sha==meta['dataset_sha256'], 'archive.zip differs from the baseline run'
    else:
        print('archive.zip was extracted by Kaggle; verified by per-file SHA-256 instead.',flush=True)
    splits=pd.read_csv(io.BytesIO(base_source.read('provider_splits_seed42.csv')))
    assert splits.Provider.is_unique and set(splits.split)=={'train','validation','test'}
    keep={'train','validation'} if MERGE_VALIDATION else {'train'}
    dev=splits[splits.split.isin(keep)].sort_values('Provider').reset_index(drop=True)
    held_out=set(splits[splits.split=='test'].Provider)
    assert not set(dev.Provider)&held_out and len(held_out)==812
    assert (len(dev),int(dev.target.sum()))==(4598,430), (len(dev),int(dev.target.sum()))
    def read(prefix):
        return pd.read_csv(io.BytesIO(data_source.read(prefix)),low_memory=False)
    labels=read('Train-').set_index('Provider').PotentialFraud.map({'No':0,'Yes':1})
    assert all(labels[p]==y for p,y in zip(dev.Provider,dev.target))
    ip=read('Train_Inpatientdata'); ip['inpatient']=1
    op=read('Train_Outpatientdata'); op['inpatient']=0
    claims=pd.concat([ip,op],ignore_index=True)
    claims=claims[claims.Provider.isin(dev.Provider)].reset_index(drop=True)
    assert claims.ClaimID.is_unique and set(claims.Provider)==set(dev.Provider)
    for c in ['InscClaimAmtReimbursed','DeductibleAmtPaid']:
        claims[c]=pd.to_numeric(claims[c],errors='coerce')
    duration=(pd.to_datetime(claims.ClaimEndDt,errors='coerce')-pd.to_datetime(claims.ClaimStartDt,errors='coerce')).dt.days
    claims['duration']=duration.mask(duration<0)
    claims['diagnosis_count']=claims[[f'ClmDiagnosisCode_{i}' for i in range(1,11)]].notna().sum(axis=1)
    claims['procedure_count']=claims[[f'ClmProcedureCode_{i}' for i in range(1,7)]].notna().sum(axis=1)
    f=pd.DataFrame(dict(inpatient=claims.inpatient,reimbursement=claims.InscClaimAmtReimbursed,
                        deductible=claims.DeductibleAmtPaid,duration=claims.duration,
                        diagnosis_count=claims.diagnosis_count,procedure_count=claims.procedure_count))
    for c in ['reimbursement','deductible','duration']:
        f[c+'_missing']=f[c].isna().astype(float)
        f[c]=np.sign(f[c])*np.log1p(np.abs(f[c]))
    g=claims.groupby('Provider')
    agg=g.agg(claim_count=('ClaimID','size'),unique_patients=('BeneID','nunique'),
              inpatient_fraction=('inpatient','mean'),reimbursement_sum=('InscClaimAmtReimbursed','sum'),
              reimbursement_mean=('InscClaimAmtReimbursed','mean'),reimbursement_std=('InscClaimAmtReimbursed','std'),
              reimbursement_max=('InscClaimAmtReimbursed','max'),deductible_mean=('DeductibleAmtPaid','mean'),
              duration_mean=('duration','mean'),duration_max=('duration','max'),
              diagnosis_count_mean=('diagnosis_count','mean'),procedure_count_mean=('procedure_count','mean'))
    agg['claims_per_patient']=agg.claim_count/agg.unique_patients
    agg['deductible_missing_fraction']=g.DeductibleAmtPaid.apply(lambda s:s.isna().mean())
    agg=agg.replace([np.inf,-np.inf],np.nan)
    assert agg.columns.tolist()==meta['feature_columns']
    assert agg[EXTRA_COLS].notna().all().all() and (agg[EXTRA_COLS]>=0).all().all()   # 15 providers bill 0
    assert agg[TRIVIAL_BASELINES].notna().all().all()
    positions={p:np.asarray(ix) for p,ix in g.indices.items()}
    assert sum(map(len,positions.values()))==len(claims)

    def nested_prefixes(frame,seed):
        rng=np.random.default_rng(seed); out={}
        for cls in [0,1]:
            ids=sorted(frame[frame.target==cls].Provider)
            out[cls]=[ids[i] for i in rng.permutation(len(ids))]
        return out

    folds=[]; label_counts=[]
    for fold,(tr,ev) in enumerate(StratifiedKFold(CONFIG['outer_folds'],shuffle=True,
                                  random_state=CONFIG['outer_seed']).split(dev,dev.target),1):
        pool=dev.iloc[tr]; evaluation=dev.iloc[ev]
        fit_full,selection_full=train_test_split(pool,test_size=CONFIG['selection_fraction'],
                                                 stratify=pool.target,random_state=7100+fold)
        fo=nested_prefixes(fit_full,5100+fold); so=nested_prefixes(selection_full,5200+fold)
        budgets={}
        for b in BUDGETS:
            fit=sorted(fo[0][:round(b*len(fo[0]))]+fo[1][:round(b*len(fo[1]))])
            sel=sorted(so[0][:round(b*len(so[0]))]+so[1][:round(b*len(so[1]))])
            assert not set(fit)&set(sel)
            fp=sum(labels[p] for p in fit); sp=sum(labels[p] for p in sel)
            assert sp>=1 and fp>=1
            budgets[budget_tag(b)]=dict(fit=fit,selection=sel)
            label_counts.append(dict(fold=fold,budget=b,pool=len(pool),fit=len(fit),fit_positive=int(fp),
                                     selection=len(sel),selection_positive=int(sp),
                                     evaluation=len(evaluation),evaluation_positive=int(evaluation.target.sum())))
        for small,large in zip(BUDGETS,BUDGETS[1:]):
            for role in ['fit','selection']:
                assert set(budgets[budget_tag(small)][role])<=set(budgets[budget_tag(large)][role])
        ids=dict(pool=sorted(pool.Provider),evaluation=sorted(evaluation.Provider),budgets=budgets)
        assert not set(ids['pool'])&set(ids['evaluation'])
        folds.append(ids)
    print(pd.DataFrame(label_counts).to_string(index=False),flush=True)
    return dict(dev=dev,features=f,aggregates=agg,positions=positions,
                target=dev.set_index('Provider').target.to_dict(),folds=folds,label_counts=label_counts)

def load_claim_extras(data_source, providers, features):
    """Raw claim fields needed for the enriched inputs, aligned row for row with load_data()."""
    def read(prefix): return pd.read_csv(io.BytesIO(data_source.read(prefix)),low_memory=False)
    ip=read('Train_Inpatientdata'); op=read('Train_Outpatientdata')
    claims=pd.concat([ip,op],ignore_index=True)
    claims=claims[claims.Provider.isin(set(providers))].reset_index(drop=True)
    assert len(claims)==len(features), 'claim count differs from load_data'
    amt=pd.to_numeric(claims.InscClaimAmtReimbursed,errors='coerce')
    check=(np.sign(amt)*np.log1p(np.abs(amt))).fillna(-999).to_numpy()
    assert np.allclose(check,features['reimbursement'].fillna(-999).to_numpy()), 'claim order differs from load_data'
    ben=read('Train_Beneficiarydata')
    chronic_cols=[c for c in ben.columns if c.startswith('ChronicCond_')]
    chronic=(ben[chronic_cols]==1).sum(axis=1); chronic.index=ben.BeneID
    start=pd.to_datetime(claims.ClaimStartDt,errors='coerce')
    return pd.DataFrame(dict(Provider=claims.Provider.to_numpy(),BeneID=claims.BeneID.to_numpy(),
                             Physician=claims.AttendingPhysician.to_numpy(),
                             chronic=claims.BeneID.map(chronic).to_numpy(dtype=float),
                             month=start.dt.month.to_numpy(dtype=float),weekday=start.dt.dayofweek.to_numpy(dtype=float)))

def enriched_matrix(extras, pool):
    """Seven extra claim features, computed from claims of `pool` providers only."""
    is_pool=extras.Provider.isin(set(pool)).to_numpy()
    pe=extras[is_pool]
    phys_count=pe.dropna(subset=['Physician']).groupby('Physician').Provider.nunique()
    pat_count=pe.groupby('BeneID').Provider.nunique()
    ph=extras.Physician.map(phys_count).fillna(0).to_numpy(dtype=float)
    pa=extras.BeneID.map(pat_count).fillna(0).to_numpy(dtype=float)
    # "Other" providers: a pool provider is itself counted, so remove it.
    ph=np.maximum(ph-(is_pool & extras.Physician.notna().to_numpy()),0)
    pa=np.maximum(pa-is_pool,0)
    m=extras.month.to_numpy(); w=extras.weekday.to_numpy()
    raw=np.column_stack([np.log1p(ph),np.log1p(pa),extras.chronic.to_numpy(),
                         np.sin(2*np.pi*(m-1)/12),np.cos(2*np.pi*(m-1)/12),np.sin(2*np.pi*w/7),np.cos(2*np.pi*w/7)])
    imp=SimpleImputer(strategy='median',keep_empty_features=True).fit(raw[is_pool])
    sc=StandardScaler().fit(imp.transform(raw[is_pool]))
    E=sc.transform(imp.transform(raw)).astype('float32')
    assert np.isfinite(E).all() and E.shape[1]==len(ENRICHED_COLUMNS)
    return E

def fold_inputs(data, extras, pool):
    """NumPy inputs for one training pool; imputers, scalers and counts are fitted on `pool` only."""
    agg = data['aggregates']; providers = list(agg.index); pos = data['positions']
    counts = np.array([len(pos[p]) for p in providers]); order = np.concatenate([pos[p] for p in providers])
    claim_mask = np.concatenate([pos[p] for p in pool])
    ci = SimpleImputer(strategy='median', keep_empty_features=True); cs = StandardScaler()
    cs.fit(ci.fit_transform(data['features'].iloc[claim_mask]))
    X9 = cs.transform(ci.transform(data['features'])).astype('float32')
    X16 = np.hstack([X9, enriched_matrix(extras, pool)]).astype('float32')
    ei = SimpleImputer(strategy='median', keep_empty_features=True).fit(agg.loc[pool, EXTRA_COLS])
    es = StandardScaler().fit(np.log1p(ei.transform(agg.loc[pool, EXTRA_COLS])))
    E = es.transform(np.log1p(ei.transform(agg[EXTRA_COLS]))).astype('float32')
    alog = np.sign(agg) * np.log1p(np.abs(agg))
    ai = SimpleImputer(strategy='median', keep_empty_features=True).fit(alog.loc[pool])
    sa = StandardScaler().fit(ai.transform(alog.loc[pool]))
    S14 = sa.transform(ai.transform(alog)).astype('float32')
    xi = SimpleImputer(strategy='median', keep_empty_features=True).fit(agg.loc[pool])
    XA = pd.DataFrame(xi.transform(agg).astype('float32'), index=agg.index, columns=agg.columns)
    assert all(np.isfinite(a).all() for a in (X9, X16, E, S14)) and np.isfinite(XA.to_numpy()).all()
    return dict(A9=Arrays(X9[order], E, counts, providers), A16=Arrays(X16[order], E, counts, providers),
                AS=Arrays(S14, E, np.ones(len(providers), dtype=int), providers), XA=XA,
                types=data['features']['inpatient'].to_numpy()[order].astype(int))

def billing_deciles(data, pool_ids):
    billing = data['aggregates']['reimbursement_sum'].loc[pool_ids]
    return pd.qcut(billing.rank(method='first'), 10, labels=False).to_numpy()
