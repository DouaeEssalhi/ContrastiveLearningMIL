"""Settings of the main study (experiment 1). The control notebooks change a few of them."""
from .inputs import *

RESULTS_ZIP = 'provider_fraud_results.zip'
OUT = Path('./run')  # output folder of a run
OUT.mkdir(parents=True, exist_ok=True)

BUDGETS = [0.10, 0.25, 0.50, 1.00]
SEEDS = [42, 43, 44]
POOLINGS = ['sum_count', 'max_count', 'attention_count']
# the four provider scalars appended after pooling
EXTRA_COLS = ['claim_count', 'unique_patients', 'claims_per_patient', 'reimbursement_sum']
TRIVIAL_BASELINES = ['reimbursement_sum', 'claim_count', 'unique_patients']
ENRICHED_COLUMNS = ['physician_other_providers', 'patient_other_providers', 'patient_chronic_conditions',
                    'month_sin', 'month_cos', 'weekday_sin', 'weekday_cos']
MERGE_VALIDATION = True

# encoder arms (objective=None: no pretraining)
ARMS = {
    'scratch':             dict(objective=None,               enriched=False, matched=False),
    'claim_contrast':      dict(objective='claim_contrast',   enriched=False, matched=False),
    'bag_contrast':        dict(objective='bag_contrast',     enriched=False, matched=False),
    'bag_sum_contrast':    dict(objective='bag_sum_contrast', enriched=False, matched=False),
    'tailored_no_enrich':  dict(objective='tailored',         enriched=False, matched=True),
    'scratch_enriched':    dict(objective=None,               enriched=True,  matched=False),
    'tailored_full':       dict(objective='tailored',         enriched=True,  matched=True),
    'tailored_no_matched': dict(objective='tailored',         enriched=True,  matched=False),
}
REFERENCE = {a: ('scratch_enriched' if s['enriched'] else 'scratch') for a, s in ARMS.items() if s['objective']}

# fine-tuning protocols: same step budget at every label budget
#   cold: random head, head learning rate 10x the encoder's
#   warm: head starts at the logistic model on the four scalars
PROTOCOLS = {'cold': dict(start='cold', lr=1e-3, lr_head=1e-2),
             'warm': dict(start='warm', lr=1e-3, lr_head=1e-3)}
TRAIN = dict(hidden=[64, 32], dropout=0.1, weight_decay=1e-4, batch=16, clip=5.0,
             max_steps=4000, every=50, floor=500, patience=20, train_encoder=True)
PRETRAIN = dict(hidden=[64, 32], projection_dim=32, epochs=20, batch=64, lr=1e-3, weight_decay=1e-4, clip=5.0,
                temperature=0.2, corruption=0.2, subbag=32, small_bag=4)
# matched tuning: 8 configurations per model family
TUNED_MODELS = {'mil_sum': 'sum_count', 'mil_max': 'max_count', 'mil_attention': 'attention_count',
                'aggregate_mlp': 'identity'}
TUNE_SPACE = dict(start=['cold', 'warm'], lr=[1e-3, 3e-3], dropout=[0.1, 0.3])
XGB = dict(rounds=500, patience=30, depth=[2, 4], eta=[0.03, 0.1], child=[1, 5], seeds=[8101, 8102, 8103])
PROBE_C = [0.01, 0.1, 1.0]
PROBE_KINDS = ['log_sum', 'mean', 'max']

CONFIG = dict(version='cv_v10', outer_seed=20261017, outer_folds=3, merge_validation=MERGE_VALIDATION,
              selection_fraction=0.30, budgets=BUDGETS, seeds=SEEDS, poolings=POOLINGS,
              extra_columns=EXTRA_COLS, trivial_baselines=TRIVIAL_BASELINES, arms=ARMS, protocols=PROTOCOLS,
              train=TRAIN, pretrain=PRETRAIN, tuned_models=TUNED_MODELS, tune_space=TUNE_SPACE, tuned_seed=42,
              xgb=XGB, probe_C=PROBE_C, probe_kinds=PROBE_KINDS, equivalence_margin=0.02,
              bootstrap_replicates=1000, bootstrap_seed=777)
CODE_SHA = 'cv_v10_001'
WORKERS = max(1, min(4, os.cpu_count() or 1))
RUN_FOLDS = [1, 2, 3]

def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))

def budget_tag(b): return f'b{int(round(b * 100)):03d}'
BUDGET_OF = {budget_tag(b): b for b in BUDGETS}

def package(out):
    archive = out.parent / RESULTS_ZIP
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p, p.relative_to(out))
    return archive
