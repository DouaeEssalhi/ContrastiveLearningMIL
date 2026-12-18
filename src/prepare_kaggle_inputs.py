"""Build the second input of the notebooks, provider_fraud_label_budget_results.zip, from data/processed/.

usage: python src/prepare_kaggle_inputs.py --archive path/to/archive.zip [--out .]
"""
import argparse, hashlib, json, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data' / 'processed'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', help='Kaggle archive.zip, to check that it is the file used in the paper')
    ap.add_argument('--out', default='.', help='folder for the zip')
    args = ap.parse_args()
    meta = json.loads((PROCESSED / 'experiment_metadata.json').read_text())
    if args.archive:
        sha = hashlib.sha256(Path(args.archive).read_bytes()).hexdigest()
        if sha != meta['dataset_sha256']:
            raise SystemExit(f'archive.zip differs from the one used in the paper ({sha})')
        print('archive.zip: hash matches')
    out = Path(args.out) / 'provider_fraud_label_budget_results.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in ('experiment_metadata.json', 'provider_splits_seed42.csv'):
            z.write(PROCESSED / name, name)
    print('written', out)

if __name__ == '__main__':
    main()
