"""Locating the Kaggle inputs (zip or extracted CSVs) and the shared imports."""
import os
# one BLAS thread per worker process
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_var] = '1'
import sys, io, json, zipfile, hashlib, time, itertools, importlib, subprocess, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
except Exception:
    threadpool_limits = None
try:
    import xgboost as xgb
except ImportError:  # only the XGBoost jobs need it
    xgb = None

SEARCH_ROOTS = [Path('/kaggle/input'), Path('/content'), Path('/content/drive/MyDrive/provider_fraud'), Path('.')]

# Kaggle may extract archive.zip, so inputs are read from the zip or from the loose CSVs.
class Source:
    def __init__(self, label, zip_path=None, files=None):
        self.label = label; self.zip_path = zip_path; self.files = files or {}
        self._zip = zipfile.ZipFile(zip_path) if zip_path else None
    @property
    def is_zip(self): return self._zip is not None
    def _match(self, prefix):
        names = self._zip.namelist() if self._zip else list(self.files)
        return sorted(n for n in names if Path(n).name.startswith(prefix))
    def has(self, prefix): return len(self._match(prefix)) > 0
    def read(self, prefix):
        names = self._match(prefix)
        assert len(names) == 1, f'{self.label}: expected exactly one file starting with {prefix!r}, found {names}'
        return self._zip.read(names[0]) if self._zip else Path(self.files[names[0]]).read_bytes()

def _index_files(root):
    return {str(q): str(q) for q in root.rglob('*') if q.is_file()}

def locate(zip_name, required_prefixes):
    """Find the inputs either as <zip_name> or as its already-extracted members."""
    for root in SEARCH_ROOTS:
        if root.exists():
            hits = sorted(root.rglob(zip_name))
            if hits: return Source(f'{zip_name} (zip at {hits[0]})', zip_path=hits[0])
    for root in SEARCH_ROOTS:
        if root.exists():
            src = Source(f'{zip_name} (extracted under {root})', files=_index_files(root))
            if all(src.has(p) for p in required_prefixes): return src
    return None
