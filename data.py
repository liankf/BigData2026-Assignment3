from __future__ import annotations
from pathlib import Path
import pandas as pd
TARGET, ID = ('quality', 'id')
ROUND_DECIMALS = 6

def load(data_dir: str | Path='data'):
    d = Path(data_dir)
    train = pd.read_csv(d / 'train.csv')
    test = pd.read_csv(d / 'test.csv')
    sub = pd.read_csv(d / 'sample_submission.csv')
    feats = [c for c in train.columns if c not in (ID, TARGET)]
    assert feats == [c for c in test.columns if c != ID], 'train/test feature columns differ'
    train[feats] = train[feats].astype(float).round(ROUND_DECIMALS)
    test[feats] = test[feats].astype(float).round(ROUND_DECIMALS)
    q = train[TARGET]
    assert (q == q.round()).all(), 'non-integer quality labels'
    train[TARGET] = q.astype(int)
    return (train, test, sub, feats)
