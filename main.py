import argparse
import itertools
import os
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nested", action="store_true")
    args = parser.parse_args()
    for key, value in {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "4"}.items():
        if args.nested:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from data import load

SEED = 20261214


def best_grades(cell, y):
    n = np.bincount(cell)
    s = np.bincount(cell, weights=y)
    grades = np.array(list(itertools.product(range(5, 9), repeat=len(n))))
    d = grades - y.mean()
    qwk = 2 * (d @ (s - n * y.mean())) / (len(y) * y.var() + d**2 @ n)
    i = qwk.argmax()
    return qwk[i], grades[i]


def bins(x):
    return np.searchsorted([10, 11, 12, 13], x.alcohol, side="right")


def table(x, y, test, fine=False):
    a, b = bins(x), bins(test)
    grid = np.arange(.10, .901, .05) if fine else np.arange(.20, .81, .10)
    best = -np.inf
    for p in np.unique(np.quantile(x.pH[a == 3], grid)):
        cell = np.where((a == 3) & (x.pH > p), 5, a)
        score, grades = best_grades(cell, y)
        if score > best:
            best, threshold, g = score, p, grades
    if fine:
        return threshold
    return g[np.where((b == 3) & (test.pH > threshold), 5, b)]


def development(x, y):
    groups = np.unique(x, axis=0, return_inverse=True)[1].ravel()
    folds = StratifiedGroupKFold(20, shuffle=True, random_state=SEED)
    use = np.ones(len(y), dtype=bool)
    for _, va in itertools.islice(folds.split(x, y, groups), 3):
        use[va] = False
    return use, groups[use]


def adjusted(x, y, test, hinge, middle):
    a, b = bins(x), bins(test)
    k, grades = best_grades(a, y)
    pred = grades[b]

    def project(train_mask, test_mask, columns, alpha, bend):
        def transform(frame):
            z = frame[columns].to_numpy()
            if bend:
                z = np.column_stack([z, np.maximum(frame.alcohol.to_numpy() - 12.8, 0)])
            return z

        scale = StandardScaler().fit(transform(x[train_mask]))
        u = scale.transform(transform(x[train_mask])).clip(-3, 3)
        v = scale.transform(transform(test[test_mask])).clip(-3, 3)
        target = y[train_mask]
        coef = Ridge(alpha=alpha).fit(u, target).coef_
        estimate = target.mean() + v @ coef - (u @ coef).mean()
        pred[test_mask] = np.rint(y.mean() + (estimate - y.mean()) / k).clip(5, 8).astype(int)

    project(a >= 3, b >= 3, ["pH", "alcohol"], 100, hinge)
    if middle:
        project(a == 2, b == 2, [c for c in x if c != "alcohol"], 800, False)
    return pred


def blend(x, y, test, seed):
    common = dict(n_estimators=500, learning_rate=.03, subsample=.8,
                  colsample_bytree=.8, reg_lambda=1., random_state=seed, n_jobs=8)
    models = [
        LGBMRegressor(num_leaves=15, min_child_samples=50, subsample_freq=1, verbose=-1, **common),
        XGBRegressor(max_depth=4, min_child_weight=10, tree_method="hist", **common),
        CatBoostRegressor(iterations=500, learning_rate=.05, depth=6, random_seed=seed,
                          verbose=False, thread_count=8, allow_writing_files=False),
    ]
    return np.mean([m.fit(x, y).predict(test) for m in models], axis=0)


def lower_bands(x, y, test, inner, scores):
    a, b = bins(x), bins(test)
    cut = table(x, y, test, fine=True)
    base = np.tile(np.where((a == 3) & (x.pH > cut), 8, a), len(inner))
    target = np.tile(y, len(inner))
    s = inner.ravel()
    limits = np.full(3, np.inf)

    def evaluate(thresholds):
        groups = base.copy()
        for i, t in enumerate(thresholds):
            groups[(base == i) & (s > t)] = 5 + i
        used, index = np.unique(groups, return_inverse=True)
        k, best = best_grades(index.ravel(), target)
        grades = np.zeros(9, dtype=int)
        grades[used] = best
        for i in range(3):
            if grades[i + 5] == 0:
                grades[i + 5] = grades[i]
        return k, grades

    for _ in range(2):
        for i in range(3):
            opts = [np.inf, *np.unique(np.quantile(s[base == i], np.arange(.05, .951, .05)))]
            best = -np.inf
            for t in opts:
                trial = limits.copy()
                trial[i] = t
                k, _ = evaluate(trial)
                if k > best:
                    best, limits = k, trial
    _, grades = evaluate(limits)
    cell = b.copy()
    for i, t in enumerate(limits):
        cell[(b == i) & (scores > t)] = 5 + i
    return grades[cell]


def hybrid(x, y, test):
    pred = adjusted(x, y, test, True, False)
    inner = np.empty((3, len(y)))
    for r in range(3):
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED + r)
        for k, (tr, va) in enumerate(folds.split(x, y)):
            inner[r, va] = blend(x.iloc[tr], y[tr], x.iloc[va], SEED + 100 * r + k)
    lower = lower_bands(x, y, test, inner, blend(x, y, test, SEED))
    return np.where(bins(test) < 3, lower, pred)


def predict(x, y, test, nested):
    result = {
        "S2_R2_dev": table(x, y, test),
        "H1_hinge_ridge_all": adjusted(x, y, test, True, True),
        "H2_smooth_all": adjusted(x, y, test, False, False),
    }
    if nested:
        result["H3_hinge_hybrid_all"] = hybrid(x, y, test)
    return result


def validate(x, y, groups, nested):
    from sklearn.metrics import cohen_kappa_score

    results = {}
    for r in range(5):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1 + r)
        outputs = {}
        for tr, va in folds.split(x, y, groups):
            for name, pred in predict(x.iloc[tr], y[tr], x.iloc[va], nested).items():
                outputs.setdefault(name, np.empty_like(y))[va] = pred
        for name, pred in outputs.items():
            score = cohen_kappa_score(y, pred, labels=np.arange(3, 9), weights="quadratic")
            results.setdefault(name, []).append(score)
    for name, scores in results.items():
        print(name, f"{np.mean(scores):.5f}")


def main(nested):
    train, test, sample, features = load()
    x, y = train[features], train.quality.to_numpy()
    x = x.rename(columns=lambda c: c.replace(" ", "_"))
    features_test = test[features].rename(columns=lambda c: c.replace(" ", "_"))
    dev, groups = development(x.to_numpy(), y)
    validate(x[dev], y[dev], groups, nested)
    if nested:
        return
    assert test.id.equals(sample.id)
    out = Path("output")
    out.mkdir(exist_ok=True)
    submissions = {
        "S2_R2_dev": table(x[dev], y[dev], features_test),
        "H1_hinge_ridge_all": adjusted(x, y, features_test, True, True),
        "H2_smooth_all": adjusted(x, y, features_test, False, False),
        "H3_hinge_hybrid_all": hybrid(x, y, features_test),
    }
    for name, pred in submissions.items():
        sample.assign(quality=pred).to_csv(out / (name + ".csv"), index=False, lineterminator="\n")


if __name__ == "__main__":
    main(args.nested)
