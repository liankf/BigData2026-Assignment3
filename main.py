import itertools
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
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


def table(x, y, test):
    a, b = bins(x), bins(test)
    grid = np.arange(.20, .81, .10)
    best = -np.inf
    for p in np.unique(np.quantile(x.pH[a == 3], grid)):
        cell = np.where((a == 3) & (x.pH > p), 5, a)
        score, grades = best_grades(cell, y)
        if score > best:
            best, threshold, g = score, p, grades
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


def predict(x, y, test):
    return {
        "S2_R2_dev": table(x, y, test),
        "H1_hinge_ridge_all": adjusted(x, y, test, True, True),
        "H2_smooth_all": adjusted(x, y, test, False, False),
    }


def validate(x, y, groups):
    from sklearn.metrics import cohen_kappa_score

    results = {}
    for r in range(5):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1 + r)
        outputs = {}
        for tr, va in folds.split(x, y, groups):
            for name, pred in predict(x.iloc[tr], y[tr], x.iloc[va]).items():
                outputs.setdefault(name, np.empty_like(y))[va] = pred
        for name, pred in outputs.items():
            score = cohen_kappa_score(y, pred, labels=np.arange(3, 9), weights="quadratic")
            results.setdefault(name, []).append(score)
    for name, scores in results.items():
        print(name, f"{np.mean(scores):.5f}")


def main():
    train, test, sample, features = load()
    x, y = train[features], train.quality.to_numpy()
    dev, groups = development(x.to_numpy(), y)
    validate(x[dev], y[dev], groups)
    assert test.id.equals(sample.id)
    out = Path("output")
    out.mkdir(exist_ok=True)
    submissions = {
        "S2_R2_dev": table(x[dev], y[dev], test),
        "H1_hinge_ridge_all": adjusted(x, y, test, True, True),
        "H2_smooth_all": adjusted(x, y, test, False, False),
    }
    for name, pred in submissions.items():
        sample.assign(quality=pred).to_csv(out / (name + ".csv"), index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
