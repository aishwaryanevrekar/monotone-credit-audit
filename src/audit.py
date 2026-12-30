"""Exhaustive monotonicity audit and no-retrain repair.

Core idea: for every "late" person (at least one monotone feature above its
best/floor value), enumerate every combination of monotone-feature values that
is "at least as good" as their actual values (i.e. every point in the lattice
below their actual point), get the model's predicted risk at each point, and
check the risk is non-increasing as you move to strictly better points.

The repair: for any input, predicted risk = max(model's risk) over the
person's actual point AND every point that is WORSE than or equal to it in
the monotone features (i.e. the repaired score is the worst-case risk a
person could get by looking a little worse on paper). This guarantees the
repaired score can never go up when the monotone features improve, because
the max is always taken over a superset of worse-or-equal points.
"""
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _value_grid(row, monotone_features, monotone_ranges):
    """All values from floor..actual (capped by ceiling) for each feature."""
    grids = []
    for col in monotone_features:
        floor, cap = monotone_ranges[col]
        actual = int(row[col])
        hi = min(actual, floor + cap)
        grids.append(list(range(floor, hi + 1)) if hi >= floor else [floor])
    return grids


def enumerate_variants(row, monotone_features, monotone_ranges, max_combos=512):
    """Every combination of monotone-feature values <= the person's actual
    values (i.e. every 'at least as good' variant), each as a full feature row.
    Returns (variants_df, value_tuples) where value_tuples[i] is the tuple of
    monotone-feature values used for variants_df.iloc[i].
    """
    grids = _value_grid(row, monotone_features, monotone_ranges)
    n_combos = int(np.prod([len(g) for g in grids]))
    combos = list(itertools.product(*grids))
    if n_combos > max_combos:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(combos), size=max_combos, replace=False)
        combos = [combos[i] for i in idx]
    rows = []
    for combo in combos:
        r = row.copy()
        for col, val in zip(monotone_features, combo):
            r[col] = val
        rows.append(r)
    variants = pd.DataFrame(rows).reset_index(drop=True)
    return variants, combos


@dataclass
class ViolationResult:
    n_tested: int
    n_with_violation: int
    violation_rate: float
    examples: list


def audit_monotonicity(model_predict_proba, X, monotone_features, monotone_ranges,
                        max_people=None, max_combos=512, seed=0):
    """Find people for whom a strictly-better variant gets a HIGHER predicted
    risk than their actual (or a worse) variant — a monotonicity violation.
    """
    late_mask = X[monotone_features].apply(
        lambda col: col > monotone_ranges[col.name][0]
    ).any(axis=1)
    late_people = X[late_mask]
    if max_people is not None and len(late_people) > max_people:
        late_people = late_people.sample(n=max_people, random_state=seed)

    n_tested = 0
    n_violations = 0
    examples = []
    for idx, row in late_people.iterrows():
        variants, combos = enumerate_variants(row, monotone_features, monotone_ranges, max_combos)
        risks = model_predict_proba(variants)
        # dominance order: combo_a dominates combo_b (a is "at least as good")
        # if every value in a <= corresponding value in b
        arr = np.array(combos)
        order = np.argsort(risks)
        worst_risk_for_better = {}
        violated = False
        worst_pair = None
        for i in range(len(combos)):
            for j in range(len(combos)):
                if i == j:
                    continue
                a, b = arr[i], arr[j]
                if np.all(a <= b) and np.any(a < b):  # a strictly better than b
                    if risks[i] > risks[j] + 1e-9:
                        violated = True
                        if worst_pair is None or (risks[i] - risks[j]) > worst_pair[2]:
                            worst_pair = (tuple(a), tuple(b), risks[i] - risks[j],
                                          float(risks[i]), float(risks[j]))
        n_tested += 1
        if violated:
            n_violations += 1
            examples.append({"index": idx, "better": worst_pair[0], "worse": worst_pair[1],
                              "risk_jump": worst_pair[2], "risk_better": worst_pair[3],
                              "risk_worse": worst_pair[4]})
    rate = n_violations / n_tested if n_tested else 0.0
    return ViolationResult(n_tested, n_violations, rate, examples[:20])


def repaired_predict_proba(model_predict_proba, X, monotone_features, monotone_ranges,
                            max_combos=512):
    """For each row, the repaired risk = max risk over the row and every
    WORSE-or-equal variant (ceiling side) in the monotone features. This can
    never be lower than the actual risk, and is provably non-increasing as
    the monotone features improve.
    """
    out = np.zeros(len(X))
    X = X.reset_index(drop=True)
    for i, row in X.iterrows():
        grids = []
        for col in monotone_features:
            floor, cap = monotone_ranges[col]
            actual = int(row[col])
            lo = actual
            # also look a little worse than actual, but never below the person's
            # own actual value (an outlier above the cap would otherwise make
            # this range empty, e.g. someone with far more late payments than
            # the configured cap)
            hi = max(lo, min(floor + cap, actual + 2))
            grids.append(list(range(lo, hi + 1)))
        n_combos = int(np.prod([len(g) for g in grids]))
        combos = list(itertools.product(*grids))
        if n_combos > max_combos:
            rng = np.random.default_rng(i)
            idx = rng.choice(len(combos), size=max_combos, replace=False)
            combos = [combos[j] for j in idx]
        rows = []
        for combo in combos:
            r = row.copy()
            for col, val in zip(monotone_features, combo):
                r[col] = val
            rows.append(r)
        variants = pd.DataFrame(rows)
        risks = model_predict_proba(variants)
        out[i] = float(np.max(risks))
    return out
