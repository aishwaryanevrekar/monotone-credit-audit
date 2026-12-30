"""Full benchmark, run entirely on a local CPU (no Modal, no GPU, $0 cost).

Scaled down from the Modal plan so it finishes in a reasonable time on a
laptop: smaller train/test subsamples and smaller audit caps. Still a real
benchmark across all 9 models x 3 datasets x 2 seeds, not a toy smoke test.

Results are written to results/*.json as each job finishes (checkpointed),
so the run can be interrupted and resumed without losing finished work.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import data_prep
import models as models_mod
import audit as audit_mod

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

DATASETS = ["german", "taiwan", "givemecredit"]  # smallest first
CLASSICAL_MODELS = ["logistic", "lightgbm", "xgboost", "catboost", "mlp"]
FOUNDATION_MODELS = ["tabicl", "tabpfn", "tabdpt", "mitra"]
ALL_MODELS = CLASSICAL_MODELS + FOUNDATION_MODELS
SEEDS = [0, 1]

TRAIN_SIZE = 1000
TEST_SIZE = 150
MAX_PEOPLE = 50
MAX_COMBOS = 64

_dataset_cache = {}


def get_dataset(name):
    if name not in _dataset_cache:
        _dataset_cache[name] = data_prep.LOADERS[name]()
    return _dataset_cache[name]


def run_job(model_name, dataset_name, seed):
    out_path = RESULTS_DIR / f"{model_name}__{dataset_name}__seed{seed}.json"
    if out_path.exists():
        return json.loads(out_path.read_text()), True  # already done, skip

    X, y, mono, ranges = get_dataset(dataset_name)
    X = X.fillna(0)

    n = len(X)
    if n > TRAIN_SIZE + TEST_SIZE:
        X_sub, _, y_sub, _ = train_test_split(
            X, y, train_size=TRAIN_SIZE + TEST_SIZE, random_state=seed, stratify=y
        )
    else:
        X_sub, y_sub = X, y

    Xtr, Xte, ytr, yte = train_test_split(
        X_sub, y_sub, test_size=min(TEST_SIZE, len(X_sub) // 3),
        random_state=seed, stratify=y_sub,
    )

    t0 = time.time()
    model = models_mod.MODEL_FACTORIES[model_name]()
    model.fit(Xtr, ytr)

    preds = model.predict_proba(Xte)
    auc_before = float(roc_auc_score(yte, preds))

    result = audit_mod.audit_monotonicity(
        model.predict_proba, Xte, mono, ranges,
        max_people=MAX_PEOPLE, max_combos=MAX_COMBOS, seed=seed,
    )

    repaired = audit_mod.repaired_predict_proba(
        model.predict_proba, Xte, mono, ranges, max_combos=MAX_COMBOS,
    )
    auc_after = float(roc_auc_score(yte, repaired))

    out = {
        "model": model_name,
        "dataset": dataset_name,
        "seed": seed,
        "n_train": len(Xtr),
        "n_test": len(Xte),
        "n_tested": result.n_tested,
        "n_with_violation": result.n_with_violation,
        "violation_rate": result.violation_rate,
        "auc_before": auc_before,
        "auc_after_repair": auc_after,
        "auc_cost": auc_before - auc_after,
        "examples": result.examples[:3],
        "runtime_sec": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return out, False


def main():
    jobs = [
        (m, d, s)
        for d in DATASETS
        for m in ALL_MODELS
        for s in SEEDS
    ]
    print(f"Total jobs: {len(jobs)}")
    for i, (model_name, dataset_name, seed) in enumerate(jobs, 1):
        try:
            out, skipped = run_job(model_name, dataset_name, seed)
            tag = "skip" if skipped else "done"
            print(
                f"[{i}/{len(jobs)}] {tag} {model_name:10s} {dataset_name:14s} "
                f"seed={seed} violation_rate={out['violation_rate']:.3f} "
                f"auc_cost={out['auc_cost']:.4f}"
                + ("" if skipped else f" ({out['runtime_sec']}s)")
            )
        except Exception as e:
            print(f"[{i}/{len(jobs)}] FAILED {model_name} {dataset_name} seed={seed}: {e}")
            (RESULTS_DIR / f"{model_name}__{dataset_name}__seed{seed}.error.json").write_text(
                json.dumps({"model": model_name, "dataset": dataset_name, "seed": seed, "error": str(e)})
            )

    print("\nAll jobs done (or recorded as failed). Results in results/*.json")


if __name__ == "__main__":
    main()
