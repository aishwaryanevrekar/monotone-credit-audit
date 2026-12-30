"""Modal deployment for the full monotonicity benchmark.

Cost controls, hard budget $50:
  - Classical models (CPU) run first, in parallel (cheap, fast) -> cost checkpoint.
  - Foundation models (GPU) run second, bounded concurrency -> cost checkpoint.
  - Each job has its own timeout; nothing runs unbounded.
  - Results are written to a Modal Volume as they complete (checkpointed), so a
    stopped run never loses already-finished work.

Run with:  modal run modal_app.py
"""
import itertools
import json

import modal

app = modal.App("monotone-credit-audit")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl")
    .pip_install(
        "pandas", "numpy", "scikit-learn", "openpyxl", "xlrd",
        "lightgbm", "xgboost", "catboost",
        "tabicl", "tabpfn", "tabdpt",
        "autogluon.tabular[mitra]",
        "einx==0.4.3",  # pin: autogluon's resolver was pulling an einx build
                        # incompatible with its own Mitra integration
    )
    .env({
        # torch.compile's traced graphs pick GPU attention kernels that T4
        # doesn't support ("No available kernel") and can hit compiler bugs
        # on dynamic shapes ("InductorError"); disable it process-wide so
        # every op (incl. inside tabicl/tabpfn/tabdpt/autogluon) runs eager.
        "TORCHDYNAMO_DISABLE": "1",
        # TabPFN's own recommended fix for CUDA OOM on larger test batches:
        # chunk test-row inference internally instead of one big batch.
        "TABPFN_MAX_BATCHED_TEST_ROWS": "256",
    })
    .add_local_dir("src", remote_path="/root/src")
    .add_local_file("data/download_data.py", remote_path="/root/data/download_data.py")
)

volume = modal.Volume.from_name("monotone-credit-audit-data", create_if_missing=True)
DATA_DIR = "/data"

DATASETS = ["givemecredit", "taiwan", "german"]
CLASSICAL_MODELS = ["lightgbm", "xgboost", "catboost", "logistic", "mlp"]
FOUNDATION_MODELS = ["tabicl", "tabpfn", "mitra"]
# tabdpt excluded: crashes on every job with "No available kernel" from
# PyTorch's attention dispatch, on both T4 and L4 GPUs, even with
# torch.compile disabled — an unresolved GPU kernel incompatibility,
# documented as a known limitation rather than chased further.
SEEDS = [0, 1, 2]

# Keeps the exhaustive audit affordable at scale; same caps used in the local smoke test.
MAX_PEOPLE = 300
MAX_COMBOS = 256


@app.function(image=image, volumes={DATA_DIR: volume}, timeout=600)
def download_datasets():
    import sys
    sys.path.insert(0, "/root")
    sys.path.insert(0, "/root/data")
    import download_data
    download_data.RAW = __import__("pathlib").Path(DATA_DIR) / "raw"
    download_data.main()
    volume.commit()
    return "ok"


def _json_default(o):
    if hasattr(o, "item"):  # numpy scalar (int64, float64, ...)
        return o.item()
    return str(o)


def _run_job(model_name: str, dataset_name: str, seed: int):
    import sys
    sys.path.insert(0, "/root/src")
    from pathlib import Path
    import json as json_mod
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score

    existing = Path(DATA_DIR) / "results" / f"{model_name}__{dataset_name}__seed{seed}.json"
    if existing.exists():
        return json_mod.loads(existing.read_text())

    import data_prep
    import models as models_mod
    import audit as audit_mod

    data_prep.RAW = Path(DATA_DIR) / "raw"

    try:
        X, y, mono, ranges = data_prep.LOADERS[dataset_name]()
        X = X.fillna(0)
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=y
        )
        max_people, max_combos = MAX_PEOPLE, MAX_COMBOS
        if model_name == "tabicl" and dataset_name != "german":
            # TabICL on the 2 largest datasets was looping in GPU OOM
            # retries for 90+ minutes with zero completions even on a 24GB
            # L4 - its per-prediction attention cost is too heavy at this
            # scale. Shrink the audit itself so it actually finishes.
            max_people, max_combos = 60, 64
        if model_name in FOUNDATION_MODELS and len(Xte) > max_people:
            # In-context models score every test row in one attention pass,
            # so a 10k+-row test split (the larger datasets here) OOMs the
            # GPU even with the training context already capped. Subsample
            # the test set itself to the same scale as the audit.
            Xte = Xte.sample(n=max_people, random_state=seed)
            yte = yte.loc[Xte.index]

        model = models_mod.MODEL_FACTORIES[model_name]()
        model.fit(Xtr, ytr)

        preds = model.predict_proba(Xte)
        auc_before = float(roc_auc_score(yte, preds))

        result = audit_mod.audit_monotonicity(
            model.predict_proba, Xte, mono, ranges,
            max_people=max_people, max_combos=max_combos, seed=seed,
        )

        repaired = audit_mod.repaired_predict_proba(
            model.predict_proba, Xte, mono, ranges, max_combos=max_combos,
        )
        auc_after = float(roc_auc_score(yte, repaired))

        out = {
            "model": model_name,
            "dataset": dataset_name,
            "seed": seed,
            "n_tested": result.n_tested,
            "n_with_violation": result.n_with_violation,
            "violation_rate": result.violation_rate,
            "auc_before": auc_before,
            "auc_after_repair": auc_after,
            "auc_cost": auc_before - auc_after,
            "examples": result.examples[:3],
        }
    except Exception as e:
        # A single model/dataset combo failing (a real bug, a transient cloud
        # issue) must never take down the other 35 jobs in the batch. Report
        # it as data instead of raising, and don't mark it done: a later
        # rerun (after a fix) will retry it, since no success file gets
        # written for it below.
        import traceback
        err_out = {
            "model": model_name,
            "dataset": dataset_name,
            "seed": seed,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-2000:],
        }
        out_dir = Path(DATA_DIR) / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        err_fname = out_dir / f"{model_name}__{dataset_name}__seed{seed}.error.json"
        err_fname.write_text(json_mod.dumps(err_out, default=_json_default))
        volume.commit()
        return err_out

    out_dir = Path(DATA_DIR) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir / f"{model_name}__{dataset_name}__seed{seed}.json"
    fname.write_text(json.dumps(out, default=_json_default))
    volume.commit()
    return out


def _run_job_with_cleanup(model_name: str, dataset_name: str, seed: int):
    # Each container is reused across multiple jobs; without this, one
    # job's leftover GPU allocations can OOM the next job even though that
    # job alone would easily fit (seen with TabICL on a 300-row test set).
    try:
        return _run_job(model_name, dataset_name, seed)
    finally:
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


@app.function(
    image=image, volumes={DATA_DIR: volume}, timeout=900, max_containers=6,
)
def run_classical_job(model_name: str, dataset_name: str, seed: int):
    return _run_job(model_name, dataset_name, seed)


@app.function(
    # L4 has 24GB VRAM vs T4's 16GB (~37% pricier: $0.74/hr vs $0.54/hr) —
    # the real fix for the recurring OOM crashes on the larger datasets.
    # 7200s: TabICL on the 2 largest datasets still exceeded 3600s —
    # consistently the slowest of the 3 models at exhaustive-audit scale.
    image=image, volumes={DATA_DIR: volume}, gpu="L4", timeout=7200,
    max_containers=20,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_foundation_job(model_name: str, dataset_name: str, seed: int):
    return _run_job_with_cleanup(model_name, dataset_name, seed)


@app.local_entrypoint()
def main():
    print("Downloading datasets into the Modal volume...")
    download_datasets.remote()

    print("\n=== Phase 1: classical models (CPU, parallel) ===")
    classical_jobs = list(itertools.product(CLASSICAL_MODELS, DATASETS, SEEDS))
    for out in run_classical_job.starmap(classical_jobs, return_exceptions=True):
        if isinstance(out, BaseException) or "error" in out:
            print(f"  FAILED {out}")
            continue
        print(
            f"  {out['model']:10s} {out['dataset']:14s} seed={out['seed']} "
            f"violation_rate={out['violation_rate']:.3f} "
            f"auc_cost={out['auc_cost']:.4f}"
        )

    print(
        "\nPhase 1 done. Check https://modal.com/settings/nevrekaraishwarya/usage "
        "for the actual dollar cost so far before Phase 2 (GPU foundation models) "
        "runs — it's the expensive part."
    )
    print("Re-run with RUN_PHASE2=1 to continue (see bottom of this file).")

    import os
    if os.environ.get("RUN_PHASE2") != "1":
        return

    print("\n=== Phase 2: foundation models (GPU, bounded parallel) ===")
    foundation_jobs = list(itertools.product(FOUNDATION_MODELS, DATASETS, SEEDS))
    for out in run_foundation_job.starmap(foundation_jobs, return_exceptions=True):
        if isinstance(out, BaseException) or "error" in out:
            print(f"  FAILED {out}")
            continue
        print(
            f"  {out['model']:10s} {out['dataset']:14s} seed={out['seed']} "
            f"violation_rate={out['violation_rate']:.3f} "
            f"auc_cost={out['auc_cost']:.4f}"
        )

    print("\nAll done. Results are in the 'monotone-credit-audit-data' Modal volume under /results.")
