<div align="center">

# Monotone Credit Audit

**Do today's tabular foundation models punish people for paying on time?**

![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-brightgreen)

</div>

Credit models have a basic rule: if someone's payment history only gets
better, their predicted risk must never go *up*. This project audits whether
4 new pretrained **tabular foundation models** — TabPFN, TabICL, TabDPT, Mitra
— actually obey that rule on real credit data, and repairs them when they
don't, **with no retraining**.

> **Example:** a borrower missed payments Jan–Mar, then paid on time Apr–Jun,
> and scores risk `72`. If they'd *also* paid Jan on time — an objectively
> better history — the same model scores them `78`. Higher risk, for
> behaving better. That's the bug this project finds and fixes.

## How it works

1. **Audit** — for every late-paying borrower, try every "at least as good"
   version of their payment history and check if predicted risk ever goes
   the wrong way.
2. **Repair** — report the worst-case risk across all those versions instead.
   This can't increase as behavior improves, by construction — no retraining,
   no access to model internals.
3. **Benchmark** — across 4 foundation models + 5 classical baselines
   (LightGBM, XGBoost, CatBoost, logistic regression, MLP), on 3 real public
   credit datasets, multiple random seeds.

## Datasets

All public, anonymized, standard ML benchmarks (`data/download_data.py`):

| Dataset | Rows | Source |
|---|---|---|
| Give Me Some Credit | 150,000 | UCI / OpenML |
| Taiwan Credit Card Default | 30,000 | UCI |
| South German Credit | 1,000 | UCI |

## Results so far (Phase 1, classical models — complete)

| Dataset | Violation rate | People tested |
|---|---|---|
| Give Me Some Credit | 24.0% | 300 |
| Taiwan Credit Card Default | 0.0% | 300 |
| South German Credit | 0.0% | 223 |

Foundation-model phase (the expensive part) is running now.

## Running it

```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost tabicl tabpfn tabdpt autogluon.tabular[mitra]
python scripts/run_local_benchmark.py   # CPU-only, smaller scale, $0
modal run modal_app.py                  # full scale on Modal GPUs
```

## Project structure

```
src/            audit, repair and model-wrapper logic
data/           dataset download script
scripts/        local CPU benchmark
modal_app.py    full-scale cloud benchmark
```

## License

MIT — see [LICENSE](LICENSE).
