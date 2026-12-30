# Monotone Credit Audit

**Do today's tabular foundation models punish people for paying on time?**

Credit models have a basic rule: if someone's payment history only gets
better, their predicted risk must never go *up*. This project checks whether
4 new pretrained "tabular foundation models" (TabPFN, TabICL, TabDPT, Mitra)
actually obey that rule — and fixes it when they don't, without retraining.

**Full write-up, live results and an interactive demo:** [dashboard →](https://claude.ai/artifact/QRFvrqgvM3fkJZPH9CxtN5)

## How it works

1. **Audit** — for every late-paying borrower, try every "at least as good"
   version of their payment history and check if risk ever goes the wrong way.
2. **Repair** — report the worst-case risk across all those versions instead.
   This can't increase as behavior improves, by construction — no retraining.
3. **Benchmark** — across 4 foundation models + 5 classical baselines
   (LightGBM, XGBoost, CatBoost, logistic regression, MLP), on 3 real public
   credit datasets, multiple seeds.

## Datasets

All public, anonymized, standard ML benchmarks (`data/download_data.py`):

- Give Me Some Credit (150k rows)
- Taiwan Credit Card Default (30k rows)
- South German Credit (1k rows)

## Running it

```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost tabicl tabpfn tabdpt autogluon.tabular[mitra]
python scripts/run_local_benchmark.py   # CPU-only, smaller scale, $0
modal run modal_app.py                  # full scale on Modal GPUs
```

## Status

Classical models: done. Foundation models: benchmark running now.
