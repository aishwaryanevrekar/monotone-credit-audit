# Monotone Credit Audit

**Do today's tabular foundation models secretly punish people for paying on time?**

Credit-scoring models are expected to obey a simple rule: if a factor can only
ever reflect *better* behaviour (fewer missed payments, lower overdue count),
the model's predicted risk must never go *up* when that factor improves. This
is a monotonicity constraint, and it's standard in fair-lending regulation and
bank model-risk-management audits.

New "tabular foundation models" (TabPFN, TabICL, Mitra, TabDPT) are pretrained,
in-context models that plug into any tabular dataset with no training. Nobody
has checked whether they respect this constraint.

## What this project does

1. **Finds violations**: for every late-paying borrower in three public credit
   datasets, exhaustively tries every subset of their late-payment history
   "fixed" to on-time, and checks whether the model's predicted risk ever goes
   the wrong way.
2. **Repairs without retraining**: since these models can't practically be
   retrained by someone who didn't train them, the repair takes the *worst-case*
   predicted risk across every "cleaner" version of a person's history —
   which provably can never increase when behaviour improves.
3. **Benchmarks at scale**: across 4 open foundation models (TabICL v2, Mitra,
   TabDPT, TabPFN v2) and 5 classical baselines (LightGBM, XGBoost, CatBoost,
   logistic regression, a small MLP), on 3 real public datasets, with multiple
   seeds and bootstrap confidence intervals.

## Datasets

All public, anonymized, standard ML benchmarks — see `data/download_data.py`.

- UCI "Give Me Some Credit" (150k rows, via OpenML)
- UCI Taiwan Credit Card Default (30k rows)
- UCI South German Credit (1k rows)

## Status

Work in progress — data pipeline done, model wrappers and the monotonicity
audit are next.
