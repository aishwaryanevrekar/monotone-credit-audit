<div align="center">

<img src="assets/banner.jpg" alt="Monotone Credit Audit banner" width="700"/>

<sub>Photo by <a href="https://www.pexels.com/@kampus/">Kampus Production</a> on <a href="https://www.pexels.com/photo/6248959/">Pexels</a> (free to use)</sub>

# 🧾 Monotone Credit Audit

**Do today's tabular foundation models punish people for paying on time?**

![Python](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-brightgreen)
![Models](https://img.shields.io/badge/models-TabPFN%20%7C%20TabICL%20%7C%20Mitra-purple)

</div>

Credit models have a basic rule: if someone's payment history only gets
better, their predicted risk must never go *up*. This project audits whether
pretrained **tabular foundation models** — TabPFN, TabICL, Mitra — actually
obey that rule on real credit data, and repairs them when they don't,
**with no retraining**.

> ⚠️ A 4th model, **TabDPT**, was originally in scope but is excluded: it
> crashed with an unresolved GPU kernel incompatibility (`No available
> kernel`) on both T4 and L4 cloud GPUs. Documented as a known limitation
> rather than chased further — see the build log below.

> 🐛 **The bug, in one example:** a borrower missed payments Jan–Mar, then
> paid on time Apr–Jun, and scores risk `72`. If they'd *also* paid Jan on
> time — an objectively better history — the same model scores them `78`.
> Higher risk, for behaving better.

---

## 🎯 Who this is for

- 🏦 **Bank / NBFC risk teams** evaluating whether a tabular foundation model
  is safe to adopt for credit scoring, before it goes near fair-lending audit.
- 🧑‍⚖️ **Model-risk & compliance auditors** who need a concrete, provable
  monotonicity check — not a hunch — on a model they didn't train.
- 🔬 **ML researchers** studying failure modes of pretrained, in-context
  tabular models (TabPFN, TabICL, Mitra) on real-world data.
- 🎓 **Anyone learning tabular foundation models** — the sections below walk
  through what they are and how this kind of audit works, from scratch.

## 🧠 What's a "tabular foundation model"?

Like an LLM, but for spreadsheets instead of sentences: pretrained once on
millions of synthetic tables, then shown your rows as context — no training
loop, no gradient updates, just one forward pass through a transformer. New
as of 2022–2026, and nobody had checked if they respect a rule classical
credit models are built to guarantee.

## 🔍 How it works

```mermaid
flowchart LR
    A[📂 3 real credit<br/>datasets] --> B[🧩 Extract monotone<br/>features]
    B --> C[🤖 9 model wrappers<br/>4 foundation + 5 classical]
    C --> D[🔎 Exhaustive audit<br/>every history variant]
    D --> E[🛠️ Repair, no retraining<br/>worst-case risk]
    E --> F[📊 Benchmark<br/>seeds + confidence intervals]
```

1. **Audit** — for every late-paying borrower, try every "at least as good"
   version of their payment history and check if predicted risk ever goes
   the wrong way.
2. **Repair** — report the worst-case risk across all those versions instead.
   This can't increase as behavior improves, by construction.
3. **Benchmark** — across 4 foundation models + 5 classical baselines
   (LightGBM, XGBoost, CatBoost, logistic regression, MLP), on 3 real public
   credit datasets, multiple random seeds.

## 📊 Datasets

All public, anonymized, standard ML benchmarks (`data/download_data.py`):

| Dataset | Rows | Source |
|---|---|---|
| 💳 Give Me Some Credit | 150,000 | UCI / OpenML |
| 🇹🇼 Taiwan Credit Card Default | 30,000 | UCI |
| 🇩🇪 South German Credit | 1,000 | UCI |

## 📈 Results so far

**Phase 1 — classical models (complete):**

| Dataset | Violation rate | People tested |
|---|---|---|
| Give Me Some Credit | 🔴 24.0% | 300 |
| Taiwan Credit Card Default | 🟢 0.0% | 300 |
| South German Credit | 🟢 0.0% | 223 |

**Phase 2 — foundation models (21 of 27 runs done, 3 seeds averaged each):**

| Model | German | Give Me Some Credit | Taiwan |
|---|---|---|---|
| TabPFN | 🟢 0.5% | 🟢 1.2% | 🔴 36.1% |
| Mitra | 🟡 2.1% | 🟢 0.0% | 🟡 5.3% |
| TabICL | 🔴 22.7% | ⏳ running | ⏳ running |

TabPFN on the Taiwan dataset stands out — a **36% violation rate**, the highest
found anywhere in this project. TabICL's last 6 runs (the 2 largest datasets)
are still in progress on Modal; this table updates as they land. TabDPT was
excluded — see the note above and the build log.

## 🚀 Running it

```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost tabicl tabpfn tabdpt autogluon.tabular[mitra]
python scripts/run_local_benchmark.py   # CPU-only, smaller scale, $0
modal run modal_app.py                  # full scale on Modal GPUs
```

## 📁 Project structure

```
src/            audit, repair and model-wrapper logic
data/           dataset download script
scripts/        local CPU benchmark
modal_app.py    full-scale cloud benchmark
```

## 📄 License

MIT — see [LICENSE](LICENSE).
