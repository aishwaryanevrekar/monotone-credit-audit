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

## 🧩 Problem statement (plain English)

Banks are starting to use new AI models to decide how risky a loan applicant
is. These models are supposed to follow one simple, common-sense rule:
**if you behave better, your risk score should never get worse.** Paying
your bills on time should never count against you.

**This project checks whether that's actually true** for 3 of the newest
AI models used for this kind of prediction (TabPFN, TabICL, Mitra) — and
finds real cases where it isn't: the AI model gives someone a *worse* score
for paying on time than if they'd paid late. On one dataset, this happens
for over a third of the people tested.

It also builds a fix — one that guarantees this can never happen, without
needing to retrain the AI model at all (which usually isn't even possible,
since these models come pretrained and "frozen" from the company that built
them).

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

## 🎓 Train/test split, explained simply

Every model here gets evaluated the same honest way — split the data, never
test on what the model already saw the answer for — but what "training"
*means* is different for the two kinds of model:

- **Classical models** (XGBoost, LightGBM, CatBoost, Logistic Regression,
  MLP): like a student studying from scratch for *this* exam. Learns from
  practice questions (**training rows**), builds its own understanding from
  zero, then answers new, unseen questions (**test rows**).
- **Foundation models** (TabPFN, TabICL, Mitra): like a genius who's already
  solved millions of similar exams before ("pretrained") and learns nothing
  new today. It's just shown a few solved example questions *from this exam*
  (the **training rows** — not studied, just handed over as reference), then
  answers the remaining, unseen questions (**test rows**) using its general
  skill plus those examples as a cheat-sheet.

**Why split at all if the foundation models aren't "learning"?** Because we
still have to check they can predict correctly on people they weren't shown
the answer for — testing them only on people they already saw would be
meaningless. The split exists to keep the test fair, not because every model
trains the same way.

Concretely, for each of the 3 datasets, every model gets a 70% train / 30%
test split (repeated for 3 random seeds). Classical models use the full
split; foundation models cap the training context at 10,000 rows and the
test rows actually scored at 300, since showing 150,000 rows as "context"
at once isn't something a GPU can hold in memory.

**No `model.pt` file anywhere in this repo, and that's expected** — for
foundation models, nothing gets learned or saved; their weights were
pretrained by someone else, downloaded fresh from Hugging Face each run, and
reused unchanged for every dataset. "Fit," for these, just means "show it
this dataset's rows as its prompt," not "update its weights."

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

## ⚙️ MLOps: how this runs at scale

Running 9 models × 3 datasets × 3 seeds (72 jobs) isn't one script on a laptop — it's a small
cloud pipeline, built with [**Modal**](https://modal.com) (its Python client SDK, `modal-client`,
is open source, Apache-2.0):

- 🔀 **Parallel job orchestration** — up to 20 cloud GPU containers running simultaneously via
  `.starmap()`, instead of one job at a time
- 🧯 **Fault isolation** — one model/dataset combo crashing never kills the other 71; it's
  reported as data and retried later, not raised as an exception
- 💾 **Checkpointing** — every result is written to a cloud volume the moment it finishes, so a
  stopped or restarted run never loses already-completed work
- 💰 **Cost control** — a hard workspace spend cap enforced at the account level, independent of
  the code, plus per-job timeouts so nothing runs away
- 🧹 **Resource cleanup** — GPU memory is explicitly cleared between jobs sharing a container, to
  stop one job's leftovers from breaking the next

This is the **MLOps** layer of the project: the audit/repair algorithm (`src/audit.py`) is the
research contribution, and `modal_app.py` is what makes running it at real scale, reliably and
affordably, actually possible.

## 📈 Results so far

**Phase 1 — classical models (complete):**

| Dataset | Violation rate | People tested |
|---|---|---|
| Give Me Some Credit | 🔴 24.0% | 300 |
| Taiwan Credit Card Default | 🟢 0.0% | 300 |
| South German Credit | 🟢 0.0% | 223 |

**Phase 2 — foundation models (complete: 27 of 27 runs, 3 seeds averaged each):**

| Model | German | Give Me Some Credit | Taiwan |
|---|---|---|---|
| TabPFN | 🟢 0.5% | 🟢 1.2% | 🔴 36.1% |
| Mitra | 🟡 2.1% | 🟢 0.0% | 🟡 5.3% |
| TabICL | 🔴 22.7% | 🟢 0.6% | 🔴 33.5% |

The 2 biggest violation rates found anywhere in this project are both on the
**Taiwan dataset**: **TabPFN at 36.1%** and **TabICL at 33.5%** — two different
pretrained foundation models, independently, both penalizing paying on time
for roughly a third of the people tested. TabDPT was excluded — see the note
above and the build log.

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
