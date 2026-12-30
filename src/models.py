"""Unified wrappers: every model exposes .fit(X_train, y_train) and
.predict_proba(X) -> 1-D np.array of P(y=1), taking a pandas DataFrame with
numeric columns (categoricals must already be numeric-encoded by the caller).
"""
import numpy as np


def _device():
    try:
        import torch
        if torch.cuda.is_available():
            # T4 GPUs don't support the flash/mem-efficient attention kernels
            # PyTorch picks by default (RuntimeError: No available kernel),
            # so force the slower but universally-supported math kernel.
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            # TabDPT wraps its forward pass in torch.compile, whose compiled
            # graph can pick a kernel before the above flags are honored.
            # Disabling the compiler forces the plain eager path instead.
            import torch._dynamo
            torch._dynamo.config.disable = True
            return "cuda"
        return "cpu"
    except ImportError:
        return "cpu"


class ClassicalModel:
    """Wraps LightGBM / XGBoost / CatBoost / sklearn-style classifiers that
    already expose .fit and .predict_proba."""

    def __init__(self, kind, **kwargs):
        self.kind = kind
        self.kwargs = kwargs
        self.model = None

    def fit(self, X, y):
        if self.kind == "lightgbm":
            from lightgbm import LGBMClassifier
            self.model = LGBMClassifier(verbosity=-1, **self.kwargs)
        elif self.kind == "xgboost":
            from xgboost import XGBClassifier
            self.model = XGBClassifier(eval_metric="logloss", **self.kwargs)
        elif self.kind == "catboost":
            from catboost import CatBoostClassifier
            self.model = CatBoostClassifier(verbose=False, **self.kwargs)
        elif self.kind == "logistic":
            from sklearn.linear_model import LogisticRegression
            self.model = LogisticRegression(max_iter=2000, **self.kwargs)
        elif self.kind == "mlp":
            from sklearn.neural_network import MLPClassifier
            self.model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, **self.kwargs)
        else:
            raise ValueError(self.kind)
        self.model.fit(X, y)
        self._columns = list(X.columns)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X[self._columns])[:, 1]


class TabICLModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y):
        from tabicl import TabICLClassifier
        # In-context models attend over every training row at inference time,
        # so a 100k+ row context (the larger datasets here) blows up GPU
        # memory. Cap it the same way as TabPFN/Mitra.
        if len(X) > 10_000:
            X = X.sample(n=10_000, random_state=0)
            y = y.loc[X.index]
        self.model = TabICLClassifier(device=_device(), **self.kwargs)
        self.model.fit(X.to_numpy(dtype=float), y.to_numpy())
        self._columns = list(X.columns)
        return self

    def predict_proba(self, X):
        p = self.model.predict_proba(X[self._columns].to_numpy(dtype=float))
        return p[:, 1]


class TabPFNModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y):
        # Use the v2 checkpoint explicitly: it's Apache-2.0 + attribution
        # (ungated). Newer v2.5/v3/v3.5 checkpoints require a click-through
        # non-commercial license via a PriorLabs account, which this project
        # deliberately avoids (no sign-ins).
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        self.model = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
        self.model.device = _device()
        # TabPFN officially supports at most 10,000 training samples; the two
        # larger datasets here (Taiwan, Give Me Some Credit) exceed that, so
        # subsample down to the supported limit rather than silently erroring.
        if len(X) > 10_000:
            X = X.sample(n=10_000, random_state=0)
            y = y.loc[X.index]
        self.model.fit(X.to_numpy(dtype=float), y.to_numpy())
        self._columns = list(X.columns)
        return self

    def predict_proba(self, X):
        p = self.model.predict_proba(X[self._columns].to_numpy(dtype=float))
        return p[:, 1]


class TabDPTModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y):
        from tabdpt import TabDPTClassifier
        # Same in-context memory issue as TabICL/TabPFN on the larger datasets.
        if len(X) > 10_000:
            X = X.sample(n=10_000, random_state=0)
            y = y.loc[X.index]
        self.model = TabDPTClassifier(device=_device())
        self.model.fit(X.to_numpy(dtype=float), y.to_numpy())
        self._columns = list(X.columns)
        return self

    def predict_proba(self, X):
        p = self.model.ensemble_predict_proba(
            X[self._columns].to_numpy(dtype=float),
            n_ensembles=self.kwargs.get("n_ensembles", 8),
            context_size=self.kwargs.get("context_size", None),
            seed=self.kwargs.get("seed", 42),
        )
        return p[:, 1]


class MitraModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y):
        from autogluon.tabular import TabularDataset, TabularPredictor
        import pandas as pd
        # Mitra is an in-context transformer, same family as TabPFN/TabICL:
        # very large training sets blow its context budget, so cap it the
        # same way.
        if len(X) > 10_000:
            X = X.sample(n=10_000, random_state=0)
            y = y.loc[X.index]
        self._columns = list(X.columns)
        train = X.copy()
        train["__target__"] = y.values
        self.predictor = TabularPredictor(label="__target__", verbosity=2).fit(
            TabularDataset(train), hyperparameters={"MITRA": {"fine_tune": False}},
            # AutoGluon's memory estimate for Mitra is conservative and refuses to
            # even try on machines with <8GB free RAM; override it since the actual
            # usage on small tabular data is well within what's available. Also
            # use the GPU this job is already paying for.
            ag_args_fit={"ag.max_memory_usage_ratio": 3.0, "num_gpus": 1 if _device() == "cuda" else 0},
        )
        return self

    def predict_proba(self, X):
        p = self.predictor.predict_proba(X[self._columns])
        return p.iloc[:, 1].to_numpy()


MODEL_FACTORIES = {
    "lightgbm": lambda: ClassicalModel("lightgbm"),
    "xgboost": lambda: ClassicalModel("xgboost"),
    "catboost": lambda: ClassicalModel("catboost"),
    "logistic": lambda: ClassicalModel("logistic"),
    "mlp": lambda: ClassicalModel("mlp"),
    "tabicl": lambda: TabICLModel(),
    "tabpfn": lambda: TabPFNModel(),
    "tabdpt": lambda: TabDPTModel(),
    "mitra": lambda: MitraModel(),
}
