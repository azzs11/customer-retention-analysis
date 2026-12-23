# pyright: basic, reportMissingTypeStubs=false
"""Typed boundary around scikit-learn, which ships without type information.

Only this module touches sklearn directly, so the rest of the package stays strictly typed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Forest:
    """A fitted random forest."""

    _model: RandomForestClassifier

    def proba(self, x: FloatArray) -> FloatArray:
        """Probability of the positive class."""
        return np.asarray(self._model.predict_proba(x), dtype=np.float64)[:, 1]

    @property
    def importances(self) -> FloatArray:
        """Impurity-based feature importances."""
        return np.asarray(self._model.feature_importances_, dtype=np.float64)


def fit_forest(x: FloatArray, y: IntArray, seed: int, n_estimators: int = 100) -> Forest:
    """Fit scikit-learn's default random forest (the original model's settings)."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
    model.fit(x, y)
    return Forest(model)


def split(
    x: FloatArray, y: IntArray, seed: int, test_size: float = 0.2
) -> tuple[FloatArray, FloatArray, IntArray, IntArray]:
    """Stratified random train/test split."""
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=seed
    )
    return (
        np.asarray(x_tr, dtype=np.float64),
        np.asarray(x_te, dtype=np.float64),
        np.asarray(y_tr, dtype=np.int64),
        np.asarray(y_te, dtype=np.int64),
    )


def stratified_folds(y: IntArray, n_splits: int, seed: int) -> list[tuple[IntArray, IntArray]]:
    """Index pairs (train, test) for stratified k-fold."""
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [
        (np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64))
        for tr, te in folds.split(np.zeros(y.size), y)
    ]


def standardise(x_train: FloatArray, x_test: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Fit a standard scaler on train and apply it to both."""
    scaler = StandardScaler().fit(x_train)
    return (
        np.asarray(scaler.transform(x_train), dtype=np.float64),
        np.asarray(scaler.transform(x_test), dtype=np.float64),
    )


def roc_auc(y: IntArray, score: FloatArray) -> float:
    """Area under the ROC curve."""
    return float(roc_auc_score(y, score))


def accuracy(y: IntArray, pred: IntArray) -> float:
    """Share of correct predictions."""
    return float(accuracy_score(y, pred))


def average_precision(y: IntArray, score: FloatArray) -> float:
    """Area under the precision-recall curve (average precision)."""
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, score))


@dataclass(frozen=True, slots=True)
class Isotonic:
    """A fitted monotone map from a score to a probability."""

    _model: object

    def __call__(self, score: FloatArray) -> FloatArray:
        """Map scores to calibrated probabilities."""
        return np.asarray(self._model.predict(score), dtype=np.float64)  # type: ignore[attr-defined]


def fit_isotonic(score: FloatArray, y: IntArray, increasing: bool = True) -> Isotonic:
    """Fit isotonic regression of ``y`` on ``score`` (clipped to the training range)."""
    from sklearn.isotonic import IsotonicRegression

    keep = ~np.isnan(score)
    model = IsotonicRegression(increasing=increasing, out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(score[keep], y[keep])
    return Isotonic(model)


@dataclass(frozen=True, slots=True)
class Booster:
    """A fitted LightGBM classifier."""

    _model: object

    def proba(self, x: FloatArray) -> FloatArray:
        """Uncalibrated probability of the positive class."""
        return np.asarray(self._model.predict_proba(x), dtype=np.float64)[:, 1]  # type: ignore[attr-defined]


def fit_lightgbm(x: FloatArray, y: IntArray, seed: int) -> Booster:
    """Gradient boosting with fixed, conservative settings; deterministic given the seed."""
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(x, y)
    return Booster(model)


def minimise(objective: Callable[[FloatArray], float], x0: FloatArray) -> FloatArray:
    """Minimise a smooth objective: Nelder-Mead to get close, then L-BFGS-B to polish."""
    from scipy.optimize import minimize

    coarse = minimize(
        objective,
        x0=x0,
        method="Nelder-Mead",
        options={"maxiter": 8000, "xatol": 1e-6, "fatol": 1e-10},
    )
    fine = minimize(objective, x0=coarse.x, method="L-BFGS-B")
    return np.asarray(fine.x, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class KMeansFit:
    """A fitted k-means model."""

    _model: object

    def predict(self, x: FloatArray) -> IntArray:
        """Nearest-centre label for each row."""
        return np.asarray(self._model.predict(x), dtype=np.int64)  # type: ignore[attr-defined]

    @property
    def centres(self) -> FloatArray:
        """Cluster centres in the fitted space."""
        return np.asarray(self._model.cluster_centers_, dtype=np.float64)  # type: ignore[attr-defined]


def fit_kmeans(x: FloatArray, k: int, seed: int) -> KMeansFit:
    """K-means with 10 restarts."""
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=k, n_init=10, random_state=seed)  # pyright: ignore[reportArgumentType]
    return KMeansFit(model.fit(x))


def silhouette(x: FloatArray, labels: IntArray, sample: int, seed: int) -> float:
    """Mean silhouette on a seeded sample (exact silhouette is quadratic in rows)."""
    from sklearn.metrics import silhouette_score

    size = min(sample, x.shape[0])
    return float(silhouette_score(x, labels, sample_size=size, random_state=seed))


def adjusted_rand(a: IntArray, b: IntArray) -> float:
    """Agreement of two labellings, corrected for chance (1 = identical, ~0 = random)."""
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(a, b))


def isotonic_table(iso: Isotonic) -> tuple[list[float], list[float]]:
    """Breakpoints of a fitted isotonic map, so it can be stored as plain JSON."""
    model = iso._model
    return (
        [float(v) for v in model.X_thresholds_],  # type: ignore[attr-defined]
        [float(v) for v in model.y_thresholds_],  # type: ignore[attr-defined]
    )


def booster_contributions(booster: Booster, x: FloatArray) -> FloatArray:
    """Exact TreeSHAP contributions in log-odds; last column is the base value."""
    return np.asarray(
        booster._model.predict(x, pred_contrib=True),  # type: ignore[attr-defined]
        dtype=np.float64,
    )


def booster_to_text(booster: Booster) -> str:
    """LightGBM's native text model: plain data, safe to load, readable in a diff."""
    return str(booster._model.booster_.model_to_string())  # type: ignore[attr-defined]


@dataclass(frozen=True, slots=True)
class LoadedBooster:
    """A LightGBM model loaded from its text format."""

    _booster: object

    def proba(self, x: FloatArray) -> FloatArray:
        """Uncalibrated probability of the positive class."""
        return np.asarray(self._booster.predict(x), dtype=np.float64)  # type: ignore[attr-defined]

    def contributions(self, x: FloatArray) -> FloatArray:
        """Exact TreeSHAP contributions in log-odds; last column is the base value."""
        return np.asarray(self._booster.predict(x, pred_contrib=True), dtype=np.float64)  # type: ignore[attr-defined]


def booster_from_text(text: str) -> LoadedBooster:
    """Load a LightGBM text model. Use only on files this project wrote (see ``persist``)."""
    from lightgbm import Booster as LGBMBooster

    return LoadedBooster(LGBMBooster(model_str=text))
