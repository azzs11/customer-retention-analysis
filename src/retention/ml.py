# pyright: basic, reportMissingTypeStubs=false
"""Typed boundary around scikit-learn, which ships without type information.

Only this module touches sklearn directly, so the rest of the package stays strictly typed.
"""

from __future__ import annotations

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
