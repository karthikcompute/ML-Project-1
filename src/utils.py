import os
import pickle
import sys
from typing import Any

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.base import RegressorMixin

from src.exception import CustomException


def save_object(file_path: str, obj: Any) -> None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as exc:
        raise CustomException(exc, sys) from exc


def load_object(file_path: str) -> Any:
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as exc:
        raise CustomException(exc, sys) from exc


def evaluate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models: dict[str, RegressorMixin],
    param: dict[str, dict[str, list[Any]]],
) -> dict[str, float]:
    try:
        report: dict[str, float] = {}
        for name, model in models.items():
            search = GridSearchCV(
                estimator=model,
                param_grid=param[name],
                cv=3,
                scoring="r2",
                n_jobs=1,
                error_score="raise",
            )
            search.fit(X_train, y_train)
            model.set_params(**search.best_params_)
            model.fit(X_train, y_train)
            report[name] = float(r2_score(y_test, model.predict(X_test)))
        return report
    except Exception as exc:
        raise CustomException(exc, sys) from exc
