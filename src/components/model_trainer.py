import sys
from dataclasses import dataclass
from pathlib import Path

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exception import CustomException
from src.logger import logging
from src.utils import evaluate_models, save_object


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = str(PROJECT_ROOT / "artifacts" / "model.pkl")


class ModelTrainer:
    def __init__(self) -> None:
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array) -> float:
        try:
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            models = {
                "Random Forest": RandomForestRegressor(random_state=42),
                "Decision Tree": DecisionTreeRegressor(random_state=42),
                "Gradient Boosting": GradientBoostingRegressor(random_state=42),
                "Linear Regression": LinearRegression(),
                "XGBRegressor": XGBRegressor(
                    objective="reg:squarederror", random_state=42, n_jobs=1
                ),
                "CatBoosting Regressor": CatBoostRegressor(
                    verbose=False, random_seed=42, thread_count=1
                ),
                "AdaBoost Regressor": AdaBoostRegressor(random_state=42),
            }
            params = {
                "Decision Tree": {
                    "criterion": [
                        "squared_error",
                        "friedman_mse",
                        "absolute_error",
                        "poisson",
                    ]
                },
                "Random Forest": {"n_estimators": [8, 16, 32, 64, 128, 256]},
                "Gradient Boosting": {
                    "learning_rate": [0.1, 0.01, 0.05, 0.001],
                    "subsample": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9],
                    "n_estimators": [8, 16, 32, 64, 128, 256],
                },
                "Linear Regression": {},
                "XGBRegressor": {
                    "learning_rate": [0.1, 0.01, 0.05, 0.001],
                    "n_estimators": [8, 16, 32, 64, 128, 256],
                },
                "CatBoosting Regressor": {
                    "depth": [6, 8, 10],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "iterations": [30, 50, 100],
                },
                "AdaBoost Regressor": {
                    "learning_rate": [0.1, 0.01, 0.5, 0.001],
                    "n_estimators": [8, 16, 32, 64, 128, 256],
                },
            }

            logging.info("Evaluating %d regression models", len(models))
            model_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                param=params,
            )
            best_model_name = max(model_report, key=model_report.get)
            best_model_score = model_report[best_model_name]
            if best_model_score < 0.6:
                raise ValueError(
                    f"No model met the minimum R2 score of 0.6; "
                    f"best was {best_model_name} ({best_model_score:.4f})"
                )

            best_model = models[best_model_name]
            model_path = self.model_trainer_config.trained_model_file_path
            save_object(model_path, best_model)
            test_score = float(r2_score(y_test, best_model.predict(X_test)))
            logging.info(
                "Saved %s with test R2 score %.4f to %s",
                best_model_name,
                test_score,
                model_path,
            )
            return test_score
        except Exception as exc:
            raise CustomException(exc, sys) from exc
