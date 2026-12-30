import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NUMERICAL_COLUMNS = ["writing_score", "reading_score"]
CATEGORICAL_COLUMNS = [
    "gender",
    "race_ethnicity",
    "parental_level_of_education",
    "lunch",
    "test_preparation_course",
]
TARGET_COLUMN = "math_score"
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + ["reading_score", "writing_score"]


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = str(
        PROJECT_ROOT / "artifacts" / "preprocessor.pkl"
    )


class DataTransformation:
    def __init__(self) -> None:
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self) -> ColumnTransformer:
        try:
            numerical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            categorical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
                    ("scaler", StandardScaler(with_mean=False)),
                ]
            )
            logging.info("Creating numerical and categorical preprocessing pipelines")
            return ColumnTransformer(
                transformers=[
                    ("num_pipeline", numerical_pipeline, NUMERICAL_COLUMNS),
                    ("cat_pipeline", categorical_pipeline, CATEGORICAL_COLUMNS),
                ]
            )
        except Exception as exc:
            raise CustomException(exc, sys) from exc

    def initiate_data_transformation(
        self, train_path: str, test_path: str
    ) -> tuple[np.ndarray, np.ndarray, str]:
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            expected_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
            for name, frame in (("training", train_df), ("testing", test_df)):
                missing = expected_columns.difference(frame.columns)
                if missing:
                    raise ValueError(
                        f"{name.capitalize()} data is missing required columns: "
                        f"{sorted(missing)}"
                    )

            preprocessor = self.get_data_transformer_object()
            X_train = train_df[FEATURE_COLUMNS]
            y_train = train_df[TARGET_COLUMN]
            X_test = test_df[FEATURE_COLUMNS]
            y_test = test_df[TARGET_COLUMN]

            train_features = preprocessor.fit_transform(X_train)
            test_features = preprocessor.transform(X_test)
            train_array = np.c_[train_features, y_train.to_numpy()]
            test_array = np.c_[test_features, y_test.to_numpy()]

            preprocessor_path = self.data_transformation_config.preprocessor_obj_file_path
            save_object(preprocessor_path, preprocessor)
            logging.info("Saved fitted preprocessor to %s", preprocessor_path)
            return train_array, test_array, preprocessor_path
        except Exception as exc:
            raise CustomException(exc, sys) from exc
