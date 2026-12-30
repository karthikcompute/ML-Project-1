import sys
from pathlib import Path

import pandas as pd

from src.components.data_transformation import FEATURE_COLUMNS
from src.exception import CustomException
from src.utils import load_object


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.pkl"
PREPROCESSOR_PATH = PROJECT_ROOT / "artifacts" / "preprocessor.pkl"


class PredictPipeline:
    def predict(self, features: pd.DataFrame):
        try:
            if list(features.columns) != FEATURE_COLUMNS:
                raise ValueError(
                    "Prediction input columns do not match the training schema."
                )
            model = load_object(str(MODEL_PATH))
            preprocessor = load_object(str(PREPROCESSOR_PATH))
            transformed_features = preprocessor.transform(features)
            return model.predict(transformed_features)
        except Exception as exc:
            raise CustomException(exc, sys) from exc


class CustomData:
    def __init__(
        self,
        gender: str,
        race_ethnicity: str,
        parental_level_of_education: str,
        lunch: str,
        test_preparation_course: str,
        reading_score: float,
        writing_score: float,
    ) -> None:
        self.gender = gender
        self.race_ethnicity = race_ethnicity
        self.parental_level_of_education = parental_level_of_education
        self.lunch = lunch
        self.test_preparation_course = test_preparation_course
        self.reading_score = reading_score
        self.writing_score = writing_score

    def get_data_as_data_frame(self) -> pd.DataFrame:
        try:
            return pd.DataFrame(
                {
                    "gender": [self.gender],
                    "race_ethnicity": [self.race_ethnicity],
                    "parental_level_of_education": [
                        self.parental_level_of_education
                    ],
                    "lunch": [self.lunch],
                    "test_preparation_course": [self.test_preparation_course],
                    "reading_score": [self.reading_score],
                    "writing_score": [self.writing_score],
                }
            )[FEATURE_COLUMNS]
        except Exception as exc:
            raise CustomException(exc, sys) from exc
