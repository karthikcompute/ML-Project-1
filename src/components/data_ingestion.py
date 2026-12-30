import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataIngestionConfig:
    source_data_path: str = str(PROJECT_ROOT / "notebook" / "data" / "stud.csv")
    train_data_path: str = str(PROJECT_ROOT / "artifacts" / "train.csv")
    test_data_path: str = str(PROJECT_ROOT / "artifacts" / "test.csv")
    raw_data_path: str = str(PROJECT_ROOT / "artifacts" / "data.csv")


class DataIngestion:
    def __init__(self) -> None:
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self) -> tuple[str, str]:
        logging.info("Starting data ingestion")
        try:
            data = pd.read_csv(self.ingestion_config.source_data_path)
            logging.info("Read source dataset with %s rows", len(data))

            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True)
            data.to_csv(self.ingestion_config.raw_data_path, index=False)

            train_set, test_set = train_test_split(
                data, test_size=0.2, random_state=42
            )
            train_set.to_csv(self.ingestion_config.train_data_path, index=False)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False)

            logging.info(
                "Saved raw, training, and testing data (%s train, %s test rows)",
                len(train_set),
                len(test_set),
            )
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )
        except Exception as exc:
            raise CustomException(exc, sys) from exc


if __name__ == "__main__":
    from src.components.data_transformation import DataTransformation
    from src.components.model_trainer import ModelTrainer

    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()
    train_array, test_array, _ = DataTransformation().initiate_data_transformation(
        train_path, test_path
    )
    print(ModelTrainer().initiate_model_trainer(train_array, test_array))
