import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exception import CustomException
from src.logger import logging


def run_training_pipeline() -> float:
    try:
        logging.info("Starting end-to-end training pipeline")
        train_path, test_path = DataIngestion().initiate_data_ingestion()
        train_array, test_array, _ = DataTransformation().initiate_data_transformation(
            train_path, test_path
        )
        score = ModelTrainer().initiate_model_trainer(train_array, test_array)
        logging.info("Training pipeline completed with test R2 score %.4f", score)
        return score
    except Exception as exc:
        raise CustomException(exc, sys) from exc


if __name__ == "__main__":
    print(f"Test R2 score: {run_training_pipeline():.4f}")
