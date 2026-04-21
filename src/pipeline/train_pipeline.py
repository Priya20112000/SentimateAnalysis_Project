import sys
from src.logger import logging
from src.exception import Customexception

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

from src.config.configuration import Configuration


class TrainPipeline:
    def __init__(self,config):
        self.config = config

    def run_pipeline(self,config):
        try:
            logging.info("Training Pipeline Started")

            # Step 1: Data Ingestion
            ingestion = DataIngestion(self.config)
            train_df, test_df = ingestion.initiate_data_ingestion()

            # Step 2: Data Transformation
            transformation = DataTransformation(self.config)

            X_train, X_test, y_train, y_test = transformation.initiate_data_transformation(
                self.config.train_file_path,
                self.config.test_file_path
            )

            # Step 3: Model Training
            trainer = ModelTrainer(self.config)
            accuracy = trainer.initiate_model_trainer(
                X_train, y_train, X_test, y_test
            )

            logging.info(f"Training Completed. Final Accuracy: {accuracy}")

            print(f"Model Training Completed. Accuracy: {accuracy}")

        except Exception as e:
            raise Customexception(e, sys)


# if __name__ == "__main__":
#     pipeline = TrainPipeline()
#     pipeline.run_pipeline()