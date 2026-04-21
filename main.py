import sys
from src.logger import logging
from src.exception import Customexception
from src.config.configuration import Configuration

from src.pipeline.train_pipeline import TrainPipeline
from src.pipeline.predict_pipeline import PredictPipeline



def train():
    try:
        logging.info("Training process started from main.py")
        config=Configuration()

        train_pipeline = TrainPipeline(config)
        train_pipeline.run_pipeline(config)

        logging.info("Training completed successfully")

    except Exception as e:
        raise Customexception(e, sys)


def predict():
    try:
        logging.info("Prediction process started from main.py")
        config=Configuration()

        predict_pipeline = PredictPipeline(config)

        # Take input from user
        text = input("\nEnter a review: ")

        result = predict_pipeline.predict(text)

        print("\nPrediction Result:")
        if result == 1:
            print("Positive Review ")
        else:
            print("Negative Review ")

        logging.info("Prediction completed successfully")

    except Exception as e:
        raise Customexception(e, sys)


if __name__ == "__main__":
    try:
        print("\n==== NLP Sentiment Analysis ====")
        print("1. Train Model")
        print("2. Predict")

        choice = input("Enter your choice (1/2): ")

        if choice == "1":
            train()

        elif choice == "2":
            predict()

        else:
            print("Invalid choice. Please enter 1 or 2.")

    except Exception as e:
        raise Customexception(e, sys)