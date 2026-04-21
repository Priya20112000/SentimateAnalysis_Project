import os
import sys
import pickle
import numpy as np

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from src.utils import save_object
from src.utils import evaluate_model

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

from sklearn.model_selection import RandomizedSearchCV

from src.logger import logging
from src.exception import Customexception


class ModelTrainer:
    def __init__(self,config):
        try:
            self.models = {
                "Naive Bayes": MultinomialNB(),
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "SVM": LinearSVC()
            }

            self.model_path = os.path.join("artifacts", "best_model.pkl")

        except Exception as e:
            raise Customexception(e, sys)


  

    #Hyperparameter Tuning (Logistic Regression)
    def tune_logistic(self, X_train, y_train):
        try:
            logging.info("Starting hyperparameter tuning for Logistic Regression")

            param_dist = {
                "C": [0.01, 0.1, 1, 10],
                "solver": ['lbfgs', 'liblinear', 'saga'],
                "penalty": ['l2']
            }

            random_search = RandomizedSearchCV(
                LogisticRegression(max_iter=1000),
                param_distributions=param_dist,
                n_iter=10,
                cv=3,
                verbose=1,
                n_jobs=1
            )

            random_search.fit(X_train, y_train)

            logging.info(f"Best Params: {random_search.best_params_}")

            return random_search.best_estimator_

        except Exception as e:
            raise Customexception(e, sys)

    #Main Training Function
    def initiate_model_trainer(self, X_train, y_train, X_test, y_test):
        try:
            logging.info("Model Training Started")

            model_report = {}

            best_model = None
            best_score = -1
            best_model_name = None

            #Train & evaluate all models
            for name, model in self.models.items():
                logging.info(f"Training model: {name}")

                model.fit(X_train, y_train)

                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)

                #Use utils function
                train_metrics = evaluate_model(y_train, y_train_pred)
                test_metrics = evaluate_model(y_test, y_test_pred)

                logging.info(f"{name} Train Metrics: {train_metrics}")
                logging.info(f"{name} Test Metrics: {test_metrics}")

                model_report[name] = test_metrics

                # Select best model based on accuracy
                if test_metrics["accuracy"] > best_score:
                    best_score = test_metrics["accuracy"]
                    best_model = model
                    best_model_name = name

            logging.info(f"Best Model Before Tuning: {best_model_name}")

            #Hyperparameter tuning (Logistic Regression)
            tuned_model = self.tune_logistic(X_train, y_train)

            tuned_model.fit(X_train, y_train)

            y_pred = tuned_model.predict(X_test)

            final_metrics = evaluate_model(y_test, y_pred)

            logging.info(f"Final Tuned Model Metrics: {final_metrics}")

            #Save best model (tuned)
            save_object(self.model_path, tuned_model)

            logging.info(f"Model saved at {self.model_path}")

            return final_metrics

        except Exception as e:
            raise Customexception(e, sys)