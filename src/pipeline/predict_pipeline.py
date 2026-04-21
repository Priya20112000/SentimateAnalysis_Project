import sys
import os
import pickle
import re

from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from src.exception import Customexception
from src.logger import logging
from src.config.configuration import Configuration
from src.utils import load_object


nltk.download('stopwords')
nltk.download('wordnet')


class PredictPipeline:
    def __init__(self,config):
        try:
            self.config = config

            # Load model & vectorizer
            self.model_path = "artifacts/best_model.pkl"
            self.vectorizer_path = "artifacts/tfidf_vectorizer.pkl"

            self.model = load_object(self.model_path)
            self.vectorizer = load_object(self.vectorizer_path)

            # NLP tools
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()

        except Exception as e:
            raise Customexception(e, sys)

    # Same cleaning as training
    def clean_text(self, text):
        try:
            text = text.lower()
            text = re.sub(r'http\S+|https\S+', '', text)
            text = BeautifulSoup(text, "lxml").get_text()
            text = re.sub('[^a-zA-Z0-9 ]', '', text)

            text = " ".join(
                [word for word in text.split() if word not in self.stop_words]
            )

            text = " ".join(
                [self.lemmatizer.lemmatize(word) for word in text.split()]
            )

            text = " ".join(text.split())

            return text

        except Exception as e:
            raise Customexception(e, sys)

    # Prediction function
    def predict(self, text):
        try:
            logging.info("Prediction started")

            clean_input = self.clean_text(text)

            vectorized = self.vectorizer.transform([clean_input]).toarray()

            prediction = self.model.predict(vectorized)[0]

            return prediction

        except Exception as e:
            raise Customexception(e, sys)


# Optional test run
# if __name__ == "__main__":
#     pipeline = PredictPipeline()

#     sample_text = "This product is amazing and works perfectly!"
#     result = pipeline.predict(sample_text)

#     print("Prediction:", result)