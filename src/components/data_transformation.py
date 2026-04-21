import os
import sys
import re
import pickle
import pandas as pd
import numpy as np

from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from src.logger import logging
from src.exception import Customexception
from src.utils import save_object


# Download required NLTK resources (only first time)
nltk.download('stopwords')
nltk.download('wordnet')


class DataTransformation:
    def __init__(self,config):
        try:
            self.vectorizer = TfidfVectorizer(max_features=2000)
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()

            # Path to save vectorizer
            self.vectorizer_path = os.path.join("artifacts", "tfidf_vectorizer.pkl")

        except Exception as e:
            raise Customexception(e, sys)

    #Text Cleaning Function
    def clean_text(self, text):
        try:
            # Lowercase
            text = text.lower()

            # Remove URLs
            text = re.sub(r'http\S+|https\S+|ftp\S+|ssh\S+', '', text)

            # Remove HTML tags
            text = BeautifulSoup(text, "lxml").get_text()

            # Remove special characters
            text = re.sub('[^a-zA-Z0-9 ]', '', text)

            # Remove stopwords
            text = " ".join(
                [word for word in text.split() if word not in self.stop_words]
            )

            # Lemmatization
            text = " ".join(
                [self.lemmatizer.lemmatize(word) for word in text.split()]
            )

            # Remove extra spaces
            text = " ".join(text.split())

            return text

        except Exception as e:
            raise Customexception(e, sys)

   

    # Main Transformation Function
    def initiate_data_transformation(self, train_path, test_path):
        try:
            logging.info("Starting Data Transformation")

            # Load data
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Data loaded successfully")

            # Clean text
            train_df['reviewText'] = train_df['reviewText'].apply(self.clean_text)
            test_df['reviewText'] = test_df['reviewText'].apply(self.clean_text)

            logging.info("Text cleaning completed")

            # Features & Target
            X_train = train_df['reviewText']
            y_train = train_df['rating']

            X_test = test_df['reviewText']
            y_test = test_df['rating']

            # TF-IDF Transformation
            X_train_tfidf = self.vectorizer.fit_transform(X_train).toarray()
            X_test_tfidf = self.vectorizer.transform(X_test).toarray()

            logging.info("TF-IDF transformation completed")

            # Save vectorizer
            save_object(self.vectorizer_path, self.vectorizer)

            logging.info(f"Vectorizer saved at {self.vectorizer_path}")

            return (
                X_train_tfidf,
                X_test_tfidf,
                y_train,
                y_test
            )

        except Exception as e:
            raise Customexception(e, sys)