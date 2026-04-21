import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from src.exception import Customexception
from src.logger import logging
from src.config.configuration import Configuration


class DataIngestion:
    def __init__(self, config):
        self.config = config


    def initiate_data_ingestion(self):
        try:
            df = pd.read_csv(self.config.data_path)

            df = df[['reviewText', 'rating']]
            df['rating'] = df['rating'].apply(lambda x: 0 if x < 3 else 1)

            train, test = train_test_split(df, test_size=0.2)

            train.to_csv(self.config.train_file_path, index=False)
            test.to_csv(self.config.test_file_path, index=False)

            return train, test
                
        except Exception as e :
            raise Customexception(e,sys)    