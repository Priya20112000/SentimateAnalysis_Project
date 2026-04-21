import os
from datetime import datetime


class Configuration:
    def __init__(self):
        # Create timestamp folder for each run (best practice)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.artifact_dir = os.path.join("artifacts", timestamp)

        # Data paths
        self.data_path = os.path.join("notebook", "all_kindle_review.csv")
        self.train_file_path = os.path.join(self.artifact_dir, "train.csv")
        self.test_file_path = os.path.join(self.artifact_dir, "test.csv")

        # Transformation paths
        self.vectorizer_path = os.path.join(self.artifact_dir, "tfidf_vectorizer.pkl")

        # Model paths
        self.model_path = os.path.join(self.artifact_dir, "model.pkl")

        # Create directories
        os.makedirs(self.artifact_dir, exist_ok=True)