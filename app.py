import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import nltk
nltk.download('stopwords')
nltk.download('wordnet')

# Load model & vectorizer
model = pickle.load(open("artifacts/best_model.pkl", "rb"))
vectorizer = pickle.load(open("artifacts/tfidf_vectorizer.pkl", "rb"))

# NLP tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = text.lower().split()
    text = [lemmatizer.lemmatize(word) for word in text if word not in stop_words]
    return " ".join(text)

# UI
st.title("🧠 Sentiment Analysis App")

user_input = st.text_area("Enter text")

if st.button("Predict"):
    cleaned = clean_text(user_input)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]

    if prediction == 1:
        st.success("Positive Sentiment 😊")
    else:
        st.error("Negative Sentiment 😞")