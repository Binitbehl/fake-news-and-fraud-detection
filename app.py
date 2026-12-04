"""Web app for the fake news model. Run: python -m streamlit run app.py"""
import re

import joblib
import streamlit as st


def clean(text):  # same cleaning as in fake_news.py
    text = re.sub(r"^.{0,100}?\(Reuters\)\s*-?", " ", str(text))
    text = text.lower().replace("reuters", " ")
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_model():
    return joblib.load("fake_news_model.pkl")


st.title("Fake News Detector")
st.caption("Made by Binit Behl")
st.write("Paste a full English news article. The model judges writing style; it does not check facts.")
article = st.text_area("News article", height=300)

if st.button("Check"):
    text = clean(article)
    if len(text.split()) < 30:
        st.warning("Please paste at least 30 words.")
    elif load_model().predict([text])[0] == 1:
        st.success("Prediction: REAL")
    else:
        st.error("Prediction: FAKE")
