"""Project 4: Fake News Detection using NLP (TF-IDF + Logistic Regression / SVM)."""
import re

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files, no pop-up window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def clean(text):
    text = str(text)
    # Real articles start with "CITY (Reuters) -". Remove it, or the model just learns that tag.
    text = re.sub(r"^.{0,100}?\(Reuters\)\s*-?", " ", text)
    text = text.lower().replace("reuters", " ")
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# 1. Load data
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")
fake["label"] = 0
real["label"] = 1
df = pd.concat([fake, real], ignore_index=True)

# 2. Clean text and drop duplicates
df["content"] = (df["title"].fillna("") + " " + df["text"].fillna("").map(
    lambda t: re.sub(r"^.{0,100}?\(Reuters\)\s*-?", " ", t))).map(clean)
df = df[df["content"] != ""].drop_duplicates(subset="content")
print("Articles:", len(df))
print(df["label"].value_counts())

# 3. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

# 4. Train two models and compare
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(),
}
best_name, best_model, best_score = None, None, -1
for name, clf in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=50000,
                                  ngram_range=(1, 2), min_df=2)),
        ("clf", clf),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(f"\n=== {name} ===")
    print(classification_report(y_test, pred, target_names=["Fake", "Real"], digits=4))
    score = f1_score(y_test, pred)
    if score > best_score:
        best_name, best_model, best_score = name, pipe, score

# 5. Save results
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, display_labels=["Fake", "Real"])
plt.title(best_name)
plt.savefig("fake_news_confusion_matrix.png", bbox_inches="tight")
joblib.dump(best_model, "fake_news_model.pkl")
print("\nBest model:", best_name)

# 6. Try your own headline
while True:
    news = input("\nPaste a news article (or press Enter to quit): ")
    if not news.strip():
        break
    print("Prediction:", "REAL" if best_model.predict([clean(news)])[0] == 1 else "FAKE")
