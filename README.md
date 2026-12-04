# Fake News and Fraud Detection

Machine learning internship projects by **Binit Behl**.

## 1. Fake News Detection Using NLP
Classifies news articles as fake or real using TF-IDF features.

**Dataset:** [Fake and Real News](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (38,826 articles after cleaning)

| Model | Accuracy | F1 (Real class) |
|---|---|---|
| Logistic Regression | 98.08% | 0.9823 |
| **Linear SVM** | **98.71%** | **0.9881** |

![Fake news confusion matrix](fake_news_confusion_matrix.png)

**Limitation:** The model learns the writing style of this dataset. It does not check facts and may fail on other news sources.

## Web App
A Streamlit app where you paste an article and get a prediction.

![Real prediction](app_real.png)

![Fake prediction](app_fake.png)

## 2. Fraud Detection System
Detects fraudulent credit card transactions. SMOTE is used to handle class imbalance in the supervised models.

**Dataset:** [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (283,726 transactions after removing duplicates, 473 frauds)

| Model | F1 (Fraud) | ROC-AUC | PR-AUC |
|---|---|---|---|
| Logistic Regression | 0.5333 | 0.9664 | 0.6918 |
| **Random Forest** | **0.8421** | 0.9559 | **0.8095** |
| Isolation Forest | 0.1957 | 0.9304 | 0.1040 |

Random Forest achieved 94.7% precision and 75.8% recall on fraud cases.

![Fraud confusion matrix](fraud_confusion_matrix.png)

![ROC curve](fraud_roc_curve.png)

## Tech Stack
Python, pandas, scikit-learn, imbalanced-learn, Matplotlib, Streamlit

## How to Run
1. Install the libraries:

       pip install -r requirements.txt

2. Download the datasets from the links above and place `Fake.csv`, `True.csv` and `creditcard.csv` in the project folder.
3. Run the projects:

       python fake_news.py
       python fraud_detection.py

4. Start the web app (run `fake_news.py` first to create the model):

       python -m streamlit run app.py