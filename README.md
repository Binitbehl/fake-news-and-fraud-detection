# Fake News and Fraud Detection

## 1. Fake News Detection Using NLP
Classifies news articles as fake or real using TF-IDF features.
Dataset: [Fake and Real News](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (38,826 articles after cleaning)

| Model | Accuracy | F1 (Real class) |
|---|---|---|
| Logistic Regression | 98.08% | 0.9823 |
| **Linear SVM** | **98.71%** | **0.9881** |

![Fake news confusion matrix](fake_news_confusion_matrix.png)

Limitation: the model learns this dataset's writing style. It does not fact-check.

## 2. Fraud Detection System
Detects fraudulent credit card transactions, using SMOTE for the supervised models.
Dataset: [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (283,726 transactions, 473 frauds)

| Model | F1 (Fraud) | ROC-AUC | PR-AUC |
|---|---|---|---|
| Logistic Regression | 0.5333 | 0.9664 | 0.6918 |
| **Random Forest** | **0.8421** | 0.9559 | **0.8095** |
| Isolation Forest | 0.1957 | 0.9304 | 0.1040 |

Random Forest had a precision of 94.7% and a recall of 75.8% on fraud cases.

![Fraud confusion matrix](fraud_confusion_matrix.png)
![ROC curve](fraud_roc_curve.png)

## How to Run
    pip install -r requirements.txt
    python fake_news.py
    python fraud_detection.py

Download the datasets from the links above into the project folder first.
## Web App Screenshots

![Real prediction](app_real.png)

![Fake prediction](app_fake.png)
