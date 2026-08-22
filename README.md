# Fake News Detection using NLP & Classical ML

A text classification pipeline that detects fake news articles using natural language processing and classical machine learning — comparing six model/vectorizer combinations to find the best-performing approach.

## Overview

This project classifies news articles as **real** or **fake** based on their title and body text. It benchmarks two vectorization strategies (TF-IDF and Count Vectorizer) against three classifiers (Logistic Regression, Naive Bayes, Random Forest), using stratified 5-fold cross-validation to select the most reliable model.

## Dataset

- **39,105** news articles total (fake + real), sourced from a public Kaggle fake/real news dataset (`Fake.csv` + `True.csv`)
- Duplicate articles removed prior to training
- Not included in this repo due to file size (~113MB combined) — see [Reproducing This Project](#reproducing-this-project) below for how to get it

## Approach

1. **Preprocessing**: lowercasing, punctuation/digit removal, tokenization, stopword removal, and lemmatization (NLTK). Dataset-specific leakage terms (e.g. source tags like "Reuters") are stripped out to prevent the model from learning shortcuts instead of real signal.
2. **Bias-word filtering**: automatically detects and removes words that are heavily skewed toward one class by raw frequency (a lightweight leakage guard beyond just stopwords).
3. **Vectorization**: TF-IDF and Count Vectorizer, each capped at 20,000 features with unigrams.
4. **Modeling**: Logistic Regression, Multinomial Naive Bayes, and Random Forest — 6 combinations total.
5. **Evaluation**: stratified 5-fold cross-validation plus a held-out 20% test set, with an overfitting check (CV vs. test accuracy gap).
6. **Best model selection**: ranked by F1-score, with full diagnostics saved as plots.

## Results

| Vectorizer + Model | Test Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **TF-IDF + Logistic Regression** ⭐ | **0.9815** | **0.9783** | **0.9877** | **0.9830** |
| Count Vectorizer + Logistic Regression | 0.9792 | 0.9798 | 0.9818 | 0.9808 |
| Count Vectorizer + Random Forest | 0.9512 | 0.9288 | 0.9854 | 0.9563 |
| TF-IDF + Random Forest | 0.9400 | 0.9118 | 0.9847 | 0.9468 |
| TF-IDF + Naive Bayes | 0.9388 | 0.9476 | 0.9389 | 0.9432 |
| Count Vectorizer + Naive Bayes | 0.9362 | 0.9565 | 0.9243 | 0.9401 |

**Best model: TF-IDF + Logistic Regression**
- 5-fold CV accuracy: **0.9799 ± 0.0027** (very stable across folds — low variance, no overfitting flag)
- Only **145 misclassifications** out of 7,821 test articles (52 false positives, 93 false negatives)

![Model Performance Dashboard](plots/02_performance.png)

### Confusion Matrix & Cross-Validation Stability

![Best Model Detail](plots/05_model.png)

### What the Model Learned

Inspecting model coefficients/feature importances shows the classifier is picking up on genuinely meaningful stylistic and sourcing patterns rather than just memorizing topics — e.g. words like "via," "video," and "image" skew fake, while formal sourcing/date language (specific weekdays, "Washington," "spokesman") skews real. This is a useful sanity check that the model isn't just learning politically-loaded keywords.

**Logistic Regression (TF-IDF):**
![LR TF-IDF](plots/04_LR_tfidf.png)

**Logistic Regression (Count Vectorizer):**
![LR Count](plots/04_LR_count.png)

**Naive Bayes (TF-IDF):**
![Naive Bayes](plots/04_NB.png)

**Random Forest (TF-IDF) — Feature Importance:**
![Random Forest](plots/04_RF.png)

## Tech Stack

Python, scikit-learn, NLTK, pandas, NumPy, matplotlib, seaborn, joblib

## Project Structure

```
fake-news-detection/
├── fake_news_detection.py   # full pipeline: load → clean → train → evaluate → plot
├── requirements.txt
├── models/
│   ├── best_model.pkl        # trained TF-IDF + Logistic Regression model
│   └── best_vectorizer.pkl   # fitted TF-IDF vectorizer
├── plots/                    # all evaluation visualizations
└── README.md
```

## Reproducing This Project

1. Clone this repo
2. Install dependencies: `pip install -r requirements.txt`
3. Download the dataset (Fake.csv and True.csv) — [Fake and Real News Dataset on Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) — and place both CSVs in the project root
4. Run: `python fake_news_detection.py`

This regenerates all plots (into `plots/`) and re-trains/saves the best model (into `models/`).

## Using the Saved Model

```python
import joblib

model = joblib.load("models/best_model.pkl")
vectorizer = joblib.load("models/best_vectorizer.pkl")

text = ["your article title and body text here"]
prediction = model.predict(vectorizer.transform(text))
print("Real" if prediction[0] == 1 else "Fake")
```

## Deployment: REST API + Docker

This model is also served as a live-testable REST API with a browser UI, containerized with Docker — see the [`api/`](api/) subfolder.

**Quick start:**
```bash
cd api
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Visit `http://127.0.0.1:8000` for a simple UI, or `/docs` for the interactive API reference.

**Or with Docker:**
```bash
cd api
docker build -t fake-news-api .
docker run -p 8000:8000 fake-news-api
```

See [`api/README.md`](api/README.md) for full API documentation, endpoints, and request/response examples.

## Future Improvements

- [x] Deploy as a REST API (FastAPI) with a live demo endpoint — see `api/`
- [x] Containerize with Docker for reproducible deployment — see `api/`
- [ ] Deploy the container live on AWS/Render for a public demo URL
- [ ] Experiment with transformer-based models (e.g. DistilBERT) to compare against classical ML baseline
- [ ] Add SHAP-based explainability for individual predictions

## Author

**Megha Dalsania** — [LinkedIn](#) · [GitHub](#)
