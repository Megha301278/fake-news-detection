import re
import string
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# --- one-time NLTK downloads (safe to run every startup, it skips if already present) ---
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet", quiet=True)

# --- load the trained model + vectorizer once, when the app starts ---
# (these are copies of the same model/vectorizer trained in ../fake_news_detection.py)
model = joblib.load("models/best_model.pkl")
vectorizer = joblib.load("models/best_vectorizer.pkl")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def preprocess(text: str) -> str:
    """Same cleaning logic used during training, so predictions stay consistent."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\b(reuters|said|breaking|exclusive)\b", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    return " ".join(
        lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 2
    )


app = FastAPI(
    title="Fake News Detection API",
    description="Classifies a news article as Real or Fake using a TF-IDF + Logistic Regression model.",
    version="1.0.0",
)

# Allow the simple HTML page below to call this API from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ArticleInput(BaseModel):
    title: str = ""
    text: str


class PredictionOutput(BaseModel):
    prediction: str
    confidence: float


@app.get("/", response_class=HTMLResponse)
def root():
    """A simple browser-based UI, so you don't have to use the /docs page."""
    with open("index.html", "r") as f:
        return f.read()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(article: ArticleInput):
    combined_text = f"{article.title} {article.text}"
    cleaned = preprocess(combined_text)

    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]

    label = "Real" if prediction == 1 else "Fake"
    confidence = float(max(probabilities))

    return PredictionOutput(prediction=label, confidence=round(confidence, 4))
