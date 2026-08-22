# Fake News Detection — API

A REST API and browser UI serving the model trained in the parent project ([`../fake_news_detection.py`](../fake_news_detection.py)), wrapped with FastAPI and containerized with Docker.

## Demo

![App Screenshot](demo.png)

## Why this exists

A trained model sitting in a script isn't usable by anything else. This wraps that same model in a REST API and packages it so it runs identically on any machine — not just the one it was built on.

## Tech Stack

FastAPI · scikit-learn · NLTK · Docker · vanilla HTML/JS (no framework needed for something this small)

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Browser UI for testing predictions |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Auto-generated interactive API docs (Swagger UI) |
| `POST` | `/predict` | Classify an article |

**`POST /predict` request:**
```json
{
  "title": "Scientists discover new planet",
  "text": "Researchers announced today the discovery of a new exoplanet using data from the telescope."
}
```

**Response:**
```json
{
  "prediction": "Real",
  "confidence": 0.87
}
```

## Running Locally

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Visit `http://127.0.0.1:8000`.

## Running with Docker

```bash
docker build -t fake-news-api .
docker run -p 8000:8000 fake-news-api
```
Visit `http://127.0.0.1:8000` — identical behavior to running locally, which is the point: this image can be deployed to any cloud platform (AWS ECS, Cloud Run, Render, etc.) without changes.

## Structure

```
api/
├── main.py              # FastAPI app: preprocessing, model loading, /predict endpoint
├── index.html            # Simple browser UI
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── models/                # copies of the trained model (see ../models/ for the originals)
```

## Future Improvements

- [ ] Deploy live on AWS ECS or Render for a public demo URL
- [ ] Add request logging and basic monitoring
- [ ] Add automated tests for the `/predict` endpoint
