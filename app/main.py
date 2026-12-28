from pathlib import Path
import math
import pickle
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "artifacts"
    / "hinglish_model.pkl"
)

WORD_PATTERN = re.compile(r"\w+", re.UNICODE)

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

app = FastAPI(title="Hinglish Hate-Speech Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "https://hinglish-hate-speech-classifier-fro.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def character_ngrams(text, minimum=3, maximum=5):
    features = []

    for word in WORD_PATTERN.findall(str(text).lower()):
        padded_word = f" {word} "

        for size in range(minimum, maximum + 1):
            for index in range(len(padded_word) - size + 1):
                features.append(padded_word[index:index + size])

    return features


def predict_probabilities(text):
    features = character_ngrams(text)
    vocabulary_size = len(model["vocabulary"])
    log_scores = {}

    for label in model["labels"]:
        log_probability = math.log(
            model["document_count"][label] / model["total_documents"]
        )

        for feature in features:
            if feature in model["vocabulary"]:
                count = model["feature_count"][label].get(feature, 0)
                probability = (
                    (count + 1)
                    / (model["total_features"][label] + vocabulary_size)
                )
                log_probability += math.log(probability)

        log_scores[label] = log_probability

    largest_score = max(log_scores.values())

    exponentials = {
        label: math.exp(score - largest_score)
        for label, score in log_scores.items()
    }

    total = sum(exponentials.values())

    return {
        label: score / total
        for label, score in exponentials.items()
    }


@app.get("/health")
def health():
    return {
        "status": "ready",
        "model": "Character n-gram Naive Bayes",
        "labels": model["labels"],
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be blank.")

    scores = predict_probabilities(text)
    label = max(scores, key=scores.get)

    return {
        "label": label,
        "scores": {
            name: round(float(score), 3)
            for name, score in scores.items()
        },
        "notice": (
            "Experimental model result only. Review by a person is required."
        ),
    }