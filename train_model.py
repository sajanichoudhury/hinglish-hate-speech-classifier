from collections import Counter, defaultdict
from pathlib import Path
import math
import pickle
import random
import re

import pandas as pd

DATA_PATH = Path("data/train.csv")
MODEL_PATH = Path("artifacts/hinglish_model.pkl")

WORD_PATTERN = re.compile(r"\w+", re.UNICODE)


def character_ngrams(text, minimum=3, maximum=5):
    features = []

    for word in WORD_PATTERN.findall(str(text).lower()):
        padded_word = f" {word} "

        for size in range(minimum, maximum + 1):
            for index in range(len(padded_word) - size + 1):
                features.append(padded_word[index:index + size])

    return features


def split_by_label(df, test_size=0.2, seed=42):
    random_generator = random.Random(seed)
    train_rows = []
    test_rows = []

    for _, group in df.groupby("label"):
        rows = group.to_dict("records")
        random_generator.shuffle(rows)

        test_count = max(1, int(len(rows) * test_size))
        test_rows.extend(rows[:test_count])
        train_rows.extend(rows[test_count:])

    random_generator.shuffle(train_rows)
    random_generator.shuffle(test_rows)

    return train_rows, test_rows


def train_naive_bayes(rows):
    all_feature_counts = Counter()

    for row in rows:
        all_feature_counts.update(character_ngrams(row["text"]))

    # Ignore fragments seen only once; they are usually noise.
    vocabulary = {
        feature
        for feature, count in all_feature_counts.items()
        if count >= 2
    }

    document_count = Counter()
    feature_count = defaultdict(Counter)
    total_features = Counter()

    for row in rows:
        label = row["label"]
        document_count[label] += 1

        for feature in character_ngrams(row["text"]):
            if feature in vocabulary:
                feature_count[label][feature] += 1
                total_features[label] += 1

    return {
        "labels": sorted(document_count.keys()),
        "document_count": document_count,
        "feature_count": dict(feature_count),
        "total_features": total_features,
        "vocabulary": vocabulary,
        "total_documents": len(rows),
        "feature_type": "character_ngrams_3_to_5",
    }


def predict_probabilities(model, text):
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


def evaluate(model, rows):
    labels = model["labels"]
    results = []

    for row in rows:
        scores = predict_probabilities(model, row["text"])
        predicted = max(scores, key=scores.get)
        results.append({"actual": row["label"], "predicted": predicted})

    correct = sum(
        item["actual"] == item["predicted"]
        for item in results
    )

    print("\nEvaluation:")
    print(f"Accuracy: {correct / len(results):.3f}\n")
    print(f"{'Label':<14} {'Precision':>10} {'Recall':>10} {'F1':>10}")

    for label in labels:
        true_positive = sum(
            item["actual"] == label and item["predicted"] == label
            for item in results
        )
        false_positive = sum(
            item["actual"] != label and item["predicted"] == label
            for item in results
        )
        false_negative = sum(
            item["actual"] == label and item["predicted"] != label
            for item in results
        )

        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

        print(f"{label:<14} {precision:>10.3f} {recall:>10.3f} {f1:>10.3f}")


df = pd.read_csv(DATA_PATH).dropna()
df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df = df[df["text"] != ""]

print("Examples per label:")
print(df["label"].value_counts())

train_rows, test_rows = split_by_label(df)

print(f"\nTraining examples: {len(train_rows)}")
print(f"Test examples: {len(test_rows)}")
print("\nTraining character n-gram Naive Bayes model...")

model = train_naive_bayes(train_rows)
evaluate(model, test_rows)

Path("artifacts").mkdir(exist_ok=True)

with open(MODEL_PATH, "wb") as model_file:
    pickle.dump(model, model_file)

print(f"\nSaved improved model to {MODEL_PATH}")