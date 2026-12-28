import pandas as pd

df = pd.read_csv("data/prism_train.csv")

print("Original columns:", df.columns.tolist())

# Keep only Hindi-English code-mixed examples.
df = df[df["lang"].astype(str).str.lower() == "hinglish"].copy()

# Make the labels understandable.
df["label"] = df["label"].map({
    0: "non_hate",
    1: "hate",
})

df = df[["text", "label"]].dropna()

df.to_csv("data/train.csv", index=False)

print("Saved Hinglish rows:", len(df))
print(df["label"].value_counts())