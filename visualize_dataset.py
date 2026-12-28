
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

DATA_PATH = Path("data/prism_train.csv")
OUTPUT_DIR = Path("visualizations")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

# 1. Language distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="lang")
plt.title("Language Distribution")
plt.xlabel("Language")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "language_distribution.png")
plt.close()

# 2. Hate vs non-hate distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="label")
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "class_distribution.png")
plt.close()

# 3. Most frequent words in Hinglish data
hinglish_df = df[df["lang"] == "hinglish"]

words = []

for sentence in hinglish_df["text"].dropna():
    words.extend(re.findall(r"\b\w+\b", str(sentence).lower()))

word_counts = Counter(words).most_common(20)

word_df = pd.DataFrame(word_counts, columns=["Word", "Frequency"])

plt.figure(figsize=(11, 7))
sns.barplot(data=word_df, x="Frequency", y="Word")
plt.title("Top 20 Most Frequent Hinglish Words")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "frequent_words.png")
plt.close()

# 4. Dataset summary
print("Dataset shape:", df.shape)
print("\nLanguage distribution:")
print(df["lang"].value_counts())

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nVisualisations saved in:", OUTPUT_DIR.resolve())
