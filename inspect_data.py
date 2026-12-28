import pandas as pd

df = pd.read_csv("data/profanity.csv", encoding="latin-1")

print("Rows and columns:", df.shape)
print("Column names:", df.columns.tolist())
print()
print(df.head(10).to_string(index=False))