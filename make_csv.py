print("Script started...")


import os
import pandas as pd

print("Checking folders...")
print(os.listdir("."))


def load_data(base_dir):
    texts, labels = [], []
    for split in ["train", "test"]:
        for label in ["pos", "neg"]:
            folder = os.path.join(base_dir, split, label)
            for fname in os.listdir(folder):
                with open(os.path.join(folder, fname), "r", encoding="utf-8") as f:
                    texts.append(f.read())
                    labels.append(label)
    return texts, labels

texts, labels = load_data("aclImdb")

df = pd.DataFrame({
    "text": texts,
    "sentiment": labels
})

df.to_csv("imdb_all.csv", index=False)
print("Saved imdb_all.csv with", len(df), "reviews")
