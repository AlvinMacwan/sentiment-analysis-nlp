import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

nltk.download('stopwords')
print("Loading dataset...")
# Load data
data = pd.read_csv("imdb_all.csv")
print("Cleaning text...")
# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

data["clean_text"] = data["text"].apply(clean_text)

X = data["clean_text"]
y = data["sentiment"]
print("Cleaning text...")
# Convert text to numbers
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training model... (this may take a minute)")
# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("Training finished. Testing model...")
# Test
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# User input
while True:
    text = input("\nEnter a movie review (or type 'exit'): ")
    if text.lower() == "exit":
        break
    cleaned = clean_text(text)
    vect_text = vectorizer.transform([cleaned])
    pred = model.predict(vect_text)
    print("Sentiment:", pred[0])
