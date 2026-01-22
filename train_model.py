import os
import re
import joblib
import kagglehub
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove links
    text = re.sub(r"[^a-z\s]", " ", text)                # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    return text


print("📥 Downloading dataset from KaggleHub...")
path = kagglehub.dataset_download("emineyetm/fake-news-detection-datasets")

dataset_folder = os.path.join(path, "News _dataset")
fake_path = os.path.join(dataset_folder, "Fake.csv")
true_path = os.path.join(dataset_folder, "True.csv")

print("✅ Dataset folder:", dataset_folder)
print("Loading:", fake_path)
print("Loading:", true_path)

fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

# Add labels
fake_df["label"] = 0   # FAKE
true_df["label"] = 1   # REAL

# Combine
df = pd.concat([fake_df, true_df], ignore_index=True)

# Some datasets have: title, text, subject, date
# We'll combine title + text safely
df["title"] = df.get("title", "")
df["text"] = df.get("text", "")

df["content"] = (df["title"].fillna("") + " " + df["text"].fillna("")).apply(clean_text)

X = df["content"]
y = df["label"]

print("Total samples:", len(df))
print("FAKE:", (y == 0).sum(), "| REAL:", (y == 1).sum())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF
print("🔠 Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
print("🤖 Training model...")
model = LogisticRegression(max_iter=300)
model.fit(X_train_vec, y_train)

# Evaluate
print("📊 Evaluating...")
y_pred = model.predict(X_test_vec)

print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n✅ Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n✅ Classification Report:\n", classification_report(y_test, y_pred))

# Save
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\n🎉 Saved: model.pkl and vectorizer.pkl")
