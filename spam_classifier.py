"""
Spam Classifier (end-to-end)
- Downloads SMS spam dataset (TSV)
- Preprocesses text (lowercase, remove punctuation, stopwords, lemmatize)
- Vectorizes with TF-IDF
- Trains MultinomialNB and LogisticRegression
- Evaluates models (accuracy, precision, recall, f1, confusion matrix)
- Saves best model + vectorizer with joblib
- Shows example predictions
"""

import os
import re
import urllib.request
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Optional: NLTK for better preprocessing
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure NLTK resources are downloaded
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# ------------------------------
# 1) Dataset download / load
# ------------------------------
DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
DATA_FILE = Path("sms.tsv")

if not DATA_FILE.exists():
    print("Downloading dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    print("Downloaded to", DATA_FILE.resolve())

# dataset is TSV with columns: label  text
df = pd.read_csv(DATA_FILE, sep='\t', header=None, names=['label', 'text'])
print("Dataset loaded. Examples:")
print(df.head())

# quick class distribution
print("\nClass distribution:")
print(df['label'].value_counts())

# ------------------------------
# 2) Preprocessing
# ------------------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(s: str) -> str:
    # lowercase
    s = s.lower()
    # replace URLs and emails with tokens
    s = re.sub(r'http\S+|www\S+|https\S+', ' url ', s)
    s = re.sub(r'\S+@\S+', ' email ', s)
    # remove non-alphanumeric (keep spaces)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    # tokenize and lemmatize, remove stopwords
    tokens = nltk.word_tokenize(s)
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and t.isalpha()]
    return " ".join(tokens)

print("\nPreprocessing sample...")
print(preprocess_text("Win 1000 dollars now! Visit http://spam.example.com or call 555-1234."))

# Apply preprocessing (takes a few seconds)
df['text_clean'] = df['text'].astype(str).apply(preprocess_text)

# ------------------------------
# 3) Train/test split
# ------------------------------
X = df['text_clean'].values
y = (df['label'] == 'spam').astype(int).values  # 1 = spam, 0 = ham (not spam)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

# ------------------------------
# 4) Vectorize + Model pipeline
# ------------------------------
# We'll try TF-IDF + MultinomialNB (fast) and TF-IDF + LogisticRegression (stronger)
tfidf = TfidfVectorizer(ngram_range=(1,2), max_df=0.95, min_df=2)

# Naive Bayes pipeline
nb_pipeline = Pipeline([
    ('tfidf', tfidf),
    ('clf', MultinomialNB())
])

# Logistic Regression pipeline
lr_pipeline = Pipeline([
    ('tfidf', tfidf),
    ('clf', LogisticRegression(max_iter=1000))
])

# Train NB
print("\nTraining MultinomialNB...")
nb_pipeline.fit(X_train, y_train)

# Train LR
print("Training LogisticRegression...")
lr_pipeline.fit(X_train, y_train)

# ------------------------------
# 5) Evaluation helper
# ------------------------------
def eval_model(pipeline, X_test, y_test, name="Model"):
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    print(f"\n=== {name} Evaluation ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=['ham','spam']))
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['ham','spam'], yticklabels=['ham','spam'])
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()
    return f1

# Evaluate both
f1_nb = eval_model(nb_pipeline, X_test, y_test, "MultinomialNB")
f1_lr = eval_model(lr_pipeline, X_test, y_test, "LogisticRegression")

# ------------------------------
# 6) Pick best model and save
# ------------------------------
best_model = lr_pipeline if f1_lr >= f1_nb else nb_pipeline
best_name = "LogisticRegression" if best_model is lr_pipeline else "MultinomialNB"
print(f"\nBest model: {best_name}")

# Save model and vectorizer (joblib saves whole pipeline including TFIDF)
model_path = Path("best_spam_model.joblib")
joblib.dump(best_model, model_path)
print("Saved best model to", model_path.resolve())

# ------------------------------
# 7) Example predictions
# ------------------------------
examples = [
    "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/win-now",
    "Hey, are we meeting tomorrow at 10am? Bring the notes.",
    "Urgent! Your account has been suspended. Click now to verify.",
    "Free entry into competition. Text WIN to 80085"
]

print("\nExample predictions:")
loaded = joblib.load(model_path)
for text in examples:
    cleaned = preprocess_text(text)
    pred = loaded.predict([cleaned])[0]
    prob = loaded.predict_proba([cleaned])[0] if hasattr(loaded, "predict_proba") else None
    label = "SPAM" if pred == 1 else "HAM"
    print(f"- Text: {text}")
    print(f"  Cleaned: {cleaned}")
    print(f"  Predicted: {label}", f" Prob: {prob[1]:.3f}" if prob is not None else "")
    print()

# ------------------------------
# 8) Quick interactive prompt (optional)
# ------------------------------
def interactive_predict():
    print("\nEnter custom messages to classify (type 'exit' to quit):")
    while True:
        s = input("Message> ").strip()
        if not s or s.lower() in ('exit','quit'):
            break
        c = preprocess_text(s)
        p = loaded.predict([c])[0]
        prob = loaded.predict_proba([c])[0] if hasattr(loaded, "predict_proba") else None
        print("Prediction:", "SPAM" if p==1 else "HAM", f"(spam_prob={prob[1]:.3f})" if prob is not None else "")
interactive_predict()
