# train_model.py
#
# Trains the TF-IDF + Logistic Regression fake-news classifier used by
# app.py. Pipeline:
#
#   dataset -> train/test split -> fit TF-IDF on TRAIN ONLY ->
#   transform train & test -> fit Logistic Regression -> evaluate on test
#
# Label convention (must match app.py):
#   0 = Fake news
#   1 = Real news

import os
import pandas as pd
from sklearn.utils import resample
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import pickle

from text_utils import clean_text

RANDOM_STATE = 42

# ------------------------------------------------------------------
# 1. Load datasets
# ------------------------------------------------------------------
fake = pd.read_csv('dataset/Fake.csv', encoding='ISO-8859-1')
true = pd.read_csv('dataset/True.csv', encoding='ISO-8859-1')

# SocialMedia.csv is not currently merged in: it uses a different label
# scheme (PolitiFact-style ratings like "pants-fire" / "FALSE" / "TRUE"
# instead of a clean binary fake/real split) and would need its own
# label-mapping step before it could be combined with Fake.csv/True.csv
# without introducing label noise. Left out deliberately rather than
# mapped naively.

# ------------------------------------------------------------------
# 2. Add labels (0 = Fake, 1 = Real)
# ------------------------------------------------------------------
fake['label'] = 0
true['label'] = 1

# ------------------------------------------------------------------
# 3. Balance classes (downsample the larger class)
# ------------------------------------------------------------------
if len(fake) > len(true):
    fake = resample(fake, n_samples=len(true), random_state=RANDOM_STATE, replace=False)
elif len(true) > len(fake):
    true = resample(true, n_samples=len(fake), random_state=RANDOM_STATE, replace=False)

# ------------------------------------------------------------------
# 4. Combine + shuffle
# ------------------------------------------------------------------
data = pd.concat([fake, true]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

# ------------------------------------------------------------------
# 5. Build the text field (title + body) and clean it with the SAME
#    function app.py uses at inference time.
# ------------------------------------------------------------------
data['full_text'] = data['title'].astype(str) + " " + data['text'].astype(str)
data['full_text'] = data['full_text'].apply(clean_text)

X = data['full_text']
y = data['label']

# ------------------------------------------------------------------
# 6. Train/test split FIRST — the vectorizer must never see test data
#    during fitting, or the reported metrics would be optimistic.
# ------------------------------------------------------------------
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ------------------------------------------------------------------
# 7. Fit TF-IDF on TRAIN ONLY, then transform both splits with it.
# ------------------------------------------------------------------
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.8, min_df=2)
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# ------------------------------------------------------------------
# 8. Train Logistic Regression
# ------------------------------------------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ------------------------------------------------------------------
# 9. Evaluate on the held-out test set (never used for fitting)
# ------------------------------------------------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n================ Evaluation (held-out test set) ================")
print(f"Train size: {X_train.shape[0]}   Test size: {X_test.shape[0]}")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print("\nConfusion matrix (rows = actual, cols = predicted; label 0=Fake, 1=Real)")
print(cm)
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))
print("==================================================================\n")

# ------------------------------------------------------------------
# 10. Save model + vectorizer together, exactly as app.py expects
# ------------------------------------------------------------------
with open('model.pkl', 'wb') as f:
    pickle.dump((vectorizer, model), f)

print("Model trained and saved as model.pkl")
