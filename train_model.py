# train_model.py

import os
import pandas as pd
import re
from sklearn.utils import resample
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# ------------------------------
# 1️⃣ Load datasets
# ------------------------------
fake = pd.read_csv('dataset/Fake.csv', encoding='ISO-8859-1')
true = pd.read_csv('dataset/True.csv', encoding='ISO-8859-1')

# Load social media dataset (if you want to include it)
social_path = os.path.join(os.getcwd(), 'dataset', 'SocialMedia.csv')
social_media = pd.read_csv(social_path, encoding='ISO-8859-1')

# ------------------------------
# 2️⃣ Add labels
# ------------------------------
fake['label'] = 0  # Fake news
true['label'] = 1  # Real news

# If using SocialMedia dataset, you must assign labels
# Example: here we assume SocialMedia is mostly fake (adjust if you have real labels)
social_media['label'] = 0  # Assign 0 for fake, 1 for real if you have labels

# ------------------------------
# 3️⃣ Balance datasets
# ------------------------------
fake = resample(fake, n_samples=len(true), random_state=42)

# ------------------------------
# 4️⃣ Combine datasets
# ------------------------------
# Combine Fake and True news
data = pd.concat([fake, true]).sample(frac=1).reset_index(drop=True)

# Optionally include SocialMedia dataset
# data = pd.concat([data, social_media]).sample(frac=1).reset_index(drop=True)

# ------------------------------
# 5️⃣ Combine text columns for context
# ------------------------------
# For Fake/True CSVs, we have title + text
data['full_text'] = data['title'].astype(str) + " " + data['text'].astype(str)

# For SocialMedia, you may only have headline
# If you include social_media, you can append as:
# social_media['full_text'] = social_media['News_Headline'].astype(str)
# data = pd.concat([data, social_media])

# ------------------------------
# 6️⃣ Clean text
# ------------------------------
def clean_text(text):
    text = str(text).lower()                       # Lowercase
    text = re.sub(r'\d+', '', text)               # Remove numbers
    text = re.sub(r'[^\w\s]', '', text)          # Remove punctuation
    text = text.strip()                            # Remove leading/trailing spaces
    return text

data['full_text'] = data['full_text'].apply(clean_text)

# ------------------------------
# 7️⃣ Features and labels
# ------------------------------
X = data['full_text']
y = data['label']

# ------------------------------
# 8️⃣ TF-IDF vectorization
# ------------------------------
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.8, min_df=2)
X_vectorized = vectorizer.fit_transform(X)

# ------------------------------
# 9️⃣ Train/Test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

# ------------------------------
# 🔟 Train Logistic Regression
# ------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ------------------------------
# 11️⃣ Save model and vectorizer
# ------------------------------
with open('model.pkl', 'wb') as f:
    pickle.dump((vectorizer, model), f)

print("✅ Model trained and saved as model.pkl")