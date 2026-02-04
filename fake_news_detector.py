# =====================================================
# Project: F.I.N.D. (Fake Intelligence News Detector)
# Description: A Machine Learning based system to classify news using NLP.
# =====================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
import re

print("\n" + "="*50)
print("   F.I.N.D. - Fake Intelligence News Detector")
print("="*50 + "\n")

# ==========================================
# 1. Dataset Preparation
# ==========================================
# Enriched dataset with repeated themes to ensure the model learns key terms
data = {
    'text': [
        # REAL NEWS (Themes: Politics, Economy, Infrastructure)
        "The government passed a new bill lowering taxes.",
        "Government announces tax cuts for small businesses.",
        "City council approves new park construction.",
        "Council votes to improve public transport.",
        "Stock market hits all-time high today.",
        "Economy grows by 3% this quarter.",
        "Local election results are in.",
        " Mayor re-elected for second term.",
        "Scientists publish study on climate change.",
        "New school bridge opens downtown.",

        # FAKE NEWS (Themes: Aliens, Conspiracies, Absurd claims)
        "Aliens have landed in New York and want pizza.",
        "Aliens spotted dancing in the white house.",
        "Scientists discover that water is actually dry.",
        "Study claims water is not wet, it's dry.",
        "Celebrity caught eating a car tire.",
        "Famous actor eats rubber tire for lunch.",
        "Bigfoot found playing chess in the park.",
        "Yeti discovers time machine in cave.",
        "Government bans gravity on Tuesdays.",
        "NASA confirms the moon is made of cheese."
    ],
    'label': [
        'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL',
        'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE'
    ]
}

df = pd.DataFrame(data)

# ==========================================
# 2. Text Preprocessing
# ==========================================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    stopwords = {'a', 'an', 'the', 'is', 'in', 'and', 'for', 'of', 'to', 'with', 'on', 'at', 'by', 'this', 'are', 'it', 'that'}
    words = text.split()
    words = [w for w in words if w not in stopwords]
    return " ".join(words)

df['cleaned_text'] = df['text'].apply(preprocess_text)

# ==========================================
# 3. Feature Extraction & Split
# ==========================================
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['label']

# Split 70% train, 30% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ==========================================
# 4. Model Training (Naive Bayes)
# ==========================================
model = MultinomialNB()
model.fit(X_train, y_train)

# ==========================================
# 5. Evaluation
# ==========================================
y_pred = model.predict(X_test)
print(f"--- Model Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}% ---")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# 6. Live Prediction
# ==========================================
def predict_news(news_text):
    cleaned = preprocess_text(news_text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    return prediction

print("\n--- Testing the System ---")
test_cases = [
    "Aliens are taking over the white house!",  # Should be FAKE
    "City council announces new park opening.", # Should be REAL
    "Man discovers time travel.",               # Should be FAKE (close to 'time machine')
    "Economy shows signs of recovery."          # Should be REAL
]

for article in test_cases:
    print(f"Article: '{article}'\nPredicted: {predict_news(article)}\n")
