"""
user_data_trainer.py - Merges user's real CSV with synthetic data and retrains.
"""
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from model import (generate_dataset, generate_college_dataset,
                   train_sentiment_model, train_sarcasm_model,
                   train_manipulation_model, MODELS_DIR)

# ── 1. Load user's real college messages ─────────────────────────────────
CSV_PATH = '/mnt/user-data/uploads/college_messages.csv'
df = pd.read_csv(CSV_PATH)

# Detect text column by longest average content
avg_len = {c: df[c].dropna().astype(str).str.len().mean() for c in df.columns}
text_col = max(avg_len, key=avg_len.get)
print(f"Detected text column: '{text_col}' ({len(df)} rows)")

user_texts = df[text_col].dropna().astype(str).str.strip()
user_texts = user_texts[user_texts != ''].tolist()

# All 20 messages are real factual announcements → neutral, not sarcastic, not manipulative
user_sentiment    = ['neutral'] * len(user_texts)
user_sarcasm      = [0]         * len(user_texts)
user_manipulation = [0]         * len(user_texts)

print(f"Labelled {len(user_texts)} user messages → neutral / not-sarcastic / not-manipulative")

# ── 2. Load all synthetic datasets ───────────────────────────────────────
print("\nLoading synthetic training data...")
t1, s1, sc1, m1 = generate_dataset()
t2, s2, sc2, m2 = generate_college_dataset()

# ── 3. Merge ──────────────────────────────────────────────────────────────
all_texts = t1 + t2 + user_texts
all_sent  = s1 + s2 + user_sentiment
all_sarc  = sc1 + sc2 + user_sarcasm
all_manip = m1 + m2 + user_manipulation

print(f"\nTotal training samples: {len(all_texts)}")
print(f"  General synthetic : {len(t1)}")
print(f"  College synthetic : {len(t2)}")
print(f"  Your real CSV     : {len(user_texts)}")

# ── 4. Clear old models and retrain ──────────────────────────────────────
for f in os.listdir(MODELS_DIR):
    if f.endswith('.pkl'):
        os.remove(os.path.join(MODELS_DIR, f))

print("\n[1/3] Training Sentiment model...")
sm = train_sentiment_model(all_texts, all_sent)
print(f"      Accuracy={sm['accuracy']}%  Precision={sm['precision']}%  Recall={sm['recall']}%  F1={sm['f1']}%")

print("[2/3] Training Sarcasm model...")
sc = train_sarcasm_model(all_texts, all_sarc)
print(f"      Accuracy={sc['accuracy']}%  Precision={sc['precision']}%  Recall={sc['recall']}%  F1={sc['f1']}%")

print("[3/3] Training Manipulation model...")
mm = train_manipulation_model(all_texts, all_manip)
print(f"      Accuracy={mm['accuracy']}%  Precision={mm['precision']}%  Recall={mm['recall']}%  F1={mm['f1']}%")

print("\n All 3 models retrained with your data!")
print(" Run: python app.py")
