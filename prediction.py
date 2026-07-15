"""
prediction.py - Hybrid SVM + lexicon predictions for robust real-world performance
"""
import numpy as np, pandas as pd, joblib, os, scipy.sparse as sp
from preprocessing import (preprocess, extract_features,
                            lexicon_sentiment_score,
                            sarcasm_score_lexicon,
                            manipulation_score_lexicon,
                            POSITIVE_WORDS, NEGATIVE_WORDS)

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')


def load_models():
    m = {}
    try:
        m['sentiment_clf'] = joblib.load(os.path.join(MODELS_DIR, 'sentiment_model.pkl'))
        m['sentiment_vec'] = joblib.load(os.path.join(MODELS_DIR, 'sentiment_vectorizer.pkl'))
        m['sentiment_enc'] = joblib.load(os.path.join(MODELS_DIR, 'sentiment_encoder.pkl'))
        m['sarcasm_clf']   = joblib.load(os.path.join(MODELS_DIR, 'sarcasm_model.pkl'))
        m['sarcasm_vec']   = joblib.load(os.path.join(MODELS_DIR, 'sarcasm_vectorizer.pkl'))
        m['manipulation_clf'] = joblib.load(os.path.join(MODELS_DIR, 'manipulation_model.pkl'))
        m['manipulation_vec'] = joblib.load(os.path.join(MODELS_DIR, 'manipulation_vectorizer.pkl'))
    except FileNotFoundError as e:
        raise RuntimeError(f"Model files not found: {e}")
    return m


def hybrid_sentiment(text, svm_label, svm_proba, models):
    """Override SVM with lexicon when signal is strong."""
    pos, neg, net = lexicon_sentiment_score(text)
    # Strong lexicon override
    if net >= 3:
        return 'Positive'
    if net <= -3:
        return 'Negative'
    if net >= 2 and svm_label in ('Positive', 'Neutral'):
        return 'Positive'
    if net <= -2 and svm_label in ('Negative', 'Neutral'):
        return 'Negative'
    # If lexicon is neutral (pos==neg==0) and SVM says negative, trust neutral
    if pos == 0 and neg == 0 and svm_label == 'Negative':
        return 'Neutral'
    return svm_label


def hybrid_sarcasm(text, svm_proba):
    """Combine SVM probability with lexicon sarcasm score."""
    lex = sarcasm_score_lexicon(text)
    # Normalise lexicon score to 0-1 range (max expected ~15)
    lex_norm = min(lex / 12.0, 1.0)
    # Weighted blend: 55% SVM, 45% lexicon
    combined = 0.55 * svm_proba + 0.45 * lex_norm
    # Lower threshold to 0.35 so model isn't too conservative
    is_sarcastic = combined >= 0.35
    score = round(combined * 100, 1)
    return ('Yes' if is_sarcastic else 'No'), score


def hybrid_manipulation(text, svm_proba):
    """Combine SVM probability with lexicon manipulation score."""
    lex = manipulation_score_lexicon(text)
    lex_norm = min(lex / 15.0, 1.0)
    combined = 0.50 * svm_proba + 0.50 * lex_norm
    is_manip = combined >= 0.30
    score = round(combined * 100, 1)
    return ('Yes' if is_manip else 'No'), score


def predict_batch(texts, models):
    processed = [preprocess(t) for t in texts]
    feats = extract_features(texts)

    # ── Sentiment ──────────────────────────────────────────────────────────
    sX = models['sentiment_vec'].transform(processed)
    sXc = sp.hstack([sX, sp.csr_matrix(feats)])
    s_pred = models['sentiment_clf'].predict(sXc)
    s_labels_raw = models['sentiment_enc'].inverse_transform(s_pred)
    try:
        s_proba = models['sentiment_clf'].predict_proba(sXc)
    except Exception:
        s_proba = None

    # ── Sarcasm ────────────────────────────────────────────────────────────
    scX = models['sarcasm_vec'].transform(processed)
    scXc = sp.hstack([scX, sp.csr_matrix(feats)])
    sc_proba = models['sarcasm_clf'].predict_proba(scXc)[:, 1]

    # ── Manipulation ───────────────────────────────────────────────────────
    mX = models['manipulation_vec'].transform(processed)
    mXc = sp.hstack([mX, sp.csr_matrix(feats)])
    m_proba = models['manipulation_clf'].predict_proba(mXc)[:, 1]

    results = []
    for i, text in enumerate(texts):
        raw_label = s_labels_raw[i].capitalize()
        sentiment = hybrid_sentiment(text, raw_label, None, models)
        sarc_label, sarc_score   = hybrid_sarcasm(text, float(sc_proba[i]))
        manip_label, manip_score = hybrid_manipulation(text, float(m_proba[i]))

        results.append({
            'text': text,
            'sentiment': sentiment,
            'sarcasm': sarc_label,
            'sarcasm_score': sarc_score,
            'manipulation': manip_label,
            'manipulation_score': manip_score,
        })
    return results


def get_top_items(results, key, n=3):
    score_key = f'{key}_score'
    filtered = [r for r in results if r[key] == 'Yes']
    return sorted(filtered, key=lambda x: x[score_key], reverse=True)[:n]


def detect_text_column(df):
    keywords = ['text','content','message','tweet','post','comment','review',
                'body','description','sentence','document','status','caption',
                'headline','title','feedback','opinion','note','remark']
    str_cols = [c for c in df.columns if df[c].dtype == object]
    for col in str_cols:
        if any(kw in col.lower() for kw in keywords):
            return col
    if str_cols:
        avg_len = {c: df[c].dropna().astype(str).str.len().mean() for c in str_cols}
        return max(avg_len, key=avg_len.get)
    return df.columns[0]


def process_dataframe(df, text_column):
    df = df.copy()
    df[text_column] = df[text_column].fillna('').astype(str)
    df = df[df[text_column].str.strip() != '']
    return df[text_column].tolist()


def generate_chart_data(results):
    s = [r['sentiment'] for r in results]
    sc = [r['sarcasm'] for r in results]
    m = [r['manipulation'] for r in results]
    return {
        'sentiment':    {'Positive': s.count('Positive'), 'Negative': s.count('Negative'), 'Neutral': s.count('Neutral')},
        'sarcasm':      {'Sarcastic': sc.count('Yes'), 'Not Sarcastic': sc.count('No')},
        'manipulation': {'Manipulative': m.count('Yes'), 'Not Manipulative': m.count('No')},
    }
