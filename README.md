# SentinelAI — Advanced Social Media Intelligence

**TF-IDF + SVM powered detection of Sentiment, Sarcasm & Manipulation**

---

## 📦 Project Structure

```
sentiment_app/
├── app.py                  # Flask web application (main entry point)
├── preprocessing.py        # Text cleaning, lemmatization, TF-IDF
├── model.py                # SVM training, hyperparameter tuning, metrics
├── prediction.py           # Model loading and batch prediction
├── train_models.py         # Standalone training script
├── requirements.txt        # Python dependencies
├── sample_data.csv         # 50-row sample dataset to test with
├── models/                 # Saved model files (auto-created)
│   ├── sentiment_model.pkl
│   ├── sentiment_vectorizer.pkl
│   ├── sentiment_encoder.pkl
│   ├── sarcasm_model.pkl
│   ├── sarcasm_vectorizer.pkl
│   ├── manipulation_model.pkl
│   └── manipulation_vectorizer.pkl
├── templates/
│   └── index.html          # Main web UI
└── uploads/                # Temporary uploaded files (auto-created)
```

---

## 🚀 Quick Start (5 Steps)

### Step 1: Create a virtual environment
```bash
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on Mac/Linux:
source venv/bin/activate
```

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: (Optional) Pre-train models
```bash
python train_models.py
```
This trains all 3 SVM models and prints accuracy metrics.
Models are saved to the `/models` directory.

> **Note**: If you skip this step, models are trained automatically on first app startup (may take 30-60 seconds).

### Step 4: Start the Flask app
```bash
python app.py
```

### Step 5: Open in browser
```
http://localhost:5000
```

---

## 🔬 How It Works

### Pipeline
```
CSV Upload → Column Detection → Text Preprocessing → TF-IDF Features → SVM Prediction → Results
```

### 1. Preprocessing (`preprocessing.py`)
- Lowercasing
- URL and email removal
- Punctuation removal
- Stopword removal (NLTK)
- WordNet Lemmatization
- Handcrafted feature extraction (sarcasm indicators, caps ratio, manipulation phrases)

### 2. Feature Extraction
- **TF-IDF Vectorizer**: N-grams (1,2) for sentiment, (1,3) for sarcasm/manipulation
- **Max features**: 30,000
- **Sublinear TF scaling** for better performance
- **Combined features**: TF-IDF matrix + handcrafted numerical features (scipy sparse stacking)

### 3. Models (`model.py`)
| Model | Algorithm | Notes |
|-------|-----------|-------|
| Sentiment | LinearSVC | 3-class: Positive/Negative/Neutral |
| Sarcasm | SVC (RBF kernel) | Binary + probability scores |
| Manipulation | SVC (RBF kernel) | Binary + probability scores |

- **Class balancing**: `compute_class_weight('balanced')` passed to SVM
- **Evaluation metrics**: Accuracy, Precision, Recall, F1-Score

### 4. Web Application (`app.py`)
- Flask REST API with 4 endpoints
- Auto-detects text column in uploaded CSV
- Handles up to 500 rows (configurable)
- Returns JSON with predictions, chart data, top highlights

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/api/status` | GET | Check if models are trained |
| `/api/train` | POST | Train all models |
| `/api/columns` | POST | Get CSV columns (file upload) |
| `/api/analyze` | POST | Run full analysis pipeline |
| `/api/download` | POST | Download results as CSV |

---

## 📊 CSV Format

Your CSV can have **any column names** — the app will auto-detect the most suitable text column. You can also manually select which column to analyze.

**Supported encodings**: UTF-8, Latin-1, CP1252

**Missing values**: Handled automatically (empty rows skipped)

### Example valid CSV formats:
```csv
text,label
"This product is amazing!",
```
```csv
tweet_content,user_id,timestamp
"I love this product",user123,2024-01-01
```
```csv
review,rating,date
"Terrible experience",1,2024-01-01
```

---

## 📈 Output

For each text, the app outputs:
- **Sentiment**: Positive / Negative / Neutral
- **Sarcasm**: Yes / No + confidence score (%)
- **Manipulation**: Yes / No + confidence score (%)

Plus:
- Summary statistics
- 3 interactive charts (sentiment distribution, sarcasm, manipulation)
- Top 3 most sarcastic texts (highlighted)
- Top 3 most manipulative texts (highlighted)
- Downloadable CSV with all results

---

## ⚙️ Configuration

Edit `app.py` to change:
- `MAX_CONTENT_LENGTH`: Max upload file size (default 32MB)
- `MAX_ROWS`: Max rows to analyze (default 500, change in `analyze()` function)

Edit `model.py` to change:
- SVM hyperparameters (C, kernel, gamma)
- TF-IDF max_features, ngram_range

---

## 🛠️ Troubleshooting

**"Models not trained" message**: Click "Train Models" button or run `python train_models.py`

**NLTK download errors**: Run in Python shell:
```python
import nltk
nltk.download('all')
```

**Port already in use**: Change port in `app.py`:
```python
app.run(port=5001)
```

**Memory issues with large files**: Reduce MAX_ROWS in `app.py`

---

## 📦 Dependencies

- **Flask**: Web framework
- **scikit-learn**: TF-IDF, SVM, metrics
- **imbalanced-learn**: SMOTE for class balancing
- **NLTK**: Stopwords, lemmatization
- **pandas**: Data loading and manipulation
- **numpy / scipy**: Numerical operations and sparse matrices
- **joblib**: Model serialization

---

## 🎯 Sample Dataset

Use `sample_data.csv` (included) to test immediately. It contains 50 social media posts covering:
- Genuine positive/negative reviews
- Clearly sarcastic tweets
- Manipulation/misinformation posts
- Neutral content

---

*Built with TF-IDF + SVM | Sentiment · Sarcasm · Manipulation Detection*
