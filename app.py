"""
app.py - Flask Web Application for Sentiment/Sarcasm/Manipulation Detection
"""
import os
import traceback
import pandas as pd
import io
import csv
from flask import Flask, render_template, request, jsonify, Response
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'sentinelai-secret-2024'
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'csv'}
_models = None
_model_metrics = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_models():
    global _models, _model_metrics
    if _models is None:
        from model import models_exist, train_all_models
        from prediction import load_models
        if not models_exist():
            print("Training models for the first time (this takes ~30s)...")
            _model_metrics = train_all_models()
            print("Training complete!")
        _models = load_models()
        print("Models loaded successfully!")
    return _models


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def status():
    from model import models_exist
    return jsonify({'ready': models_exist()})


@app.route('/api/train', methods=['POST'])
def train():
    global _models, _model_metrics
    try:
        from model import train_all_models
        from prediction import load_models
        _model_metrics = train_all_models()
        _models = load_models()
        return jsonify({'success': True, 'metrics': _model_metrics})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/columns', methods=['POST'])
def get_columns():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if not file or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload a CSV file.'}), 400
    try:
        content = file.read()
        df = None
        for enc in ['utf-8', 'latin-1', 'cp1252']:
            try:
                df = pd.read_csv(io.BytesIO(content), encoding=enc, nrows=5)
                break
            except Exception:
                continue
        if df is None:
            return jsonify({'error': 'Could not parse CSV file.'}), 400

        from prediction import detect_text_column
        suggested = detect_text_column(df)
        str_cols = [col for col in df.columns if df[col].dtype == object]

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        with open(filepath, 'wb') as f:
            f.write(content)

        return jsonify({
            'columns': list(df.columns),
            'text_columns': str_cols,
            'suggested': suggested,
            'filename': filename,
            'preview': df.head(3).fillna('').to_dict(orient='records')
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Error reading file: {str(e)}'}), 500


@app.route('/api/analyze', methods=['POST'])
def analyze():
    global _model_metrics
    try:
        data = request.get_json()
        filename = data.get('filename')
        text_column = data.get('text_column')

        if not filename or not text_column:
            return jsonify({'error': 'Missing filename or text column'}), 400

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found. Please upload again.'}), 404

        df = None
        for enc in ['utf-8', 'latin-1', 'cp1252']:
            try:
                df = pd.read_csv(filepath, encoding=enc)
                break
            except Exception:
                continue
        if df is None:
            return jsonify({'error': 'Could not parse CSV file.'}), 400

        if text_column not in df.columns:
            return jsonify({'error': f'Column "{text_column}" not found in dataset'}), 400

        from prediction import process_dataframe, predict_batch, get_top_items, generate_chart_data
        models = get_models()

        texts = process_dataframe(df, text_column)
        if len(texts) == 0:
            return jsonify({'error': 'No valid text found in selected column'}), 400

        MAX_ROWS = 500
        truncated = len(texts) > MAX_ROWS
        texts = texts[:MAX_ROWS]

        results = predict_batch(texts, models)
        chart_data = generate_chart_data(results)
        top_sarcastic = get_top_items(results, 'sarcasm', 3)
        top_manipulative = get_top_items(results, 'manipulation', 3)

        display_results = []
        for r in results:
            display_results.append({
                **r,
                'text_short': r['text'][:200] + ('...' if len(r['text']) > 200 else '')
            })

        return jsonify({
            'success': True,
            'total': len(results),
            'truncated': truncated,
            'results': display_results,
            'chart_data': chart_data,
            'top_sarcastic': top_sarcastic,
            'top_manipulative': top_manipulative,
            'metrics': _model_metrics,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/download', methods=['POST'])
def download():
    try:
        data = request.get_json()
        results = data.get('results', [])

        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=[
            'text', 'sentiment', 'sarcasm', 'sarcasm_score',
            'manipulation', 'manipulation_score'
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                'text': r['text'],
                'sentiment': r['sentiment'],
                'sarcasm': r['sarcasm'],
                'sarcasm_score': r['sarcasm_score'],
                'manipulation': r['manipulation'],
                'manipulation_score': r['manipulation_score'],
            })

        csv_bytes = output.getvalue().encode('utf-8')
        return Response(
            csv_bytes,
            mimetype='text/csv',
            headers={'Content-Disposition': 'attachment; filename=sentinel_results.csv'}
        )
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    import threading
    import webbrowser

    print("=" * 55)
    print("  SentinelAI — Social Media Intelligence")
    print("=" * 55)
    print("  Opening browser at: http://127.0.0.1:5000")
    print("  Press CTRL+C to stop the server")
    print("=" * 55)

    # Open browser automatically after a short delay (so Flask is ready)
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()

    app.run(debug=False, host='127.0.0.1', port=5000, use_reloader=False)
