"""
train_models.py - Standalone script to pre-train all models before running the app.
Run: python train_models.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from model import train_all_models, models_exist

if __name__ == '__main__':
    print("=" * 60)
    print("SentinelAI — Model Training Script")
    print("=" * 60)

    if models_exist():
        answer = input("Models already exist. Retrain? (y/N): ").strip().lower()
        if answer != 'y':
            print("Using existing models.")
            sys.exit(0)

    print("\nStarting training pipeline...")
    metrics = train_all_models()

    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    for model_name, m in metrics.items():
        print(f"\n{model_name.upper()} MODEL:")
        print(f"  Accuracy  : {m['accuracy']}%")
        print(f"  Precision : {m['precision']}%")
        print(f"  Recall    : {m['recall']}%")
        print(f"  F1-Score  : {m['f1']}%")

    print("\n All models saved to /models directory")
    print(" Ready to run the Flask app!")
    print("\nTo start the app: python app.py")
