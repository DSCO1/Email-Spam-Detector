"""
Inference engine for Sentence-BERT semantic embedding predictions, calibrated probabilities,
threshold decisioning, confidence classification, and transparent explainability generation.
Purely relies on Sentence-BERT (all-MiniLM-L6-v2) + 24 Metadata features (No TF-IDF).
Uses the SAME preprocessing, SBERT model, feature ordering, scaler, classifier,
and calibration pipeline as during training.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List

from src.data_loader import get_project_root
from src.preprocessing import preprocess_text, combine_subject_body
from src.feature_engineering import extract_features_from_dict, FEATURE_COLUMNS
from src.embedding import generate_text_embeddings
from src.explain import categorize_confidence, format_explanations


class EmailSpamPredictor:
    """
    Predictor class that loads trained SBERT + metadata model pipeline and performs inference.
    """
    def __init__(self, model_path: Path = None):
        root_dir = get_project_root()
        if model_path is None:
            joblib_path = root_dir / "models" / "final_spam_classifier.joblib"
            pkl_path = root_dir / "models" / "final_model" / "spam_classifier_pipeline.pkl"
            model_path = joblib_path if joblib_path.exists() else pkl_path
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {model_path}. Please run src.train first!")
        
        bundle = joblib.load(model_path)
        self.scaler = bundle["scaler"]
        self.meta_weight = bundle.get("meta_weight", 0.5)
        self.model = bundle["model"]
        self.model_name = bundle.get("model_name", "Sentence-BERT + Metadata Classifier")
        self.optimal_threshold = bundle.get("optimal_threshold", 0.50)
        self.feature_columns = bundle.get("feature_columns", FEATURE_COLUMNS)

    def predict_email(
        self,
        subject: str,
        body: str,
        html_content: str = "",
        attachment_count: int = 0
    ) -> Dict[str, Any]:
        """
        Predict whether an email is HAM or SPAM using Sentence-BERT embeddings + metadata.
        Uses the SAME pipeline as training: feature extraction → scaling → SBERT → concat → predict.
        """
        # 1. Structural & metadata feature extraction (24 features)
        raw_dict = {
            "subject": subject,
            "body": body,
            "html_content": html_content,
            "attachment_count": attachment_count
        }
        feat_dict = extract_features_from_dict(raw_dict)
        num_df = pd.DataFrame([feat_dict])[self.feature_columns]
        num_scaled = self.scaler.transform(num_df) * self.meta_weight

        # 2. Sentence-BERT 384-dimensional dense semantic embedding
        combined_text = combine_subject_body(subject, body)
        sbert_vec = generate_text_embeddings(combined_text)

        # 3. Concatenate into combined hybrid feature vector (408-dim)
        X_infer = np.hstack([sbert_vec, num_scaled])

        # 4. Predict calibrated probability
        if hasattr(self.model, "predict_proba"):
            proba = float(self.model.predict_proba(X_infer)[0, 1])
        elif hasattr(self.model, "decision_function"):
            dec = float(self.model.decision_function(X_infer)[0])
            proba = float(1 / (1 + np.exp(-dec)))
        else:
            proba = 1.0 if self.model.predict(X_infer)[0] == 1 else 0.0

        # 5. Threshold decisioning
        pred_class = 1 if proba >= self.optimal_threshold else 0
        label_name = "SPAM" if pred_class == 1 else "HAM"

        # 6. Confidence Band Categorization
        conf_meta = categorize_confidence(proba, threshold=self.optimal_threshold, feat_dict=feat_dict)

        # 7. Format risk and legitimate signal explanations
        signals_dict = format_explanations(feat_dict, is_spam=(pred_class == 1))

        return {
            "label": label_name,
            "prediction": int(pred_class),
            "spam_probability": float(proba),
            "ham_probability": float(1.0 - proba),
            "optimal_threshold": float(self.optimal_threshold),
            "confidence_band": conf_meta["band"],
            "confidence_level": conf_meta["level"],
            "recommendation": conf_meta["recommendation"],
            "is_uncertain": conf_meta["is_uncertain"],
            "model_name": self.model_name,
            "structural_features": feat_dict,
            "risk_signals": signals_dict["risk_signals"],
            "legitimate_signals": signals_dict["legitimate_signals"]
        }


if __name__ == "__main__":
    predictor = EmailSpamPredictor()
    res = predictor.predict_email(
        subject="Salary Credit Notification – Month of August 2026",
        body="Dear Customer, Your monthly salary of INR 85,000 has been credited to your HDFC Bank savings account."
    )
    print("Salary Credit Test Prediction:", res)
