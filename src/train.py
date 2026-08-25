"""
Production training pipeline for the Intelligent Email Spam Detection System.
Executes 70/15/15 stratified split (Zero Data Leakage), generates 384-dim SBERT embeddings,
fuses 24 metadata features (weighted by META_WEIGHT=0.5 to balance SBERT vs Metadata vector norms),
benchmarks candidate classifiers (Logistic Regression, Linear SVM, Random Forest, HistGradientBoosting),
calibrates ALL models' probabilities, optimizes validation decision thresholds, evaluates on
hard-negative banking test set, and exports artifacts.
Purely relies on Sentence-BERT (all-MiniLM-L6-v2) + Metadata features (stale TF-IDF logic removed).
"""

import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix

from src.data_loader import load_clean_data, get_project_root
from src.preprocessing import combine_subject_body
from src.feature_engineering import add_engineered_features_df, FEATURE_COLUMNS, extract_features_from_dict
from src.embedding import generate_text_embeddings, MODEL_NAME
from src.evaluate import find_optimal_threshold, perform_error_analysis

META_WEIGHT = 0.5


def compute_comprehensive_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """
    Compute Accuracy, Precision, Recall, F1, Legitimate Recall (Ham Recall),
    False Positive Rate (FPR), and Confusion Matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    accuracy = float((tp + tn) / (tp + tn + fp + fn))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    legitimate_recall = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "legitimate_recall": legitimate_recall,
        "false_positive_rate": fpr,
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]
    }


def get_banking_validation_set():
    """
    Construct a hard-negative banking validation set with known labels.
    These are NOT in the training data — used purely for evaluation.
    """
    examples = [
        # HAM - Banking notifications
        {"subject": "Salary Credit – INR 48,000",
         "body": "Dear Customer, Your monthly salary of INR 48,000 has been credited to your savings account ending 6712 on August 25, 2026. Available Balance: INR 1,05,300. Thank you for banking with us.",
         "label": 0},
        {"subject": "Debit Card Transaction – INR 1,500",
         "body": "Dear Customer, INR 1,500 has been debited from your account ending 6712 on 25-Aug-2026 for POS purchase at Reliance Fresh. Balance: INR 1,03,800.",
         "label": 0},
        {"subject": "ATM Withdrawal – INR 4,000",
         "body": "Dear Customer, ATM cash withdrawal of INR 4,000 was completed from your account ending 6712 at ATM ID SBI-ATM-7823 on 25-Aug-2026. Balance: INR 99,800.",
         "label": 0},
        {"subject": "UPI Payment – INR 800",
         "body": "Your UPI payment of INR 800 to Dunzo was successfully completed on 25-Aug-2026. Transaction Ref: UPI/2026/0825/DUN001. Account ending 6712.",
         "label": 0},
        {"subject": "Fixed Deposit Maturity – INR 1,50,000",
         "body": "Dear Customer, Your Fixed Deposit of INR 1,50,000 (FD No. FD/2025/SBI/4521) has matured on 25-Aug-2026. Maturity amount of INR 1,62,750 has been credited to your savings account ending 6712.",
         "label": 0},
        {"subject": "Loan EMI Deducted – INR 22,000",
         "body": "Dear Customer, Your Home Loan EMI of INR 22,000 (Loan No. HL/2024/SBI/3456) has been deducted from your account ending 6712 on 25-Aug-2026. Next EMI: 25-Sep-2026.",
         "label": 0},
        {"subject": "Account Statement – August 2026",
         "body": "Dear Customer, Your monthly account statement for August 2026, account ending 6712 is now available on SBI YONO.",
         "label": 0},
        {"subject": "Interest Credited – INR 950",
         "body": "Dear Customer, Interest of INR 950 has been credited to your savings account ending 6712 for the quarter ending June 2026 at 2.70% p.a.",
         "label": 0},
        {"subject": "Credit Card Bill – August 2026",
         "body": "Dear Customer, Your credit card statement for August 2026 is ready. Card ending 9934. Total dues: INR 15,200. Minimum due: INR 1,520. Due date: 15-Sep-2026.",
         "label": 0},
        {"subject": "NEFT Transfer Successful – INR 12,000",
         "body": "Dear Customer, NEFT transfer of INR 12,000 to beneficiary Mrs. Anita Verma has been completed from your account ending 6712. NEFT Ref: NEFT/2026/0825/00456.",
         "label": 0},

        # SPAM - Phishing emails
        {"subject": "URGENT: Verify Your Account or Face Suspension",
         "body": "Dear Customer, Your bank account will be permanently suspended unless you verify your identity within 12 hours. Click the secure link below: http://192.168.10.55/verify-account Enter your net banking password and OTP to confirm.",
         "label": 1},
        {"subject": "Your Card Has Been Blocked – Reactivate Immediately",
         "body": "Dear Customer, Your debit card has been blocked due to suspicious transactions. To reactivate, enter your card number, CVV, and PIN at: http://card-unblock-now.com/auth",
         "label": 1},
        {"subject": "Claim Your Tax Refund – INR 15,000",
         "body": "Dear Taxpayer, You have an unclaimed income tax refund of INR 15,000. To claim, provide your bank account details and PAN at: http://tax-refund-claim.net/submit",
         "label": 1},
        {"subject": "Congratulations! You Won INR 5,00,000",
         "body": "You have been selected as the lucky winner of INR 5,00,000 in our annual customer appreciation program. To claim your prize, click: http://winner-claim.com/prize and provide your bank details.",
         "label": 1},
        {"subject": "Complete KYC Now or Account Will Be Frozen",
         "body": "Dear Customer, Your KYC is incomplete. Your account will be frozen within 48 hours. Update your Aadhaar, PAN, and net banking password at: http://kyc-update-mandatory.com/verify",
         "label": 1},
    ]
    return examples


def evaluate_on_banking_set(model, scaler, meta_weight, threshold):
    """
    Evaluate model on the hard-negative banking validation set.
    """
    examples = get_banking_validation_set()

    y_true = []
    y_pred = []
    y_probs = []
    results = []

    for ex in examples:
        combined_text = combine_subject_body(ex["subject"], ex["body"])
        sbert_vec = generate_text_embeddings(combined_text)

        feat_dict = extract_features_from_dict({
            "subject": ex["subject"],
            "body": ex["body"],
            "html_content": "",
            "attachment_count": 0
        })
        num_df = pd.DataFrame([feat_dict])[FEATURE_COLUMNS]
        num_scaled = scaler.transform(num_df) * meta_weight

        X_infer = np.hstack([sbert_vec, num_scaled])

        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(X_infer)[0, 1])
        else:
            proba = 1.0 if model.predict(X_infer)[0] == 1 else 0.0

        pred = 1 if proba >= threshold else 0
        expected_label = "SPAM" if ex["label"] == 1 else "HAM"
        predicted_label = "SPAM" if pred == 1 else "HAM"
        correct = "✅" if pred == ex["label"] else "❌"

        y_true.append(ex["label"])
        y_pred.append(pred)
        y_probs.append(proba)

        results.append({
            "subject": ex["subject"][:60],
            "expected": expected_label,
            "predicted": predicted_label,
            "spam_prob": f"{proba*100:.1f}%",
            "correct": correct
        })

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)

    accuracy = float(np.mean(y_true == y_pred))
    correct_count = int(np.sum(y_true == y_pred))
    total_count = len(y_true)

    # Compute HAM-specific recall (banking emails only)
    ham_mask = y_true == 0
    ham_correct = int(np.sum((y_true[ham_mask] == y_pred[ham_mask])))
    ham_total = int(ham_mask.sum())
    ham_recall = float(ham_correct / max(1, ham_total))

    # Compute SPAM-specific recall (phishing emails only)
    spam_mask = y_true == 1
    spam_correct = int(np.sum((y_true[spam_mask] == y_pred[spam_mask])))
    spam_total = int(spam_mask.sum())
    spam_recall = float(spam_correct / max(1, spam_total))

    return {
        "accuracy": accuracy,
        "correct": correct_count,
        "total": total_count,
        "ham_recall": ham_recall,
        "spam_recall": spam_recall,
        "results": results
    }


def train_spam_detector(random_state: int = 42) -> dict:
    """
    Train, validate, calibrate, and compare multiple classifiers on SBERT + Metadata features.
    """
    root_dir = get_project_root()
    models_dir = root_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1: Loading augmented clean dataset (with hard-negative banking examples)...")
    df = load_clean_data()
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns.")

    print("Step 2: Extracting 24 Engineered Metadata Features...")
    df["target"] = df["label_name"].apply(lambda x: 1 if str(x).lower() == "spam" else 0)
    df = add_engineered_features_df(df)

    df["combined_text"] = [
        combine_subject_body(s, b)
        for s, b in zip(df["subject"], df["body"])
    ]

    print("Step 3: Executing 70% Train / 15% Validation / 15% Test Stratified Split...")
    X_df = df.drop(columns=["target"])
    y = df["target"].values

    ham_count = int((y == 0).sum())
    spam_count = int((y == 1).sum())
    print(f"Total: {len(y)} | HAM: {ham_count} | SPAM: {spam_count}")

    # 70% Train, 30% Temp (Val + Test)
    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        X_df, y, test_size=0.30, random_state=random_state, stratify=y
    )

    # Split Temp 50/50 into Validation (15%) and Test (15%)
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, random_state=random_state, stratify=y_temp
    )

    print(f"Train set: {len(X_train_df)} | Val set: {len(X_val_df)} | Test set: {len(X_test_df)}")

    print("Step 4: Generating 384-dimensional Sentence-BERT Embeddings (all-MiniLM-L6-v2)...")
    train_embeddings = generate_text_embeddings(X_train_df["combined_text"].tolist(), show_progress=False)
    val_embeddings = generate_text_embeddings(X_val_df["combined_text"].tolist(), show_progress=False)
    test_embeddings = generate_text_embeddings(X_test_df["combined_text"].tolist(), show_progress=False)

    print(f"SBERT Embeddings Shape: Train {train_embeddings.shape}, Val {val_embeddings.shape}, Test {test_embeddings.shape}")

    print(f"Step 5: Scaling 24 Metadata Features with META_WEIGHT={META_WEIGHT}...")
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_train_df[FEATURE_COLUMNS]) * META_WEIGHT
    X_val_num = scaler.transform(X_val_df[FEATURE_COLUMNS]) * META_WEIGHT
    X_test_num = scaler.transform(X_test_df[FEATURE_COLUMNS]) * META_WEIGHT

    # 408-dimensional combined feature vectors (384 SBERT + 24 Metadata)
    X_train_c = np.hstack([train_embeddings, X_train_num])
    X_val_c = np.hstack([val_embeddings, X_val_num])
    X_test_c = np.hstack([test_embeddings, X_test_num])

    print("\nStep 6: Multi-Classifier Benchmarking & Threshold Grid Search...")

    # Model 1: Calibrated Logistic Regression (SBERT + Metadata)
    print("  Training Model B1: Calibrated Logistic Regression...")
    clf_lr_base = LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)
    clf_lr = CalibratedClassifierCV(clf_lr_base, cv=5, method='sigmoid')
    clf_lr.fit(X_train_c, y_train)
    val_probs_lr = clf_lr.predict_proba(X_val_c)[:, 1]
    best_result_lr = find_optimal_threshold(y_val, val_probs_lr)
    best_thresh_lr = best_result_lr["optimal_threshold"]
    test_probs_lr = clf_lr.predict_proba(X_test_c)[:, 1]
    test_preds_lr = (test_probs_lr >= best_thresh_lr).astype(int)
    metrics_lr = compute_comprehensive_metrics(y_test, test_preds_lr, test_probs_lr)
    metrics_lr["optimal_threshold"] = best_thresh_lr

    # Model 2: Calibrated Linear SVM (SBERT + Metadata)
    print("  Training Model B2: Calibrated Linear SVM...")
    clf_svm = CalibratedClassifierCV(LinearSVC(C=0.5, random_state=random_state, dual=False), cv=3)
    clf_svm.fit(X_train_c, y_train)
    val_probs_svm = clf_svm.predict_proba(X_val_c)[:, 1]
    best_thresh_svm = find_optimal_threshold(y_val, val_probs_svm)["optimal_threshold"]
    test_probs_svm = clf_svm.predict_proba(X_test_c)[:, 1]
    test_preds_svm = (test_probs_svm >= best_thresh_svm).astype(int)
    metrics_svm = compute_comprehensive_metrics(y_test, test_preds_svm, test_probs_svm)
    metrics_svm["optimal_threshold"] = best_thresh_svm

    # Model 3: Calibrated Random Forest (SBERT + Metadata)
    print("  Training Model B3: Calibrated Random Forest...")
    clf_rf = CalibratedClassifierCV(RandomForestClassifier(n_estimators=100, max_depth=12, random_state=random_state), cv=3)
    clf_rf.fit(X_train_c, y_train)
    val_probs_rf = clf_rf.predict_proba(X_val_c)[:, 1]
    best_thresh_rf = find_optimal_threshold(y_val, val_probs_rf)["optimal_threshold"]
    test_probs_rf = clf_rf.predict_proba(X_test_c)[:, 1]
    test_preds_rf = (test_probs_rf >= best_thresh_rf).astype(int)
    metrics_rf = compute_comprehensive_metrics(y_test, test_preds_rf, test_probs_rf)
    metrics_rf["optimal_threshold"] = best_thresh_rf

    # Model 4: Calibrated HistGradientBoosting (SBERT + Metadata)
    print("  Training Model B4: Calibrated HistGradientBoosting...")
    clf_gb = CalibratedClassifierCV(HistGradientBoostingClassifier(random_state=random_state), cv=3)
    clf_gb.fit(X_train_c, y_train)
    val_probs_gb = clf_gb.predict_proba(X_val_c)[:, 1]
    best_thresh_gb = find_optimal_threshold(y_val, val_probs_gb)["optimal_threshold"]
    test_probs_gb = clf_gb.predict_proba(X_test_c)[:, 1]
    test_preds_gb = (test_probs_gb >= best_thresh_gb).astype(int)
    metrics_gb = compute_comprehensive_metrics(y_test, test_preds_gb, test_probs_gb)
    metrics_gb["optimal_threshold"] = best_thresh_gb

    comparison_results = {
        "Model B1 (SBERT + Metadata + Logistic Regression)": metrics_lr,
        "Model B2 (SBERT + Metadata + Linear SVM)": metrics_svm,
        "Model B3 (SBERT + Metadata + Random Forest)": metrics_rf,
        "Model B4 (SBERT + Metadata + HistGradientBoosting)": metrics_gb
    }

    print(f"\n=== MULTI-MODEL COMPARISON ON ISOLATED TEST SET ({len(X_test_df)} Emails) ===")
    for model_name, res in comparison_results.items():
        print(f"[{model_name}]")
        print(f"   Accuracy: {res['accuracy']:.4f} | Precision: {res['precision']:.4f} | Recall: {res['recall']:.4f} | F1: {res['f1']:.4f} | Legitimate Recall: {res['legitimate_recall']:.4f} | FPR: {res['false_positive_rate']:.4f} | FP: {res['false_positives']} | FN: {res['false_negatives']}")

    # Select champion based on best F1 with lowest FPR
    best_model_name = None
    best_composite = -1.0
    for mname, mmetrics in comparison_results.items():
        composite = mmetrics["f1"] - (mmetrics["false_positive_rate"] * 3.0)
        if composite > best_composite:
            best_composite = composite
            best_model_name = mname

    champion_name = best_model_name
    model_map = {
        "Model B1 (SBERT + Metadata + Logistic Regression)": clf_lr,
        "Model B2 (SBERT + Metadata + Linear SVM)": clf_svm,
        "Model B3 (SBERT + Metadata + Random Forest)": clf_rf,
        "Model B4 (SBERT + Metadata + HistGradientBoosting)": clf_gb,
    }
    probs_map = {
        "Model B1 (SBERT + Metadata + Logistic Regression)": test_probs_lr,
        "Model B2 (SBERT + Metadata + Linear SVM)": test_probs_svm,
        "Model B3 (SBERT + Metadata + Random Forest)": test_probs_rf,
        "Model B4 (SBERT + Metadata + HistGradientBoosting)": test_probs_gb,
    }
    preds_map = {
        "Model B1 (SBERT + Metadata + Logistic Regression)": test_preds_lr,
        "Model B2 (SBERT + Metadata + Linear SVM)": test_preds_svm,
        "Model B3 (SBERT + Metadata + Random Forest)": test_preds_rf,
        "Model B4 (SBERT + Metadata + HistGradientBoosting)": test_preds_gb,
    }

    champion_model = model_map[champion_name]
    champion_thresh = comparison_results[champion_name]["optimal_threshold"]
    champion_metrics = comparison_results[champion_name]
    champion_test_probs = probs_map[champion_name]
    champion_test_preds = preds_map[champion_name]

    print(f"\nSelected Champion Model: {champion_name} (Threshold = {champion_thresh:.2f})")

    # Step 7: Hard-Negative Banking Evaluation
    print("\nStep 7: Evaluating on Hard-Negative Banking Validation Set...")
    banking_eval = evaluate_on_banking_set(champion_model, scaler, META_WEIGHT, champion_thresh)
    print(f"\n=== HARD-NEGATIVE BANKING EVALUATION ===")
    print(f"Accuracy: {banking_eval['accuracy']*100:.1f}% ({banking_eval['correct']}/{banking_eval['total']})")
    print(f"Banking HAM Recall: {banking_eval['ham_recall']*100:.1f}%")
    print(f"Phishing SPAM Recall: {banking_eval['spam_recall']*100:.1f}%")
    for r in banking_eval["results"]:
        print(f"  {r['correct']} [{r['predicted']}] (Spam: {r['spam_prob']}) - {r['subject']}")

    fp_df, fn_df = perform_error_analysis(X_test_df, y_test, champion_test_preds, champion_test_probs)

    print("\nStep 8: Saving Model Pipeline & Experimental Metadata...")
    joblib_path = models_dir / "final_spam_classifier.joblib"
    pkl_path = models_dir / "final_model" / "spam_classifier_pipeline.pkl"
    pkl_path.parent.mkdir(parents=True, exist_ok=True)

    pipeline_bundle = {
        "embedding_model_name": MODEL_NAME,
        "scaler": scaler,
        "meta_weight": META_WEIGHT,
        "model": champion_model,
        "model_lr": clf_lr,
        "model_svm": clf_svm,
        "model_rf": clf_rf,
        "model_gb": clf_gb,
        "model_name": champion_name,
        "optimal_threshold": champion_thresh,
        "feature_columns": FEATURE_COLUMNS,
        "training_stats": {
            "num_samples": len(df),
            "train_samples": len(X_train_df),
            "val_samples": len(X_val_df),
            "test_samples": len(X_test_df),
            "ham_count": ham_count,
            "spam_count": spam_count,
        }
    }

    joblib.dump(pipeline_bundle, joblib_path)
    joblib.dump(pipeline_bundle, pkl_path)

    metrics_export = {
        "champion_model": champion_name,
        "optimal_threshold": champion_thresh,
        "test_metrics": champion_metrics,
        "comparison_results": comparison_results,
        "banking_hard_negative_evaluation": {
            "accuracy": banking_eval["accuracy"],
            "ham_recall": banking_eval["ham_recall"],
            "spam_recall": banking_eval["spam_recall"],
            "correct": banking_eval["correct"],
            "total": banking_eval["total"],
            "details": banking_eval["results"]
        }
    }

    metrics_path = models_dir / "evaluation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_export, f, indent=4)

    metadata_export = {
        "project_name": "Intelligent Email Spam Detection System",
        "nlp_engine": "Sentence-BERT (all-MiniLM-L6-v2) + Engineered Metadata",
        "embedding_dimension": 384,
        "total_features": 408,
        "metadata_features": 24,
        "meta_weight": META_WEIGHT,
        "dataset_size": len(df),
        "ham_count": ham_count,
        "spam_count": spam_count,
        "best_model": champion_name,
        "optimal_threshold": champion_thresh,
        "accuracy": champion_metrics["accuracy"],
        "precision": champion_metrics["precision"],
        "recall": champion_metrics["recall"],
        "f1_score": champion_metrics["f1"],
        "legitimate_recall": champion_metrics["legitimate_recall"],
        "false_positive_rate": champion_metrics["false_positive_rate"],
        "false_positives": champion_metrics["false_positives"],
        "false_negatives": champion_metrics["false_negatives"],
        "confusion_matrix": champion_metrics["confusion_matrix"],
        "banking_eval_accuracy": banking_eval["accuracy"],
        "banking_eval_ham_recall": banking_eval["ham_recall"],
        "banking_eval_spam_recall": banking_eval["spam_recall"],
    }

    metadata_path = models_dir / "model_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata_export, f, indent=4)

    print(f"Artifacts successfully saved to {joblib_path}, {metrics_path}, and {metadata_path}")

    return {
        "champion_model": champion_name,
        "optimal_threshold": champion_thresh,
        "comparison_results": comparison_results,
        "banking_evaluation": banking_eval
    }


if __name__ == "__main__":
    train_spam_detector()
