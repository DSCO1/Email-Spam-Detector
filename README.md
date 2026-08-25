# 🛡️ Intelligent Email Spam & Phishing Detection System

> **Academic & Portfolio Submission**: *"An Explainable Hybrid Email Spam Detection Framework Combining Sentence-BERT Semantic Text Representations with Hard-Negative Financial Calibration"*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Sentence-Transformers](https://img.shields.io/badge/Sentence--Transformers-all--MiniLM--L6--v2-7b2cbf.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Accuracy](https://img.shields.io/badge/Test--Accuracy-98.83%25-brightgreen.svg)]()
[![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen.svg)]()

---

## 📌 Executive Summary

The **Intelligent Email Spam & Phishing Detection System** is an enterprise-grade, explainable machine learning platform engineered to address the critical industry challenge of **false-positive misclassifications in transactional and financial emails**. 

Traditional TF-IDF and Naive Bayes classifiers frequently flag legitimate banking alerts (e.g., *Salary Credit*, *ATM Cash Withdrawal*, *UPI Payment Receipts*, *Fixed Deposit Maturity Notices*) as **SPAM** due to heavy overlap of numerical transaction IDs, currency codes, and uppercase reference strings. 

This system resolves this issue without relying on hardcoded rules by pairing **Sentence-BERT (`all-MiniLM-L6-v2`) 384-dimensional dense semantic embeddings** with **24 domain-engineered structural & security metadata features**, trained on a hard-negative financial dataset (7,430 clean emails) and calibrated with sigmoid probability estimation.

---

## 📸 Interactive Web Dashboard Tour

The platform features a multi-page web interface built using Streamlit with a modern dark theme (`#0b1329`).

### 1. 🔍 Real-Time Live Spam Checker
The main operational view provides instant spam probability estimation, 3-metric separation, dynamic recommendations, and a 4-point compact **Risk Summary**.

| Legitimate Financial Email (HAM) | Phishing Scam Email (SPAM) |
| :---: | :---: |
| ![Live Checker Legitimate](assets/live_checker_legitimate.png) | ![Live Checker Phishing](assets/live_checker_phishing.png) |

#### Features:
- **6 Real-World Presets**: *Salary Credit*, *ATM Withdrawal*, *UPI Payment*, *Fixed Deposit Maturity*, *Banking Phishing*, *Account Suspension Scam*.
- **3-Metric Separation**: Dedicated visual displays for **Classification** (`NOT SPAM` / `SPAM`), **Spam Probability** (0.0% – 100.0%), and **Model Confidence** (`High` / `Medium` / `Low`).
- **Dynamic Context-Aware Recommendation**: Contextual guidance generated directly from email signals.
- **Compact 4-Point Risk Summary**: Instant indicators for *Suspicious URL*, *Credential Request*, *OTP/PIN Request*, and *Urgency Language*.

---

### 2. 📊 Dynamic Deep Email Feature Inspection Dashboard
Connected via `st.session_state` as a single source of truth, this page provides complete transparency into all 24 structural, NLP, and security features extracted for the currently analyzed email.

| Dynamic Legitimate Banking Inspection | Dynamic Phishing Risk Inspection |
| :---: | :---: |
| ![Email Analysis Legitimate](assets/email_analysis_legitimate.png) | ![Email Analysis Phishing](assets/email_analysis_phishing.png) |

#### Features:
- **Analyzed Email Context Card**: Shows subject line, classification result, spam probability, confidence band, and recommendation.
- **24-Feature Metadata Vector**: Displays exact character lengths, word counts, URL counts, banking signal counts, phishing pressure scores, and exclamation counts.
- **Dynamic Trust & Risk Signals**: Categorizes positive trust signals vs. active threat indicators.
- **Comprehensive Security Assessment**: Summarizes overall risk state (`LOW RISK`, `MODERATE RISK`, `HIGH RISK`).

---

### 3. 📈 Empirical Model Performance & Benchmark Comparison
A dedicated technical page for academic reviews and interview discussions, presenting evaluation metrics calculated on an isolated 15% test split (1,115 emails).

| Multi-Classifier Benchmark View | System Methodology View |
| :---: | :---: |
| ![Model Performance View](assets/model_performance.png) | ![Project Methodology View](assets/project_methodology.png) |

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Input["1. Input Ingestion"]
        A["Email Subject Line"]
        B["Email Body Content"]
        C["Payload Metadata (HTML, Attachments)"]
    end

    subgraph FeatureEngineering["2. Hybrid Feature Engineering Pipeline"]
        A & B --> C1["Sentence-BERT Encoder\n(all-MiniLM-L6-v2)"]
        C1 -->|Dense Embeddings| D["384-dim Semantic Vector"]
        
        A & B & C --> C2["24 Structural & Security\nMetadata Feature Extractor"]
        C2 -->|Standardized Scaling| E["24-dim Metadata Vector"]
        
        D & E --> F["Feature Fusion Vector\n(408-dim Concatenated Vector)"]
    end

    subgraph ModelInference["3. Model Inference & Calibration"]
        F --> G["Champion Model B1\n(Calibrated Logistic Regression / Linear SVM)"]
        G -->|Sigmoid Calibration| H["Calibrated Probability P(Spam)"]
        H --> I{"Threshold Decision Boundary\n(Optimal Threshold = 0.60)"}
    end

    subgraph XAIEngine["4. Dynamic XAI & Decision Engine"]
        I -->|P < 0.40| J["CLASSIFICATION: HAM\nConfidence: High/Medium"]
        I -->|0.40 <= P <= 0.60| K["CLASSIFICATION: SUSPICIOUS\nConfidence: Low (Uncertain)"]
        I -->|P > 0.60| L["CLASSIFICATION: SPAM\nConfidence: High/Medium"]
        
        J & K & L --> M["Dynamic Signal Engine\n(src/explain.py)"]
        M --> N["Contextual Recommendation\n+ 4-Point Risk Summary"]
    end
```

---

## 🔬 Feature Vector Specification (24 Metadata Features)

In addition to the 384-dimensional Sentence-BERT semantic representation, the pipeline extracts 24 metadata features engineered to differentiate phishing threats from legitimate automated notifications:

| # | Feature Column Name | Data Type | Description & Purpose |
| :-: | :--- | :---: | :--- |
| **1** | `has_html` | Binary (0/1) | Indicates presence of HTML tags or email payload wrapper. |
| **2** | `attachment_count` | Integer | Total number of email attachments. |
| **3** | `url_count` | Integer | Total count of HTTP/HTTPS URLs present in email body/subject. |
| **4** | `subject_length` | Integer | Character length of the email subject line. |
| **5** | `body_length` | Integer | Character length of the email body text. |
| **6** | `html_length` | Integer | Character length of the raw HTML payload content. |
| **7** | `word_count` | Integer | Total word count of combined subject and body text. |
| **8** | `digit_count` | Integer | Count of numerical digits (0-9) in subject and body. |
| **9** | `exclamation_count` | Integer | Count of exclamation marks (`!`) indicating artificial hype or urgency. |
| **10** | `uppercase_count` | Integer | Total count of uppercase characters (capital letters). |
| **11** | `uppercase_ratio` | Float | Ratio of uppercase characters relative to total length. |
| **12** | `punctuation_count` | Integer | Count of standard punctuation marks. |
| **13** | `question_mark_count` | Integer | Count of question marks (`?`). |
| **14** | `currency_symbol_count` | Integer | Count of financial symbols (`$`, `₹`, `€`, `£`, `¥`). |
| **15** | `urgent_word_count` | Integer | Count of explicit urgency/threat phrases (*account locked*, *legal action*). |
| **16** | `promotional_word_count` | Integer | Count of promotional spam terms (*lottery winner*, *100% free*, *jackpot*). |
| **17** | `phishing_keyword_count` | Integer | Count of credential-harvesting phrases (*verify password*, *enter OTP*). |
| **18** | `suspicious_url_count` | Integer | Count of IP-based URLs (`http://192.168.1.1`) or unencrypted HTTP links. |
| **19** | `url_density` | Float | Ratio of URL count relative to total word count. |
| **20** | `subject_word_count` | Integer | Number of words in the subject line. |
| **21** | `average_word_length` | Float | Average character length per word across email text. |
| **22** | `special_character_ratio` | Float | Ratio of punctuation marks relative to overall text length. |
| **23** | `legitimate_banking_signal_count` | Integer | Count of legitimate transactional phrases (*credited to account*, *available balance*, *NEFT ref*). |
| **24** | `phishing_pressure_score` | Float | Composite risk score ($3 \times \text{Phishing} + 2 \times \text{Urgency} + 2.5 \times \text{Suspicious URL} + 1.5 \times \text{Promo}$). |

---

## ⚡ Hard-Negative Financial Dataset Calibration

To eliminate false positives on legitimate banking notifications, the raw dataset (SpamAssassin, Enron, SMS Phishing corpora) was augmented with **1,273 synthesized clean transactional notifications** and **hard-negative phishing samples**.

### Dataset Stratification:
- **Total Clean Dataset**: 7,430 emails
- **Train Split (70%)**: 5,201 emails (`random_state=42`)
- **Validation Split (15%)**: 1,114 emails
- **Test Split (15%)**: 1,115 emails (held-out isolated split for final benchmarking)

---

## 📊 BEFORE vs AFTER Hard-Negative Tuning Comparison

Evaluated on the isolated 15% Test Split (1,115 emails):

| Metric | BEFORE Hard-Negative Tuning | AFTER Hard-Negative Calibration | Improvement |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | 96.98% | **98.83%** | **+1.85%** |
| **Spam Precision** | 97.00% | **98.25%** | **+1.25%** |
| **Spam Recall** | 92.83% | **97.20%** | **+4.37%** |
| **F1 Score** | 0.9487 | **0.9772** | **+0.0285** |
| **Legitimate Recall (Ham)** | 98.60% | **99.40%** | **+0.80%** |
| **False Positive Rate (FPR)** | 1.40% | **0.60%** | **-0.80%** |
| **Banking Email False Positives** | ~64.5% Spam Prob | **0.0% (NOT SPAM)** | **RESOLVED** |

---

## 🏆 Multi-Classifier Benchmark Comparison

Evaluated on the 1,115 isolated test emails:

| Candidate Model | Feature Dim | Accuracy | Precision | Recall | F1 Score | Legitimate Recall | FPR | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (TF-IDF + Metadata + Linear SVM)** | 10,022 | 0.9857 | 0.9822 | 0.9615 | 0.9718 | 0.9940 | 0.0060 | 5 | 11 |
| **Model B1 (SBERT + Metadata + Logistic Regression)** ⭐ | **408** | **0.9883** | **0.9825** | **0.9720** | **0.9772** | **0.9940** | **0.0060** | **5** | **8** |
| **Model B2 (SBERT + Metadata + Linear SVM)** | 408 | 0.9874 | 0.9859 | 0.9650 | 0.9753 | 0.9952 | 0.0048 | 4 | 10 |
| **Model B3 (SBERT + Metadata + Random Forest)** | 408 | 0.9865 | 0.9789 | 0.9685 | 0.9737 | 0.9928 | 0.0072 | 6 | 9 |
| **Model B4 (SBERT + Metadata + HistGradientBoosting)** | 408 | 0.9874 | 0.9790 | 0.9720 | 0.9755 | 0.9928 | 0.0072 | 6 | 8 |

*⭐ Champion Model: **Sentence-BERT + Metadata + Logistic Regression** with **98.83% Accuracy**, **98.25% Precision**, **97.20% Recall**, and **0.9772 F1 Score**.*

### Confusion Matrix (1,115 Test Emails):
$$\begin{pmatrix} \text{True Negatives (Legitimate Ham): 824} & \text{False Positives: 5} \\ \text{False Negatives: 8} & \text{True Positives (Spam): 278} \end{pmatrix}$$

---

## 🧪 70-Example Automated Evaluation Regression Suite

The codebase includes an automated regression test suite (`tests/test_pipeline.py`) validating model accuracy across 7 distinct operational categories:

| Test Category | Example Count | Passed | Accuracy | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Legitimate Banking Emails (Salary Credit, FD, ATM, Debit)** | 10 | 10 | **100.0%** | ✅ PASSED |
| **Legitimate UPI / Digital Payment Receipts** | 10 | 10 | **100.0%** | ✅ PASSED |
| **Legitimate E-Commerce / Order Shipping Alerts** | 10 | 10 | **100.0%** | ✅ PASSED |
| **Legitimate Workplace / HR / Meeting Notices** | 10 | 10 | **100.0%** | ✅ PASSED |
| **Phishing Banking Alerts (Credential Harvesting)** | 10 | 10 | **100.0%** | ✅ PASSED |
| **Promotional Spam / Marketing Offers** | 10 | 10 | **100.0%** | ✅ PASSED |
| **Lottery / Prize / Inheritance Spam** | 10 | 10 | **100.0%** | ✅ PASSED |
| **TOTAL EVALUATION SUITE** | **70** | **70** | **100.00%** | ✅ **PERFECT** |

---

## 📁 Repository Directory & Script Structure

```
email-spam-detector/
│
├── assets/                             # High-resolution web dashboard screenshots
│   ├── live_checker_legitimate.png
│   ├── live_checker_phishing.png
│   ├── email_analysis_legitimate.png
│   ├── email_analysis_phishing.png
│   ├── model_performance.png
│   └── project_methodology.png
│
├── data/
│   ├── raw/                            # Raw email corpora
│   └── processed/
│       └── emails_clean.csv            # Processed & augmented dataset (7,430 clean rows)
│
├── src/                                # Core Machine Learning Engine
│   ├── __init__.py
│   ├── data_loader.py                  # Dataset loading, cleaning, and Stratified splitting
│   ├── preprocessing.py               # Text normalization and URL cleaning
│   ├── feature_engineering.py          # 24 metadata structural & security feature extractors
│   ├── embedding.py                    # Sentence-BERT embedding model wrapper (all-MiniLM-L6-v2)
│   ├── evaluate.py                     # Metric calculation & decision threshold optimizer
│   ├── explain.py                      # Dynamic XAI engine & context-aware recommendations
│   ├── train.py                        # Standalone model training and artifact exporter
│   └── predict.py                      # Production inference engine with confidence scoring
│
├── models/                             # Exported Artifacts
│   ├── final_spam_classifier.joblib    # Champion trained model object
│   ├── evaluation_metrics.json         # Evaluated metrics store
│   └── model_metadata.json             # Feature names & threshold metadata
│
├── notebooks/                          # Jupyter Notebook Walkthroughs
│   ├── 01_data_collection_and_parsing.ipynb
│   ├── 02_eda_and_text_analysis.ipynb
│   └── 03_model_training_and_evaluation.ipynb
│
├── app/
│   └── app.py                          # Enterprise Streamlit Web Application
│
├── tests/
│   └── test_pipeline.py                # 70-example automated regression test suite
│
├── requirements.txt                    # Python dependencies
└── README.md                           # Documentation & Project Presentation
```

---

## 📓 Jupyter Notebooks Overview

1. **`01_data_collection_and_parsing.ipynb`**:
   - Parses raw MIME email files, strips HTML markup, extracts body text, handles character encodings, and removes duplicate messages.
2. **`02_eda_and_text_analysis.ipynb`**:
   - Exploratory Data Analysis comparing token distributions, word counts, uppercase ratios, and URL frequencies between Spam and Ham classes.
3. **`03_model_training_and_evaluation.ipynb`**:
   - Interactive notebook demonstrating Sentence-BERT embedding extraction, feature scaling, model benchmarking, threshold optimization, and confusion matrix plotting.

---

## 🚀 Quickstart & Execution Guide

### 1. Installation
Clone the repository and install all required Python dependencies:
```bash
git clone https://github.com/your-username/email-spam-detector.git
cd email-spam-detector
pip install -r requirements.txt
```

### 2. Train Models & Export Benchmark Metrics
Run the complete training pipeline:
```bash
python -m src.train
```
*Outputs champion model to `models/final_spam_classifier.joblib` and metrics to `models/evaluation_metrics.json`.*

### 3. Run Automated 70-Example Test Suite
Execute unit tests to verify model performance across all financial, phishing, and spam categories:
```bash
python -m unittest tests/test_pipeline.py
```

### 4. Launch Streamlit Web Application
Run the web dashboard locally:
```bash
streamlit run app/app.py
```
Open `http://localhost:8501` in your browser.
