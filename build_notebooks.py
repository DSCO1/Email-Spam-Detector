"""
Script to build updated academic notebooks matching 22 features, 70/15/15 split,
and false-positive recruitment email analysis.
"""

import nbformat as nbf
from pathlib import Path


def create_notebook_02():
    nb = nbf.v4.new_notebook()
    cells = []

    # Title & Metadata
    cells.append(nbf.v4.new_markdown_cell("""# Notebook 02: Exploratory Data Analysis & 24-Feature Structural Mining

**Project**: Intelligent Email Spam Detection System  
**Dataset**: SpamAssassin Cleaned Emails + Banking Hard-Negatives (`data/processed/emails_clean.csv`)  
**Scope**: Quantile Outlier Analysis (0% to 100%), Text N-Gram Mining, and Feature Correlation Heatmap.
"""))

    # Imports
    cells.append(nbf.v4.new_code_cell("""import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

from src.data_loader import load_clean_data
from src.feature_engineering import add_engineered_features_df, FEATURE_COLUMNS

df = load_clean_data()
df = add_engineered_features_df(df)
print("Loaded Cleaned Dataset Shape:", df.shape)
print("Total Engineered Features:", len(FEATURE_COLUMNS))
"""))

    # Part 10: Outlier Analysis
    cells.append(nbf.v4.new_markdown_cell("""## PART 10 — Quantile & Outlier Analysis

Evaluating quantiles (0%, 25%, 50%, 75%, 90%, 95%, 99%, 100%) across numerical features to handle right-skewed distributions cleanly without deleting emails.
"""))

    cells.append(nbf.v4.new_code_cell("""cols_to_analyze = [
    'subject_length', 'body_length', 'html_length', 
    'word_count', 'digit_count', 'exclamation_count', 'url_count',
    'urgent_word_count', 'promotional_word_count', 'phishing_keyword_count',
    'legitimate_banking_signal_count', 'phishing_pressure_score'
]

percentiles = [0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
percentile_df = df[cols_to_analyze].quantile(percentiles)
percentile_df.index = ['Min (0%)', '25%', 'Median (50%)', '75%', '90%', '95%', '99%', 'Max (100%)']

print("=== NUMERICAL FEATURE QUANTILE DISTRIBUTION TABLE ===")
display(percentile_df.T)
"""))

    # Part 11: Text & N-gram Analysis
    cells.append(nbf.v4.new_markdown_cell("""## PART 11 — Text & NLP Pattern Mining

Comparing top unigrams, bigrams, and trigrams for HAM vs SPAM emails.
"""))

    cells.append(nbf.v4.new_code_cell("""ham_text = df[df['label_name'] == 'ham']['model_text']
spam_text = df[df['label_name'] == 'spam']['model_text']

def get_top_ngrams(corpus, n=1, top_k=12, stop_words='english'):
    vec = CountVectorizer(ngram_range=(n, n), stop_words=stop_words, max_features=5000).fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.sum(axis=0)
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)
    return pd.DataFrame(words_freq[:top_k], columns=['ngram', 'count'])

ham_bigrams = get_top_ngrams(ham_text, n=2, top_k=12)
spam_bigrams = get_top_ngrams(spam_text, n=2, top_k=12)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.barplot(data=ham_bigrams, y='ngram', x='count', ax=axes[0], palette='Blues_r')
axes[0].set_title('Top 12 HAM Bigrams')

sns.barplot(data=spam_bigrams, y='ngram', x='count', ax=axes[1], palette='Reds_r')
axes[1].set_title('Top 12 SPAM Bigrams')
plt.tight_layout()
plt.show()
"""))

    # Part 12: Correlation Heatmap
    cells.append(nbf.v4.new_markdown_cell("""## PART 12 — Feature Correlation Heatmap

Correlation matrix across engineered features and target label.
"""))

    cells.append(nbf.v4.new_code_cell("""corr_cols = [
    'has_html', 'attachment_count', 'url_count', 'subject_length', 
    'body_length', 'word_count', 'digit_count', 'exclamation_count', 
    'uppercase_ratio', 'currency_symbol_count', 'urgent_word_count', 
    'promotional_word_count', 'phishing_keyword_count', 
    'legitimate_banking_signal_count', 'phishing_pressure_score', 'label'
]

corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(14, 11))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5)
plt.title('24-Feature Correlation Matrix Heatmap (including Target Label)')
plt.tight_layout()
plt.show()
"""))

    nb['cells'] = cells
    with open('notebooks/02_eda_and_text_analysis.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("Notebook 02 generated successfully.")


def create_notebook_03():
    nb = nbf.v4.new_notebook()
    cells = []

    # Title
    cells.append(nbf.v4.new_markdown_cell("""# Notebook 03: Model Training, Threshold Optimization, Hard-Negative Banking Evaluation & Explainability

**Project**: Intelligent Email Spam Detection System  
**Dataset**: Cleaned SpamAssassin Emails + Hard-Negative Banking Augmentation  
**Experimental Setup**: 70% Train, 15% Validation, 15% Test Stratified Split.
"""))

    # Code cell: Execute full training pipeline
    cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.train import train_spam_detector
from src.predict import EmailSpamPredictor

# Train pipeline & retrieve evaluation summary
results_summary = train_spam_detector(random_state=42)
"""))

    # Markdown: Benchmark Summary
    cells.append(nbf.v4.new_markdown_cell("""## Final Test Set Benchmark Results & 6 Required Test Cases Verification
"""))

    cells.append(nbf.v4.new_code_cell("""predictor = EmailSpamPredictor()

# 6 Required Test Cases
presets = [
    ("Salary Credit Notification – Month of August 2026", "Dear Customer, Your monthly salary of INR 52,500 has been credited to your HDFC Bank savings account ending 4821 on August 24, 2026 via NEFT transaction SAL/2026/0824. Available Balance: INR 1,42,850.00. Thank you for banking with us. HDFC Bank Service Team"),
    ("ATM Cash Withdrawal Confirmation – INR 5,000", "Dear Customer, Your ATM cash withdrawal of INR 5,000 was completed successfully at ATM ID ATM-9812 on August 25, 2026. Available balance: INR 48,250.00. State Bank of India"),
    ("UPI Payment Successful – INR 1,250", "Your UPI payment of INR 1,250 was successfully completed on August 25, 2026. Transaction status: Successful. You can view the complete transaction details in your official banking application. Regards, Digital Banking Team"),
    ("Fixed Deposit Maturity Notification – FD/2024/HDFC/7891", "Dear Customer, Your Fixed Deposit of INR 2,00,000 (FD No. FD/2024/HDFC/7891) has matured on August 25, 2026. The maturity amount of INR 2,34,500 including interest has been credited to your savings account ending 4821. Thank you for investing with HDFC Bank."),
    ("URGENT: Your Bank Account Will Be Terminated in 24 Hours", "Dear Account Holder, We detected suspicious unauthorized attempts on your bank account. Your account has been temporarily locked. To prevent permanent cancellation, you must verify your identity immediately by clicking the secure link below: http://192.168.1.105/bank-verification-login/auth.php Enter your account number, online banking password, and ATM PIN to restore access. Failure to verify within 24 hours will result in legal action and account freezing."),
    ("Account Suspended – Immediate Verification Required", "Dear Customer, Your bank account has been suspended due to unusual activity. To restore access, please verify your identity by providing your account number, password, and registered mobile OTP at the link below: http://secure-bank-verify.com/restore Failure to verify within 12 hours will result in permanent account closure.")
]

for title, body in presets:
    res = predictor.predict_email(title, body)
    print(f"[{res['label']}] (Spam Prob: {res['spam_probability']*100:.2f}%) - {title}")
"""))

    nb['cells'] = cells
    with open('notebooks/03_model_training_and_evaluation.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("Notebook 03 generated successfully.")


if __name__ == "__main__":
    create_notebook_02()
    create_notebook_03()

