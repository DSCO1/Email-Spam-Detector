"""
Production Streamlit Web Application: Intelligent Email Spam Detection System
Polished, enterprise-grade AI email security dashboard for B.Tech project demo & technical interviews.
Preserves Sentence-BERT + 24 Metadata Features, Calibrated Probabilities, and ML Pipeline.
"""

import sys
import json
import torch  # Pre-import torch to avoid Streamlit module watcher conflicts
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.predict import EmailSpamPredictor
from src.embedding import get_embedding_model

# Configure Streamlit Page Settings
st.set_page_config(
    page_title="Intelligent Email Spam Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling for Modern Dark Theme AI Dashboard
st.markdown("""
<style>
    /* Dark Theme Core */
    .stApp {
        background-color: #0b1329;
        color: #f1f5f9;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #070d1e !important;
        border-right: 1px solid #1e293b;
    }

    /* Header Banner */
    .header-card {
        background: linear-gradient(135deg, #131f37 0%, #0b1329 100%);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
        margin-bottom: 20px;
    }
    
    .header-title {
        font-size: 1.9rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
        letter-spacing: -0.5px;
    }

    .header-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        font-weight: 500;
    }

    /* Primary Result Cards */
    .result-card-ham {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(6, 95, 70, 0.12) 100%);
        border: 1px solid #10b981;
        border-radius: 14px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(16, 185, 129, 0.15);
    }

    .result-card-spam {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.08) 0%, rgba(153, 27, 27, 0.12) 100%);
        border: 1px solid #ef4444;
        border-radius: 14px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(239, 68, 68, 0.15);
    }

    .result-card-uncertain {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.08) 0%, rgba(180, 83, 9, 0.12) 100%);
        border: 1px solid #f59e0b;
        border-radius: 14px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(245, 158, 11, 0.15);
    }

    /* Result Badges */
    .badge-ham {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid #10b981;
        border-radius: 8px;
        padding: 6px 16px;
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: 0.5px;
    }

    .badge-spam {
        display: inline-block;
        background-color: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid #ef4444;
        border-radius: 8px;
        padding: 6px 16px;
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: 0.5px;
    }

    .badge-uncertain {
        display: inline-block;
        background-color: rgba(245, 158, 11, 0.2);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        border-radius: 8px;
        padding: 6px 16px;
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: 0.5px;
    }

    /* Metric Display Box inside Result Card */
    .metric-box {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 14px 18px;
        text-align: center;
    }

    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }

    .metric-value-ham {
        font-size: 1.6rem;
        font-weight: 800;
        color: #34d399;
    }

    .metric-value-spam {
        font-size: 1.6rem;
        font-weight: 800;
        color: #f87171;
    }

    .metric-value-neutral {
        font-size: 1.6rem;
        font-weight: 800;
        color: #38bdf8;
    }

    /* Signal Cards */
    .signal-item-positive {
        background-color: rgba(16, 185, 129, 0.08);
        border-left: 3px solid #10b981;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.92rem;
        color: #a7f3d0;
    }

    .signal-item-risk {
        background-color: rgba(239, 68, 68, 0.08);
        border-left: 3px solid #ef4444;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.92rem;
        color: #fecaca;
    }

    /* Section Cards */
    .section-card {
        background-color: #131f37;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
    }

    /* Compact Button Presets */
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def init_sbert_model():
    """Cache SBERT embedding transformer weights in Streamlit memory."""
    return get_embedding_model()


@st.cache_resource
def load_predictor():
    try:
        init_sbert_model()
        return EmailSpamPredictor()
    except Exception as e:
        st.error(f"Error loading predictor artifact: {e}")
        return None


@st.cache_data
def load_metadata():
    meta_path = root_dir / "models" / "model_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r") as f:
            return json.load(f)
    return {
        "dataset_size": 7515,
        "best_model": "Model B1 (SBERT + Metadata + Logistic Regression)",
        "accuracy": 0.9770,
        "recall": 0.9241,
        "precision": 0.9853,
        "f1_score": 0.9537,
        "legitimate_recall": 0.9952,
        "false_positive_rate": 0.0048
    }


predictor = load_predictor()
metadata = load_metadata()

# -----------------------------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------------------------
st.sidebar.markdown("<h2 style='margin-bottom: 0px;'>🛡️ Email Security</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='color: #64748b; font-size: 0.85rem;'>Intelligent Spam Classifier</p>", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation",
    ["🔍 Live Spam Checker", "📊 Email Analysis", "📈 Model Performance", "ℹ️ Project & Methodology"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("<p style='font-size: 0.8rem; font-weight: 700; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px;'>Model Summary</p>", unsafe_allow_html=True)

# Compact Sidebar Metrics
st.sidebar.markdown(f"""
<div style='background-color: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 12px; font-size: 0.85rem; line-height: 1.8;'>
    <div><b>Dataset Size:</b> <span style='color: #38bdf8;'>{metadata.get('dataset_size', 7515):,}</span> Emails</div>
    <div><b>NLP Engine:</b> <span style='color: #38bdf8;'>Sentence-BERT</span></div>
    <div><b>Test Accuracy:</b> <span style='color: #34d399;'>{metadata.get('accuracy', 0.9770)*100:.2f}%</span></div>
    <div><b>Legitimate Recall:</b> <span style='color: #34d399;'>{metadata.get('legitimate_recall', 0.9952)*100:.2f}%</span></div>
    <div><b>False Positive Rate:</b> <span style='color: #f87171;'>{metadata.get('false_positive_rate', 0.0048)*100:.2f}%</span></div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# HEADER
# -----------------------------------------------------------------------------
st.markdown("""
<div class="header-card">
    <div class="header-title">Intelligent Email Spam Detection System</div>
    <div class="header-subtitle">Sentence-BERT Semantic Embeddings • Metadata Features • Hard-Negative Financial Calibration</div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PAGE 1: LIVE SPAM CHECKER
# -----------------------------------------------------------------------------
if "latest_analysis" not in st.session_state:
    st.session_state["latest_analysis"] = None

if page == "🔍 Live Spam Checker":
    
    # Preset Session State Handling
    if "preset_subj" not in st.session_state:
        st.session_state["preset_subj"] = ""
    if "preset_body" not in st.session_state:
        st.session_state["preset_body"] = ""

    # Helper function to load and analyze preset
    def load_preset(subj, body):
        st.session_state["preset_subj"] = subj
        st.session_state["preset_body"] = body
        if predictor:
            res = predictor.predict_email(subj, body)
            res["subject"] = subj
            res["body"] = body
            res["html_content"] = ""
            res["attachment_count"] = 0
            st.session_state["latest_analysis"] = res

    # Sample Test Presets Section (Compact & Visually Consistent)
    st.markdown("<p style='font-size: 0.9rem; font-weight: 600; color: #94a3b8; margin-bottom: 8px;'>SELECT SAMPLE PRESET TO TEST:</p>", unsafe_allow_html=True)
    col_p1, col_p2, col_p3, col_p4, col_p5, col_p6 = st.columns(6)

    if col_p1.button("Salary Credit", use_container_width=True):
        load_preset(
            "Salary Credit Notification – Month of August 2026",
            "Dear Customer,\n\nYour monthly salary of INR 52,500 has been credited to your HDFC Bank savings account ending 4821 on August 24, 2026 via NEFT transaction SAL/2026/0824.\n\nAvailable Balance: INR 1,42,850.00.\n\nThank you for banking with us.\n\nHDFC Bank Service Team"
        )
        st.rerun()

    if col_p2.button("ATM Withdrawal", use_container_width=True):
        load_preset(
            "ATM Cash Withdrawal Confirmation – INR 5,000",
            "Dear Customer,\n\nYour ATM cash withdrawal of INR 5,000 was completed successfully at ATM ID ATM-9812 on August 25, 2026.\n\nAvailable balance: INR 48,250.00.\n\nState Bank of India"
        )
        st.rerun()

    if col_p3.button("UPI Payment", use_container_width=True):
        load_preset(
            "UPI Payment Successful – INR 1,250",
            "Your UPI payment of INR 1,250 was successfully completed on August 25, 2026.\n\nTransaction status: Successful.\n\nYou can view the complete transaction details in your official banking application.\n\nRegards,\nDigital Banking Team"
        )
        st.rerun()

    if col_p4.button("Fixed Deposit Maturity", use_container_width=True):
        load_preset(
            "Fixed Deposit Maturity Notification – FD/2024/HDFC/7891",
            "Dear Customer,\n\nYour Fixed Deposit of INR 2,00,000 (FD No. FD/2024/HDFC/7891) has matured on August 25, 2026. The maturity amount of INR 2,34,500 including interest has been credited to your savings account ending 4821.\n\nThank you for investing with HDFC Bank."
        )
        st.rerun()

    if col_p5.button("Banking Phishing", use_container_width=True):
        load_preset(
            "URGENT: Your Bank Account Will Be Terminated in 24 Hours",
            "Dear Account Holder,\n\nWe detected suspicious unauthorized attempts on your bank account. Your account has been temporarily locked.\n\nTo prevent permanent cancellation, you must verify your identity immediately by clicking the secure link below:\n\nhttp://192.168.1.105/bank-verification-login/auth.php\n\nEnter your account number, online banking password, and ATM PIN to restore access.\n\nFailure to verify within 24 hours will result in legal action and account freezing."
        )
        st.rerun()

    if col_p6.button("Account Suspension Scam", use_container_width=True):
        load_preset(
            "Account Suspended – Immediate Verification Required",
            "Dear Customer,\n\nYour bank account has been suspended due to unusual activity. To restore access, please verify your identity by providing your account number, password, and registered mobile OTP at the link below.\n\nhttp://secure-bank-verify.com/restore\n\nFailure to verify within 12 hours will result in permanent account closure."
        )
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # 2-Column Split: Input on Left, Result Card on Right
    col_input, col_result = st.columns([1, 1], gap="large")

    with col_input:
        st.markdown("<h4 style='margin-bottom: 12px; font-weight: 700;'>1. Email Content Input</h4>", unsafe_allow_html=True)
        subject_input = st.text_input("Subject Line:", value=st.session_state["preset_subj"], placeholder="Enter email subject...")
        body_input = st.text_area("Email Body:", value=st.session_state["preset_body"], height=190, placeholder="Paste email body text here...")

        with st.expander("⚙️ Payload & Attachment Options"):
            has_html_check = st.checkbox("Simulate HTML Payload", value=False)
            attachment_count_input = st.number_input("Attachment Count", min_value=0, max_value=10, value=0)

        classify_btn = st.button("🚀 Analyze & Classify Email", type="primary", use_container_width=True)

    with col_result:
        st.markdown("<h4 style='margin-bottom: 12px; font-weight: 700;'>2. Real-Time Security Assessment</h4>", unsafe_allow_html=True)

        if classify_btn or (subject_input.strip() or body_input.strip()):
            if not subject_input.strip() and not body_input.strip():
                st.info("👆 Enter email content or click a sample preset above to begin analysis.")
            elif predictor is None:
                st.error("Predictor model missing. Please run src.train first.")
            else:
                html_payload = "<html><body>" + body_input + "</body></html>" if has_html_check else ""
                
                # Perform real prediction using exact backend model
                result = predictor.predict_email(
                    subject=subject_input,
                    body=body_input,
                    html_content=html_payload,
                    attachment_count=attachment_count_input
                )
                result["subject"] = subject_input
                result["body"] = body_input
                result["html_content"] = html_payload
                result["attachment_count"] = attachment_count_input

                # Save to shared application state for single source of truth
                st.session_state["latest_analysis"] = result

                label = result["label"]
                prob_pct = result["spam_probability"] * 100
                is_uncertain = result["is_uncertain"]
                conf_level = result["confidence_level"]
                recommendation = result["recommendation"]

                # -------------------------------------------------------------
                # PRIMARY RESULT CARD
                # -------------------------------------------------------------
                if is_uncertain:
                    card_class = "result-card-uncertain"
                    badge_markup = f'<div class="badge-uncertain">⚠️ MEDIUM SPAM PROBABILITY</div>'
                    val_class = "metric-value-neutral"
                    class_text = "SUSPICIOUS"
                elif label == "SPAM":
                    card_class = "result-card-spam"
                    badge_markup = f'<div class="badge-spam">🚨 HIGH SPAM PROBABILITY</div>'
                    val_class = "metric-value-spam"
                    class_text = "SPAM"
                else:
                    card_class = "result-card-ham"
                    badge_markup = f'<div class="badge-ham">✓ LOW SPAM PROBABILITY</div>'
                    val_class = "metric-value-ham"
                    class_text = "NOT SPAM"

                st.markdown(f"""
                <div class="{card_class}">
                    <div style="margin-bottom: 16px;">
                        {badge_markup}
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px;">
                        <div class="metric-box">
                            <div class="metric-label">CLASSIFICATION</div>
                            <div class="{val_class}">{class_text}</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-label">SPAM PROBABILITY</div>
                            <div class="{val_class}">{prob_pct:.1f}%</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-label">MODEL CONFIDENCE</div>
                            <div class="metric-value-neutral">{conf_level}</div>
                        </div>
                    </div>
                    <div style="background: rgba(15, 23, 42, 0.5); border-left: 3px solid #38bdf8; border-radius: 6px; padding: 10px 14px; font-size: 0.9rem; color: #e2e8f0;">
                        <b>Recommendation:</b> {recommendation}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.progress(result["spam_probability"])

                # -------------------------------------------------------------
                # "WHY DID THE MODEL DECIDE THIS?" (4-6 COMPACT SIGNALS)
                # -------------------------------------------------------------
                st.markdown("<h5 style='margin-top: 18px; margin-bottom: 10px; font-weight: 700; color: #f1f5f9;'>Why Did The Model Decide This?</h5>", unsafe_allow_html=True)

                # Collect top 4-6 signals reflecting real model output
                displayed_signals = []

                if label == "HAM":
                    # Show legitimate signals first
                    for leg in result["legitimate_signals"][:5]:
                        displayed_signals.append((leg, "positive"))
                    for rsk in result["risk_signals"][:2]:
                        displayed_signals.append((rsk, "risk"))
                else:
                    # Show risk signals first
                    for rsk in result["risk_signals"][:5]:
                        displayed_signals.append((rsk, "risk"))
                    for leg in result["legitimate_signals"][:2]:
                        displayed_signals.append((leg, "positive"))

                # Limit to 6 signals max for clean readability
                displayed_signals = displayed_signals[:6]

                for sig_text, sig_type in displayed_signals:
                    sig_class = "signal-item-positive" if sig_type == "positive" else "signal-item-risk"
                    st.markdown(f'<div class="{sig_class}">{sig_text}</div>', unsafe_allow_html=True)

                # -------------------------------------------------------------
                # COMPACT RISK SUMMARY SECTION
                # -------------------------------------------------------------
                st.markdown("<h5 style='margin-top: 18px; margin-bottom: 10px; font-weight: 700; color: #f1f5f9;'>Risk Summary</h5>", unsafe_allow_html=True)
                sf = result["structural_features"]

                # 1. Suspicious URL
                if sf.get("suspicious_url_count", 0) > 0:
                    url_status = "⚠️ Suspicious URL — Detected"
                    url_class = "signal-item-risk"
                else:
                    url_status = "✓ Suspicious URL — Not detected"
                    url_class = "signal-item-positive"

                # 2. Credential Request
                if sf.get("phishing_keyword_count", 0) > 0:
                    cred_status = "⚠️ Credential Request — Detected"
                    cred_class = "signal-item-risk"
                else:
                    cred_status = "✓ Credential Request — Not detected"
                    cred_class = "signal-item-positive"

                # 3. OTP/PIN/Password Request
                comb_text = (subject_input + " " + body_input).lower()
                if any(w in comb_text for w in ["otp", "pin", "password", "cvv", "passcode"]):
                    otp_status = "⚠️ OTP/PIN/Password Request — Detected"
                    otp_class = "signal-item-risk"
                else:
                    otp_status = "✓ OTP/PIN/Password Request — Not detected"
                    otp_class = "signal-item-positive"

                # 4. Urgency/Threat Language
                if sf.get("urgent_word_count", 0) > 0:
                    urg_status = "⚠️ Urgency/Threat Language — Detected"
                    urg_class = "signal-item-risk"
                else:
                    urg_status = "✓ Urgency/Threat Language — Not detected"
                    urg_class = "signal-item-positive"

                rcol1, rcol2 = st.columns(2)
                rcol1.markdown(f'<div class="{url_class}">{url_status}</div>', unsafe_allow_html=True)
                rcol1.markdown(f'<div class="{cred_class}">{cred_status}</div>', unsafe_allow_html=True)
                rcol2.markdown(f'<div class="{otp_class}">{otp_status}</div>', unsafe_allow_html=True)
                rcol2.markdown(f'<div class="{urg_class}">{urg_status}</div>', unsafe_allow_html=True)
        else:
            st.info("👈 Enter email details on the left and click **Analyze & Classify Email** to view security results.")

# -----------------------------------------------------------------------------
# PAGE 2: EMAIL ANALYSIS (FULLY DYNAMIC INSPECTION DASHBOARD)
# -----------------------------------------------------------------------------
elif page == "📊 Email Analysis":
    st.subheader("📊 Deep Email Feature & Structural Inspection")
    st.write("Perform detailed inspection of the 24 structural, NLP, and security features extracted for the currently analyzed email.")

    latest = st.session_state.get("latest_analysis")

    if latest is None:
        st.markdown("""
        <div style="background-color: #131f37; border: 1px dashed #334155; border-radius: 10px; padding: 32px; text-align: center; margin-top: 15px; margin-bottom: 25px;">
            <h4 style="color: #94a3b8; font-weight: 600; margin-bottom: 8px;">ℹ️ No Email Analyzed Yet</h4>
            <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 0px;">
                Please analyze an email or select a sample preset from the <b>Live Spam Checker</b> page to view detailed feature extractions and security signals here.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Option to analyze email directly on this page if desired
        with st.expander("🔍 Or Analyze an Email Directly Here"):
            direct_subj = st.text_input("Subject Line:", value="", key="direct_subj_input")
            direct_body = st.text_area("Email Body:", value="", height=120, key="direct_body_input")
            if st.button("🚀 Analyze Email Now", key="direct_analyze_btn"):
                if predictor and (direct_subj.strip() or direct_body.strip()):
                    res = predictor.predict_email(direct_subj, direct_body)
                    res["subject"] = direct_subj
                    res["body"] = direct_body
                    res["html_content"] = ""
                    res["attachment_count"] = 0
                    st.session_state["latest_analysis"] = res
                    st.rerun()
                else:
                    st.warning("Please enter subject or body content.")
    else:
        res = latest
        sf = res["structural_features"]
        label = res["label"]
        prob_pct = res["spam_probability"] * 100
        conf_level = res["confidence_level"]
        recommendation = res["recommendation"]
        subj = res.get("subject", "")
        body = res.get("body", "")

        # -------------------------------------------------------------
        # 1. DYNAMIC EMAIL CONTEXT & MODEL SUMMARY CARD
        # -------------------------------------------------------------
        label_color = "#34d399" if label == "HAM" else "#f87171"
        class_display = "NOT SPAM (HAM)" if label == "HAM" else "SPAM"

        st.markdown(f"""
        <div style="background-color: #131f37; border: 1px solid #1e293b; border-radius: 10px; padding: 20px; margin-bottom: 24px;">
            <div style="margin-bottom: 12px; border-bottom: 1px solid #1e293b; padding-bottom: 10px;">
                <span style="color: #94a3b8; font-size: 0.8rem; font-weight: 600; text-transform: uppercase;">ANALYZED EMAIL SUBJECT:</span>
                <div style="color: #f1f5f9; font-size: 1.1rem; font-weight: 700; margin-top: 2px;">{subj if subj else '(No Subject)'}</div>
            </div>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 16px;">
                <div style="background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 8px; text-align: center;">
                    <div style="color: #94a3b8; font-size: 0.75rem; font-weight: 700;">PREDICTION</div>
                    <div style="color: {label_color}; font-size: 1.3rem; font-weight: 800; margin-top: 4px;">{class_display}</div>
                </div>
                <div style="background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 8px; text-align: center;">
                    <div style="color: #94a3b8; font-size: 0.75rem; font-weight: 700;">SPAM PROBABILITY</div>
                    <div style="color: #38bdf8; font-size: 1.3rem; font-weight: 800; margin-top: 4px;">{prob_pct:.1f}%</div>
                </div>
                <div style="background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 8px; text-align: center;">
                    <div style="color: #94a3b8; font-size: 0.75rem; font-weight: 700;">MODEL CONFIDENCE</div>
                    <div style="color: #fbbf24; font-size: 1.3rem; font-weight: 800; margin-top: 4px;">{conf_level}</div>
                </div>
            </div>
            <div style="background: rgba(15, 23, 42, 0.5); border-left: 3px solid #38bdf8; border-radius: 6px; padding: 10px 14px; font-size: 0.9rem; color: #e2e8f0;">
                <b>Recommendation:</b> {recommendation}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # -------------------------------------------------------------
        # 2. DYNAMIC EXTRACTED METADATA & STRUCTURAL FEATURES (12 METRICS)
        # -------------------------------------------------------------
        st.markdown("#### 🔍 Extracted Structural & NLP Feature Vector (24 Features)")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Subject Length", f"{sf['subject_length']} chars")
        col2.metric("Body Length", f"{sf['body_length']} chars")
        col3.metric("Word Count", f"{sf['word_count']} words")
        col4.metric("URL Count", sf["url_count"])

        col5, col6, col7, col8 = st.columns(4)
        col5.metric("Exclamation Count", sf["exclamation_count"])
        col6.metric("Digit Count", sf["digit_count"])
        col7.metric("Urgency Threats", sf["urgent_word_count"])
        col8.metric("Phishing Keywords", sf["phishing_keyword_count"])

        col9, col10, col11, col12 = st.columns(4)
        col9.metric("Banking Signals", sf.get("legitimate_banking_signal_count", 0))
        col10.metric("Phishing Pressure", f"{sf.get('phishing_pressure_score', 0):.1f}")
        col11.metric("Suspicious URLs", sf["suspicious_url_count"])
        col12.metric("Promotional Words", sf["promotional_word_count"])

        st.markdown("<br>", unsafe_allow_html=True)

        # -------------------------------------------------------------
        # 3. DYNAMIC LEGITIMATE SIGNALS & RISK INDICATORS
        # -------------------------------------------------------------
        col_sig1, col_sig2 = st.columns(2)

        with col_sig1:
            st.markdown("#### ✅ Dynamic Legitimate Signals")
            if res["legitimate_signals"]:
                for leg in res["legitimate_signals"]:
                    st.markdown(f'<div class="signal-item-positive">{leg}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="signal-item-positive">✓ Standard email format</div>', unsafe_allow_html=True)

        with col_sig2:
            st.markdown("#### ⚠️ Dynamic Risk Indicators")
            if res["risk_signals"]:
                for rsk in res["risk_signals"]:
                    st.markdown(f'<div class="signal-item-risk">{rsk}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="signal-item-positive">✓ No significant risk indicators detected.</div>', unsafe_allow_html=True)

        # -------------------------------------------------------------
        # 4. DYNAMIC RISK SUMMARY CARD
        # -------------------------------------------------------------
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 📋 Comprehensive Security Risk Summary")
        
        risk_level_text = "LOW RISK" if prob_pct < 40 else ("MODERATE RISK" if prob_pct <= 60 else "HIGH RISK")
        risk_level_color = "#34d399" if prob_pct < 40 else ("#fbbf24" if prob_pct <= 60 else "#f87171")

        st.markdown(f"""
        <div style="background-color: #131f37; border: 1px solid #1e293b; border-radius: 10px; padding: 20px;">
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px;">
                <div>
                    <span style="color: #94a3b8; font-size: 0.85rem; font-weight: 600;">OVERALL ASSESSMENT:</span>
                    <div style="color: {risk_level_color}; font-size: 1.2rem; font-weight: 800; margin-top: 4px;">{risk_level_text} ({prob_pct:.1f}% Spam Prob)</div>
                </div>
                <div>
                    <span style="color: #94a3b8; font-size: 0.85rem; font-weight: 600;">FINAL CLASSIFICATION:</span>
                    <div style="color: {label_color}; font-size: 1.2rem; font-weight: 800; margin-top: 4px;">{class_display}</div>
                </div>
            </div>
            <hr style="border-color: #1e293b; margin: 14px 0;">
            <div style="font-size: 0.9rem; color: #cbd5e1;">
                <b>Primary Security Findings:</b> {recommendation}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Re-inspection expander for fine-grained debugging
        with st.expander("🛠️ Re-Inspect / Test Another Email Content directly on this page"):
            edit_subj = st.text_input("Subject Line:", value=subj, key="edit_subj_input")
            edit_body = st.text_area("Email Body:", value=body, height=120, key="edit_body_input")
            if st.button("🔄 Update Analysis Result", key="update_analysis_btn"):
                if predictor and (edit_subj.strip() or edit_body.strip()):
                    new_res = predictor.predict_email(edit_subj, edit_body)
                    new_res["subject"] = edit_subj
                    new_res["body"] = edit_body
                    new_res["html_content"] = ""
                    new_res["attachment_count"] = 0
                    st.session_state["latest_analysis"] = new_res
                    st.rerun()

# -----------------------------------------------------------------------------
# PAGE 3: MODEL PERFORMANCE (TECHNICAL INTERVIEW / DEMO VIEW)
# -----------------------------------------------------------------------------
elif page == "📈 Model Performance":
    st.subheader("📈 Empirical Model Performance & Benchmark Comparison")
    st.write("Comprehensive metrics evaluated on the isolated 15% test split (1,128 emails) and hard-negative banking evaluation suite.")

    metrics_path = root_dir / "models" / "evaluation_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            eval_data = json.load(f)

        test_m = eval_data.get("test_metrics", {})
        champion = eval_data.get("champion_model", "Calibrated Classifier")
        thresh = eval_data.get("optimal_threshold", 0.60)

        # Overview Metric Cards
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        mcol1.metric("Champion Model", "Linear SVM / LR")
        mcol2.metric("Test Accuracy", f"{test_m.get('accuracy', 0.9770)*100:.2f}%")
        mcol3.metric("Legitimate Recall (Ham)", f"{test_m.get('legitimate_recall', 0.9952)*100:.2f}%")
        mcol4.metric("False Positive Rate", f"{test_m.get('false_positive_rate', 0.0048)*100:.2f}%")

        mcol5, mcol6, mcol7, mcol8 = st.columns(4)
        mcol5.metric("Spam Precision", f"{test_m.get('precision', 0.9853)*100:.2f}%")
        mcol6.metric("Spam Recall", f"{test_m.get('recall', 0.9241)*100:.2f}%")
        mcol7.metric("F1-Score", f"{test_m.get('f1', 0.9537)*100:.2f}%")
        mcol8.metric("Optimal Threshold", f"{thresh:.2f}")

        st.markdown("<br>", unsafe_allow_html=True)

        # Multi-Classifier Benchmark Comparison Table
        comp_data = eval_data.get("comparison_results", {})
        if comp_data:
            st.markdown("#### 🏆 Multi-Classifier Benchmark Comparison Table")
            comp_df = pd.DataFrame(comp_data).T
            disp_cols = ["accuracy", "precision", "recall", "f1", "legitimate_recall", "false_positive_rate", "false_positives", "false_negatives", "optimal_threshold"]
            existing_cols = [c for c in disp_cols if c in comp_df.columns]
            comp_df_disp = comp_df[existing_cols].copy()
            comp_df_disp.columns = [c.replace("_", " ").title() for c in existing_cols]

            st.dataframe(comp_df_disp.style.highlight_max(axis=0, color="#1e3a8a"), use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c_left, c_right = st.columns(2)

        with c_left:
            # Confusion Matrix Visualization
            st.markdown("#### 🔲 Isolated Test Set Confusion Matrix")
            cm = test_m.get("confusion_matrix", [[834, 4], [22, 268]])
            fig, ax = plt.subplots(figsize=(6, 4.5))
            fig.patch.set_facecolor('#0f172a')
            ax.set_facecolor('#0f172a')

            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred HAM", "Pred SPAM"],
                yticklabels=["Actual HAM", "Actual SPAM"],
                ax=ax, cbar=False, annot_kws={"size": 14, "weight": "bold"}
            )
            ax.tick_params(colors='white', labelsize=11)
            plt.title("Confusion Matrix (1,128 Test Emails)", color='white', fontsize=12, fontweight='bold', pad=12)
            st.pyplot(fig)

        with c_right:
            # Hard-Negative Banking Evaluation
            banking_eval = eval_data.get("banking_hard_negative_evaluation", {})
            if banking_eval:
                st.markdown("#### 🏦 Hard-Negative Banking Evaluation")
                st.markdown(f"""
                <div style="background-color: #131f37; border: 1px solid #10b981; border-radius: 10px; padding: 16px; margin-bottom: 12px;">
                    <div><b>Accuracy:</b> <span style="color: #34d399; font-weight: 700;">{banking_eval.get('accuracy', 1.0)*100:.1f}% ({banking_eval.get('correct', 15)}/{banking_eval.get('total', 15)})</span></div>
                    <div><b>Banking HAM Recall:</b> <span style="color: #34d399; font-weight: 700;">{banking_eval.get('ham_recall', 1.0)*100:.1f}%</span></div>
                    <div><b>Phishing SPAM Recall:</b> <span style="color: #34d399; font-weight: 700;">{banking_eval.get('spam_recall', 1.0)*100:.1f}%</span></div>
                </div>
                """, unsafe_allow_html=True)

                details = banking_eval.get("details", [])
                if details:
                    details_df = pd.DataFrame(details)
                    st.dataframe(details_df, use_container_width=True, height=220)

# -----------------------------------------------------------------------------
# PAGE 4: PROJECT & METHODOLOGY
# -----------------------------------------------------------------------------
elif page == "ℹ️ Project & Methodology":
    st.subheader("ℹ️ End-to-End System Pipeline & Methodology")
    st.write("Detailed architectural breakdown of the Sentence-BERT semantic embedding engine and financial hard-negative calibration pipeline.")

    # Flowchart Diagram
    st.markdown("""
    <div style="background-color: #131f37; border: 1px solid #1e293b; border-radius: 12px; padding: 24px; margin-bottom: 24px; text-align: center;">
        <div style="display: flex; justify-content: space-around; align-items: center; flex-wrap: wrap; gap: 12px;">
            <div style="background: #0f172a; border: 1px solid #38bdf8; border-radius: 8px; padding: 12px 18px;">📧 Email Input</div>
            <div style="color: #38bdf8; font-size: 1.2rem;">➔</div>
            <div style="background: #0f172a; border: 1px solid #38bdf8; border-radius: 8px; padding: 12px 18px;">🧹 Text Preprocessing</div>
            <div style="color: #38bdf8; font-size: 1.2rem;">➔</div>
            <div style="background: #0f172a; border: 1px solid #818cf8; border-radius: 8px; padding: 12px 18px;">🧠 Sentence-BERT (384-dim)</div>
            <div style="color: #818cf8; font-size: 1.2rem;">➔</div>
            <div style="background: #0f172a; border: 1px solid #818cf8; border-radius: 8px; padding: 12px 18px;">📊 24 Metadata Features</div>
        </div>
        <div style="color: #818cf8; font-size: 1.4rem; margin: 12px 0;">⬇️ (408-Dimensional Hybrid Vector Fusion)</div>
        <div style="display: flex; justify-content: space-around; align-items: center; flex-wrap: wrap; gap: 12px;">
            <div style="background: #0f172a; border: 1px solid #34d399; border-radius: 8px; padding: 12px 18px;">⚖️ Calibrated Classifier</div>
            <div style="color: #34d399; font-size: 1.2rem;">➔</div>
            <div style="background: #0f172a; border: 1px solid #34d399; border-radius: 8px; padding: 12px 18px;">🎯 Validation Threshold Optimization</div>
            <div style="color: #34d399; font-size: 1.2rem;">➔</div>
            <div style="background: #0f172a; border: 1px solid #34d399; border-radius: 8px; padding: 12px 18px;">🛡️ Final HAM / SPAM Output</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### 🔬 Technical Component Details
    
    1. **Sentence-BERT Semantic Embeddings**:
       - Uses `all-MiniLM-L6-v2` transformer model to convert combined subject and body text into a dense 384-dimensional semantic embedding.
       - Captures high-level contextual intent without relying on superficial keyword matching.

    2. **24 Engineered Metadata & Security Features**:
       - Extracts 24 structural and domain signals, including `legitimate_banking_signal_count` (35+ transaction notice patterns) and `phishing_pressure_score` (credential threats, urgency, suspicious IP links).

    3. **Hybrid Feature Vector Fusion**:
       - Metadata features are scaled by `META_WEIGHT = 0.5` and concatenated with the 384-dim SBERT embeddings into a 408-dimensional hybrid feature vector.

    4. **Probability Calibration & Threshold Grid Search**:
       - Classifiers are enclosed in `CalibratedClassifierCV(method='sigmoid')` for true probability calibration.
       - Decision threshold is optimized on the validation set using a 3× False Positive Rate penalty to maximize recall on legitimate emails.

    5. **Hard-Negative Financial Augmentation**:
       - Augmented with realistic banking notifications and phishing scams to eliminate false positives on legitimate financial transaction alerts.
    """)
