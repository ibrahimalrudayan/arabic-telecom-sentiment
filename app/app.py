import re
import time
from pathlib import Path

import joblib
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "IbrahimAlrudayan/arabert-telecom-sentiment"
APP_DIR = Path(__file__).parent

st.set_page_config(page_title="Arabic Telecom Sentiment", page_icon="📱", layout="centered")
st.markdown("<style>textarea {direction: rtl; font-size: 1.1rem;}</style>", unsafe_allow_html=True)


# ---------- Load the two models once (cached between visitors) ----------
@st.cache_resource
def load_models():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bert = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    bert.eval()
    tfidf = joblib.load(APP_DIR / "tfidf_model.joblib")
    return tokenizer, bert, tfidf


# ---------- Cleaning: must be EXACTLY the same as in training ----------
def clean_tweet(text):
    """Phase 2 cleaning, used by the TF-IDF model."""
    text = str(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\bRT\b", "", text)
    text = text.replace("#", " ").replace("_", " ")
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    text = re.sub(r"[إأآ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    text = re.sub(r"(\D)\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def light_clean(text):
    """Phase 6 cleaning, used by AraBERT (no letter normalization)."""
    text = str(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\bRT\b", "", text)
    text = text.replace("#", " ").replace("_", " ")
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    text = re.sub(r"(\D)\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------- Prediction ----------
def predict(text, tokenizer, bert, tfidf):
    start = time.time()
    p_neg_tfidf = float(tfidf.predict_proba([clean_tweet(text)])[0][1])
    tfidf_ms = (time.time() - start) * 1000

    start = time.time()
    enc = tokenizer(light_clean(text), return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        p_neg_bert = float(torch.softmax(bert(**enc).logits, dim=1)[0][1])
    bert_ms = (time.time() - start) * 1000

    return (p_neg_tfidf, tfidf_ms), (p_neg_bert, bert_ms)


def show_result(column, title, p_neg, ms):
    with column:
        st.markdown(f"**{title}**")
        if p_neg >= 0.5:
            st.error(f"Negative 😠  ({p_neg:.0%})")
        else:
            st.success(f"Positive 😊  ({1 - p_neg:.0%})")
        st.progress(p_neg, text=f"Negative probability: {p_neg:.0%}")
        st.caption(f"⏱️ {ms:.1f} ms")


# ---------- Interface ----------
EXAMPLES = [
    "شكرا موبايلي بعد 11يوم وصلو لي الصيانه",
    "هات الي يجي منك ماعليك راضين 😂",
    "الخدمة زينة والنت سريع",
    "زين ما تردون علي من يومين",
    "النت عندي فاصل من الصبح وكل ما اتصل محد يرد",
    "شكرا stc على سرعة الاستجابة وحل المشكلة 👍",
]

st.title("📱 Arabic Sentiment Analysis")
st.markdown(
    "Saudi telecom customer tweets (**stc, Mobily, Zain**). "
    "Compare a simple **TF-IDF + Logistic Regression** model (1 MB) "
    "with a fine-tuned **AraBERT** model (543 MB)."
)
st.info("The models only know **Positive** and **Negative** (the training data had no Neutral class).")

with st.spinner("Loading models (first visit can take a minute)..."):
    tokenizer, bert, tfidf = load_models()

example = st.selectbox("Try an example, or write your own below:", ["✍️ Write my own"] + EXAMPLES)
default_text = "" if example.startswith("✍️") else example
text = st.text_area("Tweet", value=default_text, height=100, placeholder="اكتب تغريدة هنا...")

if st.button("Analyze", type="primary"):
    if not text.strip():
        st.warning("اكتب تغريدة أول")
    else:
        (p_tfidf, ms_tfidf), (p_bert, ms_bert) = predict(text, tokenizer, bert, tfidf)
        col1, col2 = st.columns(2)
        show_result(col1, "TF-IDF + Logistic Regression", p_tfidf, ms_tfidf)
        show_result(col2, "AraBERT (fine-tuned)", p_bert, ms_bert)

st.divider()
st.subheader("Results on the test set (1,373 tweets)")
st.markdown(
    """
| | Macro-F1 | Size | Speed (CPU) |
|---|---|---|---|
| Baseline (always "Negative") | 0.47 | - | - |
| TF-IDF + Logistic Regression | 0.87 | 1.2 MB | < 1 ms |
| **AraBERT** | **0.93** | 543 MB | ~250 ms |

AraBERT misses **48% fewer complaints** than TF-IDF, and handles sarcasm and context
(e.g. `زين` as the company vs. `زين` meaning "good").

Data: [AraCust](https://www.kaggle.com/datasets/alhanouf6051/aracust) (Almuqren & Cristea, 2021) ·
Model: [arabert-telecom-sentiment](https://huggingface.co/IbrahimAlrudayan/arabert-telecom-sentiment) ·
Code: [GitHub](https://github.com/ibrahimalrudayan/arabic-telecom-sentiment)
"""
)
