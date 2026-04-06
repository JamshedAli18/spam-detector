# ============================================================
# app.py — Spam Email Detector Streamlit App
# ============================================================

import streamlit as st
import joblib
import re
import string
import nltk
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from wordcloud import WordCloud

# Download NLTK data (runs once)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)
nltk.download('punkt',     quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Detector",
    page_icon="🛡️",
    layout="wide"
)

# ── Load Model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    pipeline   = joblib.load('spam_model.pkl')
    model_name = joblib.load('best_model_name.pkl')
    return pipeline, model_name

pipeline, model_name = load_model()

# ── Preprocessing (same as Colab) ─────────────────────────────
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\b\d{10,}\b', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens
              if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

# ── Predict Helper ────────────────────────────────────────────
def predict(message):
    cleaned  = preprocess_text(message)
    pred     = pipeline.predict([cleaned])[0]
    proba    = pipeline.predict_proba([cleaned])[0]
    spam_pct = proba[1] * 100
    ham_pct  = proba[0] * 100
    return pred, spam_pct, ham_pct, cleaned

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
.result-spam {
    background: #ff000015;
    border-left: 6px solid #e24b4a;
    padding: 20px 24px;
    border-radius: 10px;
    margin: 12px 0;
}
.result-ham {
    background: #00e40015;
    border-left: 6px solid #1D9E75;
    padding: 20px 24px;
    border-radius: 10px;
    margin: 12px 0;
}
.result-title {
    font-size: 28px;
    font-weight: 600;
    margin: 0 0 4px 0;
}
.result-sub {
    font-size: 14px;
    margin: 0;
    opacity: 0.8;
}
.stat-box {
    background: var(--color-background-secondary);
    border: 0.5px solid var(--color-border-tertiary);
    border-radius: 10px;
    padding: 16px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────
st.title("🛡️ Spam Email & SMS Detector")
st.markdown("Paste any email or SMS message to instantly detect if it's spam or legitimate.")

# Model info bar
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model",    model_name)
c2.metric("Accuracy", "97.58%")
c3.metric("ROC-AUC",  "0.9833")
c4.metric("Dataset",  "SMS Spam Collection")

st.divider()

# ── Main Layout ───────────────────────────────────────────────
left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.subheader("📨 Enter Message")

    # Quick example buttons
    st.markdown("**Try an example:**")
    ex1, ex2, ex3, ex4 = st.columns(4)

    example_spam1 = "Congratulations! You've WON a FREE iPhone X. Click here NOW to claim your prize before it expires!"
    example_spam2 = "URGENT: Your account will be suspended. Verify your details immediately at http://secure-login.xyz"
    example_ham1  = "Hey, are you free this Saturday? We're having a small get-together at my place around 7pm."
    example_ham2  = "Please find attached the meeting notes from today's call. Let me know if you have any questions."

    if ex1.button("🚨 Spam 1", use_container_width=True):
        st.session_state['msg_input'] = example_spam1
    if ex2.button("🚨 Spam 2", use_container_width=True):
        st.session_state['msg_input'] = example_spam2
    if ex3.button("✅ Ham 1",  use_container_width=True):
        st.session_state['msg_input'] = example_ham1
    if ex4.button("✅ Ham 2",  use_container_width=True):
        st.session_state['msg_input'] = example_ham2

    # Text input area
    default_text = st.session_state.get('msg_input', '')
    message = st.text_area(
        label="Message",
        value=default_text,
        height=180,
        placeholder="Paste your email or SMS message here...",
        label_visibility="collapsed"
    )

    # Character and word count
    if message:
        wc1, wc2 = st.columns(2)
        wc1.caption(f"Characters: {len(message)}")
        wc2.caption(f"Words: {len(message.split())}")

    detect_btn = st.button("🔍 Detect Spam", type="primary",
                           use_container_width=True, disabled=not message.strip())

with right:
    st.subheader("📊 Result")

    if detect_btn and message.strip():

        pred, spam_pct, ham_pct, cleaned = predict(message)

        # ── Result Card ───────────────────────────────────────
        if pred == 1:
            st.markdown(f"""
            <div class="result-spam">
                <p class="result-title" style="color:#e24b4a;">🚨 SPAM DETECTED</p>
                <p class="result-sub" style="color:#e24b4a;">
                    This message is likely spam with {spam_pct:.1f}% confidence.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-ham">
                <p class="result-title" style="color:#1D9E75;">✅ LEGITIMATE (HAM)</p>
                <p class="result-sub" style="color:#1D9E75;">
                    This message appears genuine with {ham_pct:.1f}% confidence.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # ── Confidence Bars ───────────────────────────────────
        st.markdown("**Confidence Breakdown**")

        # Ham bar
        st.markdown(f"✅ Ham &nbsp; `{ham_pct:.1f}%`")
        st.progress(ham_pct / 100)

        # Spam bar
        st.markdown(f"🚨 Spam `{spam_pct:.1f}%`")
        st.progress(spam_pct / 100)

        # ── Pie Chart ─────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        colors  = ['#1D9E75', '#e24b4a']
        sizes   = [ham_pct, spam_pct]
        explode = (0.05, 0.05)
        wedges, texts, autotexts = ax.pie(
            sizes, labels=['Ham', 'Spam'],
            colors=colors, autopct='%1.1f%%',
            startangle=90, explode=explode,
            textprops={'fontsize': 12}
        )
        for at in autotexts:
            at.set_color('white')
            at.set_fontweight('bold')
        ax.set_title('Prediction Confidence', fontsize=13, pad=10)
        fig.patch.set_alpha(0)
        st.pyplot(fig, use_container_width=True)

    else:
        st.info("Enter a message on the left and click **Detect Spam** to see results here.")

# ── Divider ───────────────────────────────────────────────────
st.divider()

# ── Batch Detection ───────────────────────────────────────────
st.subheader("📋 Batch Detection — Check Multiple Messages")
st.markdown("Paste one message per line to classify them all at once.")

batch_input = st.text_area(
    "Batch Messages (one per line)",
    height=150,
    placeholder="Message 1\nMessage 2\nMessage 3..."
)

if st.button("🔍 Run Batch Detection", disabled=not batch_input.strip()):
    lines = [l.strip() for l in batch_input.strip().split('\n') if l.strip()]

    batch_results = []
    for line in lines:
        p, sp, hp, _ = predict(line)
        batch_results.append({
            'Message':    line[:60] + ('...' if len(line) > 60 else ''),
            'Prediction': '🚨 Spam' if p == 1 else '✅ Ham',
            'Spam %':     f"{sp:.1f}%",
            'Ham %':      f"{hp:.1f}%",
        })

    result_df = pd.DataFrame(batch_results)
    st.dataframe(result_df, use_container_width=True, hide_index=True)

    # Summary
    total = len(batch_results)
    spam_count = sum(1 for r in batch_results if 'Spam' in r['Prediction'])
    ham_count  = total - spam_count

    b1, b2, b3 = st.columns(3)
    b1.metric("Total Messages", total)
    b2.metric("Spam Detected",  spam_count)
    b3.metric("Ham (Legit)",    ham_count)

# ── How It Works ──────────────────────────────────────────────
st.divider()
st.subheader("⚙️ How It Works")

h1, h2, h3, h4 = st.columns(4)
with h1:
    st.markdown("**1. Clean Text**")
    st.caption("Remove URLs, punctuation, stopwords. Lemmatize remaining words.")
with h2:
    st.markdown("**2. TF-IDF Vectorize**")
    st.caption("Convert cleaned text into numeric feature vectors using bigrams.")
with h3:
    st.markdown("**3. Classify**")
    st.caption("Random Forest model predicts spam probability on the feature vector.")
with h4:
    st.markdown("**4. Result**")
    st.caption("Confidence scores for spam vs ham displayed with visual breakdown.")

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.caption("Built with Scikit-learn & Streamlit · Dataset: SMS Spam Collection (UCI / Kaggle) · Model: Random Forest · Accuracy: 97.58%")