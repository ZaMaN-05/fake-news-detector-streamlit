import streamlit as st
import joblib
import re
from datetime import datetime
import pandas as pd

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)

# ----------------------------
# Load model + vectorizer
# ----------------------------
@st.cache_resource
def load_assets():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_assets()

# ----------------------------
# Helpers
# ----------------------------
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

SUSPICIOUS_WORDS = [
    "shocking", "breaking", "unbelievable", "secret", "miracle",
    "guaranteed", "exposed", "truth", "click", "viral",
    "urgent", "warning", "scam", "hoax", "must", "share"
]

def suspicious_keywords_found(text: str):
    t = text.lower()
    found = [w for w in SUSPICIOUS_WORDS if w in t]
    return found

def credibility_score(text: str):
    # Simple rule-based scoring (0-100)
    score = 100
    if text.count("!") >= 3:
        score -= 15
    if sum(1 for c in text if c.isupper()) > 20:
        score -= 10
    if any(word in text.lower() for word in SUSPICIOUS_WORDS):
        score -= 15
    if len(text.split()) < 20:
        score -= 10
    if "http" not in text.lower() and "www" not in text.lower():
        score -= 5
    return max(0, min(100, score))

def summarize_text(text: str, max_sentences=3):
    # Simple summary: take first few sentences (works offline, no API)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    summary = " ".join(sentences[:max_sentences])
    return summary if summary else text[:200]

def predict_news(user_text: str):
    cleaned = clean_text(user_text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]

    # Kaggle dataset training: label mapping -> 0=FAKE, 1=REAL
    confidence_fake = proba[0] * 100
    confidence_real = proba[1] * 100

    if pred == 1:
        return "REAL", confidence_real
    else:
        return "FAKE", confidence_fake


# ----------------------------
# Sidebar controls
# ----------------------------
st.sidebar.title("📰 Fake News Detector")
st.sidebar.write("Detect whether a news article is **Fake** or **Real** using ML + NLP.")

threshold = st.sidebar.slider("Confidence Threshold (%)", 50, 90, 60)
show_summary = st.sidebar.toggle("Show Summary", value=True)
show_highlight = st.sidebar.toggle("Highlight Suspicious Words", value=True)

if "history" not in st.session_state:
    st.session_state.history = []

if st.sidebar.button("🧹 Clear History"):
    st.session_state.history = []
    st.sidebar.success("History cleared!")

# ----------------------------
# Tabs
# ----------------------------
tab1, tab2, tab3, tab4 = st.tabs(["📰 Detect News", "📊 Model Info", "🕒 History", "ℹ️ About + Tips"])

# ----------------------------
# Tab 1: Detect News
# ----------------------------
with tab1:
    st.title("📰 Fake News Detector for Students")
    st.caption("Paste any news article text and check credibility instantly.")

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("📌 Input News Text")
        user_input = st.text_area(
            "Paste news headline/article here:",
            height=250,
            placeholder="Example: Breaking news! Scientists discovered..."
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            if st.button("Load Fake Example"):
                st.session_state["prefill"] = "BREAKING!!! This miracle cure will change your life forever!!! Share with everyone!!!"
                st.rerun()

        with c2:
            if st.button("Load Real Example"):
                st.session_state["prefill"] = "NASA announced new findings from its space mission after analyzing telescope data."
                st.rerun()

        with c3:
            analyze = st.button("🔍 Analyze", type="primary")

        # Prefill support
        if "prefill" in st.session_state and user_input.strip() == "":
            user_input = st.session_state["prefill"]

    with col2:
        st.subheader("✅ Result")

        if analyze:
            if not user_input.strip():
                st.warning("Please paste some news text first.")
            else:
                label, confidence = predict_news(user_input)

                st.metric("Prediction", label)
                st.metric("Confidence", f"{confidence:.2f}%")
                st.progress(min(1.0, confidence / 100))

                # Threshold check
                if confidence < threshold:
                    st.warning(f"Confidence is below threshold ({threshold}%). Result may be uncertain.")

                # Suspicious keywords
                found = suspicious_keywords_found(user_input)
                score = credibility_score(user_input)

                st.write(f"🧾 Credibility Score: **{score}/100**")

                if show_highlight:
                    if found:
                        st.error("⚠️ Suspicious keywords found:")
                        st.write(", ".join(found))
                    else:
                        st.success("No suspicious keywords detected.")

                # Summary
                if show_summary:
                    with st.expander("📌 Summary"):
                        st.write(summarize_text(user_input, max_sentences=3))

                with st.expander("✅ How to verify this news?"):
                    st.write("✔ Check the official source website")
                    st.write("✔ Cross-check with 2–3 trusted news sites")
                    st.write("✔ Look for author name and date")
                    st.write("✔ Avoid forwarding without verifying")

                # Save to history
                st.session_state.history.append({
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "text": user_input[:120] + ("..." if len(user_input) > 120 else ""),
                    "prediction": label,
                    "confidence": round(confidence, 2),
                    "credibility_score": score
                })

# ----------------------------
# Tab 2: Model Info
# ----------------------------
with tab2:
    st.title("📊 Model Info")
    st.write("This project uses:")
    st.write("- **TF-IDF Vectorizer** for converting text into numerical features")
    st.write("- **Logistic Regression** for classification")
    st.write("- Trained on Kaggle Fake News dataset (Fake.csv + True.csv)")
    st.write("- Works on CPU (fast + deployable)")

    st.info("If you want, I can also add Confusion Matrix + Accuracy inside this tab.")

# ----------------------------
# Tab 3: History
# ----------------------------
with tab3:
    st.title("🕒 Prediction History")

    if len(st.session_state.history) == 0:
        st.warning("No history yet. Analyze some news first!")
    else:
        df_hist = pd.DataFrame(st.session_state.history)
        st.dataframe(df_hist, use_container_width=True)

        csv = df_hist.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download History as CSV",
            data=csv,
            file_name="fake_news_history.csv",
            mime="text/csv"
        )

# ----------------------------
# Tab 4: About + Tips
# ----------------------------
with tab4:
    st.title("ℹ️ About + Tips")
    st.write("### Why Fake News spreads fast?")
    st.write("- Emotional headlines")
    st.write("- Viral social media shares")
    st.write("- Lack of verification")

    st.write("### Limitations")
    st.write("- ML models can be wrong for short or unclear text")
    st.write("- Always verify from trusted sources")

    st.write("### Future Scope")
    st.write("- Add URL-based credibility check")
    st.write("- Use Transformer models (BERT)")
    st.write("- Multilingual support (Hindi/Bengali)")
