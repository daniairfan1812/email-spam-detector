import streamlit as st
import pickle

# ---------- Page Config ----------
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="centered"
)

# ---------- Load Model & Vectorizer ----------
@st.cache_resource
def load_model():
    with open("spam_classifier.pkl", "rb") as f:
        model = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    return model, tfidf

model, tfidf = load_model()

# ---------- UI ----------
st.title("📧 Email / SMS Spam Detector")
st.write("Enter a message below and the model will predict whether it's **Spam** or **Ham** (not spam).")

message = st.text_area(
    "Message",
    height=150,
    placeholder="Type or paste an email/SMS message here..."
)

col1, col2 = st.columns([1, 1])
with col1:
    predict_btn = st.button("🔍 Check Message", use_container_width=True)
with col2:
    clear_btn = st.button("🗑️ Clear", use_container_width=True)

if clear_btn:
    st.rerun()

if predict_btn:
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        vectorized = tfidf.transform([message])
        prediction = model.predict(vectorized)[0]

        # Try to get confidence score if the model supports it
        confidence = None
        try:
            proba = model.predict_proba(vectorized)[0]
            confidence = max(proba) * 100
        except AttributeError:
            try:
                score = model.decision_function(vectorized)
                confidence = None  # decision_function doesn't map directly to %
            except AttributeError:
                pass

        st.divider()

        if prediction == 1:
            st.error("🚨 **This message is SPAM**")
        else:
            st.success("✅ **This message is HAM (not spam)**")

        if confidence is not None:
            st.metric("Model Confidence", f"{confidence:.1f}%")

st.divider()
st.caption("Model: Trained with TF-IDF vectorization + best-performing classifier selected via RandomizedSearchCV.")
