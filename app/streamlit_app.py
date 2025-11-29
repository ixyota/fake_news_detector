import streamlit as st
import joblib

st.title("📰 Fake News Detector")
st.write("Введите новость, чтобы проверить её достоверность.")

model = joblib.load("models/fake_news_pipeline.joblib")

text = st.text_area("Введите текст новости:")
if st.button("Проверить"):
    if text.strip():
        pred = model.predict([text])[0]
        label = "🟢 REAL" if pred == 0 else "🔴 FAKE"
        st.subheader(f"Результат: {label}")
    else:
        st.warning("Введите текст для проверки.")
