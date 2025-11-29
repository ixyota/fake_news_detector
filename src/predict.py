import joblib
import pandas as pd

pipeline = joblib.load("models/fake_news_pipeline.joblib")

texts = [
    "Учёные подтвердили эффективность новой вакцины против гриппа.",
    "Нажмите сюда, чтобы получить бесплатный айфон!"
]

preds = pipeline.predict(texts)
results = pd.DataFrame({
    "text": texts,
    "prediction": ["FAKE" if p == 1 else "REAL" for p in preds]
})
print(results)
