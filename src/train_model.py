import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn import metrics
import joblib
import os

df = pd.read_csv("data/dataset.csv")
df["label_num"] = df["label"].map({"real": 0, "fake": 1})

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label_num"], test_size=0.2, random_state=42, stratify=df["label_num"]
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_df=0.9, min_df=1)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
print(metrics.classification_report(y_test, y_pred))

os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, "models/fake_news_pipeline.joblib")
print("✅ Модель сохранена в models/fake_news_pipeline.joblib")
