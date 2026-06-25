import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
data=pd.read_csv("dataset.csv")
x=data["text"]
y=data["sentiment"]
vectorizer=TfidfVectorizer()
x_vectorized=vectorizer.fit_transform(x)
model=LogisticRegression()
model.fit(x_vectorized,y)
joblib.dump(model,"sentiment_model.pkl")
joblib.dump(vectorizer,"vectorizer.pkl")
