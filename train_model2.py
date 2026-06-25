import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
df=pd.read_csv("dataset2.csv",on_bad_lines='skip')
df=df.dropna()
print(df.head())
print(df.columns)
x=df["message"]
y=df["label"]
vectorizer=TfidfVectorizer()
x_vectorized=vectorizer.fit_transform(x)
model=LogisticRegression()
model.fit(x_vectorized,y)
joblib.dump(model,"spam_model.pkl")
joblib.dump(vectorizer,"vectorizer.pkl")
print("trained")


