from django.shortcuts import render
import joblib
model=joblib.load("analyzer/sentiment_model.pkl")
vectorizer=joblib.load("analyzer/vectorizer.pkl")
def home(request):
    result=None
    if request.method=="POST":
        
        review=request.POST["review"]
    
        review_vector=vectorizer.transform([review])
        prediction=model.predict(review_vector)
        result=prediction[0]
    return render(request,"home.html",{"result":result})
# Create your views here.
