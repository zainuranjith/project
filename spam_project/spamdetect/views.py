from django.shortcuts import render
import joblib
model=joblib.load("spamdetect/spam_model.pkl")
vectorizer=joblib.load("spamdetect/vectorizer.pkl")
def home(request):
    result=None
    if request.method=="POST":
        review=request.POST["review"]
        review_vector=vectorizer.transform([review])
        prediction=model.predict(review_vector)
        print(prediction)
        result=prediction[0]



    return render(request,"home.html",{"result":result})


# Create your views here.
