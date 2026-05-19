from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
cv = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    message = request.form["message"]

    data = [message]
    vect = cv.transform(data).toarray()

    prediction = model.predict(vect)

    result = "Spam Email" if prediction[0] == 1 else "Not Spam"

    return render_template(
        "index.html",
        prediction_text=f"Result: {result}"
    )

if __name__ == "__main__":
    app.run(debug=True)