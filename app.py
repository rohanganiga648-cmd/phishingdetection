# app.py

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["features"]
    prediction = model.predict([data])[0]
    prob = model.predict_proba([data])[0][1]

    return jsonify({
        "result": int(prediction),
        "confidence": round(prob * 100, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)