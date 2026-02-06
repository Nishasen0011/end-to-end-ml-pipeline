
from flask import Flask, request, jsonify
import pickle, logging, os
from pathlib import Path

# Ensure logs directory exists before configuring logging
logs_dir = Path("logs")
logs_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=str(logs_dir / "app.log"), level=logging.INFO)

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return "Service running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["input"]
    pred = model.predict([data])[0]
    logging.info(f"Prediction: {pred}")
    return jsonify({"prediction": float(pred)})

if __name__ == "__main__":
    app.run()
