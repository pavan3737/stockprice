from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import tensorflow as tf
from datetime import datetime, timedelta

app = Flask(__name__)

# Load the trained LSTM model
model = tf.keras.models.load_model("lstm_stock_model.h5")

# Load the scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Time step used during training
TIME_STEP = 60

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form
        open_price = float(request.form.get("open"))
        high = float(request.form.get("high"))
        low = float(request.form.get("low"))
        close = float(request.form.get("close"))
        volume = float(request.form.get("volume"))
        adj_close = float(request.form.get("adj_close"))

        # In your training, you only used 'close', 
        # so here we'll focus on close (ignore other features for now)
        last_close = close  

        # Prepare last 60 days dummy (for real use you should store history)
        last_60_days = np.array([last_close] * TIME_STEP).reshape(-1, 1)

        # Scale the data
        scaled_input = scaler.transform(last_60_days)

        # Reshape to (1, time_step, 1)
        X_next = np.array([scaled_input.reshape(TIME_STEP, 1)])

        # Predict
        predicted_price = model.predict(X_next)
        predicted_price = scaler.inverse_transform(predicted_price)

        # Generate a confidence score (placeholder - you could implement a real confidence calculation)
        confidence = min(95, max(75, np.random.normal(85, 5)))

        return jsonify({
            "predicted_next_day_close": float(predicted_price[0][0]),
            "confidence": round(confidence, 1)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)