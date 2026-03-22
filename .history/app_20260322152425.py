from flask import Flask, request, jsonify
import pickle
import numpy as np
from scipy.sparse import hstack

app = Flask(__name__)

# 📂 Load models from notebooks folder
clf = pickle.load(open("notebooks/clf.pkl", "rb"))
reg = pickle.load(open("notebooks/reg.pkl", "rb"))
tfidf = pickle.load(open("notebooks/tfidf.pkl", "rb"))

# Optional: load scaler if used
try:
    scaler = pickle.load(open("notebooks/scaler.pkl", "rb"))
    USE_SCALER = True
except:
    USE_SCALER = False

# 🔹 Preprocess text
def preprocess(text):
    return text.lower()

# 🔹 Decision Engine
def decide_action(state, intensity, stress, energy, time_of_day):
    if state == "focused" and energy >= 6:
        return "deep_work", "now"
    if state in ["anxious", "overwhelmed"]:
        return "box_breathing", "now"
    if state == "restless":
        return "movement", "within_15_min"
    if state == "calm":
        return "light_planning", "later_today"
    return "rest", "tonight"

# 🔹 Message Generator
def generate_message(state, intensity):
    if state == "anxious":
        return "You seem overwhelmed. Try a short breathing exercise."
    elif state == "restless":
        return "Your mind seems unsettled. A short walk or journaling may help."
    elif state == "focused":
        return "You're in a great state. Start deep work now!"
    elif state == "calm":
        return "You seem balanced. Good time for light planning."
    elif state == "overwhelmed":
        return "Things feel heavy. Slow down and ground yourself."
    else:
        return "Take a pause and choose a gentle next step."

# 🔹 API Endpoint
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Inputs
    text = preprocess(data.get("journal_text", ""))

    # Metadata (default values if not provided)
    stress = data.get("stress_level", 5)
    energy = data.get("energy_level", 5)
    sleep = data.get("sleep_hours", 6)
    time_of_day = data.get("time_of_day", "afternoon")

    # Transform text
    text_vec = tfidf.transform([text])

    # Metadata array (match your training order!)
    meta = np.array([[sleep, energy, stress]])

    # Scale if used
    if USE_SCALER:
        meta = scaler.transform(meta)

    # Combine
    input_vec = hstack([text_vec, meta])

    # Predictions
    state = clf.predict(input_vec)[0]
    intensity = int(np.clip(reg.predict(input_vec)[0], 1, 5))

    # Confidence
    probs = clf.predict_proba(input_vec)
    confidence = float(np.max(probs))

    uncertain_flag = 1 if confidence < 0.6 else 0

    # Decision
    what_to_do, when_to_do = decide_action(
        state, intensity, stress, energy, time_of_day
    )

    # Message
    message = generate_message(state, intensity)

    return jsonify({
        "predicted_state": state,
        "predicted_intensity": intensity,
        "confidence": confidence,
        "uncertain_flag": uncertain_flag,
        "what_to_do": what_to_do,
        "when_to_do": when_to_do,
        "message": message
    })


# 🔹 Run server
if __name__ == "__main__":
    app.run(debug=True)