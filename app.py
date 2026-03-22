from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
from scipy.sparse import hstack
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# 📂 Load models
clf = pickle.load(open("notebooks/clf.pkl", "rb"))
reg = pickle.load(open("notebooks/reg.pkl", "rb"))
tfidf = pickle.load(open("notebooks/tfidf.pkl", "rb"))

try:
    scaler = pickle.load(open("notebooks/scaler.pkl", "rb"))
    USE_SCALER = True
except:
    USE_SCALER = False


# 🔹 UI Route (IMPORTANT)
@app.route("/")
def home():
    return render_template("index.html")


# 🔹 Preprocess
def preprocess(text):
    return text.lower()


# 🔹 Decision Engine
def decide_action(state, intensity, stress, energy, time_of_day):
    # Use all parameters to make informed decision
    # Override for high stress
    if stress >= 7:
        return "box_breathing", "now"
    
    # Override for high intensity
    if intensity >= 4:
        timing = "now"
    else:
        timing = "within_15_min"
    
    # Adjust for time of day
    if time_of_day == "evening":
        timing = "tomorrow_morning"
    
    if state == "focused" and energy >= 6:
        return "deep_work", timing
    if state in ["anxious", "overwhelmed"]:
        return "box_breathing", timing
    if state == "restless":
        return "movement", timing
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


# 🔹 API Route
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    text = preprocess(data.get("journal_text", ""))

    stress = data.get("stress_level", 5)
    energy = data.get("energy_level", 5)
    sleep = data.get("sleep_hours", 6)
    time_of_day = data.get("time_of_day", "afternoon")

    text_vec = tfidf.transform([text])
    meta = np.array([[sleep, energy, stress]])

    if USE_SCALER:
        meta = scaler.transform(meta)

    input_vec = hstack([text_vec, meta])

    state = clf.predict(input_vec)[0]
    intensity = int(np.clip(reg.predict(input_vec)[0], 1, 5))

    probs = clf.predict_proba(input_vec)
    confidence = float(np.max(probs))
    uncertain_flag = 1 if confidence < 0.6 else 0

    what_to_do, when_to_do = decide_action(
        state, intensity, stress, energy, time_of_day
    )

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


if __name__ == "__main__":
    app.run(debug=True)