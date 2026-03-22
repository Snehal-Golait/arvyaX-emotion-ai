# 🌿 ArvyaX ML Internship Assignment  
**Theme: From Understanding Humans → To Guiding Them**

---

## 📌 Overview
This project builds an intelligent system that:
- Understands user emotions from messy real-world journal text
- Predicts emotional state and intensity
- Decides *what the user should do* and *when*
- Handles uncertainty in predictions
- Provides a human-like supportive message

---

## ⚙️ Setup Instructions

### 1. Clone / Download Project
```
git clone <repo-link>
cd Assignment
```

### 2. Install Dependencies
```
pip install -r requirements.txt
```

Or manually:
```
pip install flask numpy pandas scikit-learn scipy flask-cors
```

### 3. Run Application
```
python app.py
```

### 4. Open in Browser
```
http://127.0.0.1:5000/
```

---

## 🧠 Approach

The system is designed as a **multi-layer pipeline**:

### 1. Emotional Understanding
- Text processed using **TF-IDF**
- Combined with metadata (sleep, stress, energy)
- RandomForest used for classification

### 2. Intensity Prediction
- Treated as a **regression problem (1–5 scale)**
- Predicted using RandomForestRegressor

### 3. Decision Layer (Core)
- Rule-based system using:
  - `predicted_state`
  - `intensity`
  - `stress`, `energy`, `time_of_day`
- Outputs:
  - `what_to_do`
  - `when_to_do`

### 4. Uncertainty Modeling
- Confidence = max probability from classifier
- `uncertain_flag = 1` if confidence < 0.6

### 5. Supportive Message
- Generates human-like response based on emotional state and intensity

---

## ⚙️ Feature Engineering

### Text Features
- TF-IDF vectorization of `journal_text`
- Handles noisy and short text

### Metadata Features
- `sleep_hours`
- `energy_level`
- `stress_level`
- `time_of_day` (encoded)

### Combined Features
- Text + metadata concatenated
- Scaled using StandardScaler

---

## 🤖 Model Choice

| Task                | Model                      |
|---------------------|----------------------------|
| Emotional State     | RandomForestClassifier     |
| Intensity           | RandomForestRegressor      |

### Why Random Forest?
- Handles noisy data well
- Works with mixed features
- Robust to overfitting
- Good baseline for real-world data

---

## ▶️ How to Run

### Run API
```
python app.py
```

### Use UI
- Open browser → `http://127.0.0.1:5000/`
- Enter text → Click Analyze

---

## 📊 Output Format

```
id
predicted_state
predicted_intensity
confidence
uncertain_flag
what_to_do
when_to_do
message
```

---

## 🚀 Key Highlights

- Handles **messy, short, ambiguous text**
- Integrates **prediction + decision-making**
- Includes **uncertainty awareness**
- Built as a **deployable system (API + UI)**

---

## 🔥 Future Improvements

- Use transformer-based embeddings (BERT)
- Improve decision engine with RL
- Better handling of ambiguous text
- Personalization based on user history

