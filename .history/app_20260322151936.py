from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

# load models
clf = pickle.load(open("clf.pkl", "rb"))
reg = pickle.load(open("reg.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

def preprocess(text):
    return text.lower()

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    
    text = preprocess(data["journal_text"])
    text_vec = tfidf.transform([text])
    
    state = clf.predict(text_vec)[0]
    intensity = int(reg.predict(text_vec)[0])
    
    return jsonify({
        "state": state,
        "intensity": intensity
    })

if __name__ == "__main__":
    app.run(debug=True)