# ❌ Error Analysis

This section analyzes failure cases to understand model limitations.

---

## 🔍 Failure Case 1
Text: "that helped a little"  
Actual: calm  
Predicted: overwhelmed  

Reason:
- Very short and ambiguous
- Lacks emotional keywords

Fix:
- Add context memory
- Use embeddings instead of TF-IDF

---

## 🔍 Failure Case 2
Text: "felt heavy"  
Actual: calm  
Predicted: overwhelmed  

Reason:
- Word "heavy" interpreted negatively
- Label ambiguity

Fix:
- Use sentiment + context fusion

---

## 🔍 Failure Case 3
Text: "got distracted again"  
Actual: mixed  
Predicted: focused  

Reason:
- Contradictory signal
- Model biased toward "focused"

Fix:
- Add sequence/context modeling

---

## 🔍 Failure Case 4
Text: "mind was all over the place"  
Actual: focused  
Predicted: overwhelmed  

Reason:
- Strong negative wording
- Label inconsistency

Fix:
- Handle noisy labels

---

## 🔍 Failure Case 5
Text: "okay session"  
Actual: neutral  
Predicted: mixed  

Reason:
- Too vague
- Weak signal

Fix:
- Add fallback logic for short text

---

## 🔍 Failure Case 6
Text: "felt good for a moment, later changed"  
Actual: calm  
Predicted: restless  

Reason:
- Mixed emotions in same sentence

Fix:
- Use sentence-level analysis

---

## 🔍 Failure Case 7
Text: "back to normal after some time"  
Actual: mixed  
Predicted: restless  

Reason:
- Temporal context ignored

Fix:
- Add time-aware features

---

## 🔍 Failure Case 8
Text: "I guess it was fine"  
Actual: calm  
Predicted: neutral  

Reason:
- Low confidence text

Fix:
- Improve uncertainty handling

---

## 🔍 Failure Case 9
Text: "hmm"  
Actual: neutral  
Predicted: random  

Reason:
- Extremely short input

Fix:
- Rule-based fallback

---

## 🔍 Failure Case 10
Text: "still anxious but better"  
Actual: focused  
Predicted: mixed  

Reason:
- Contradictory sentiment

Fix:
- Use sentiment trajectory modeling

---

## 📊 Insights

- Short text is hardest to predict
- Labels contain noise
- Contradictory emotions confuse model
- TF-IDF lacks deep semantic understanding

---

## 🚀 Improvements

- Use BERT embeddings
- Add temporal modeling
- Improve label quality
- Hybrid rule + ML system