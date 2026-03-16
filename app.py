from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from deep_translator import GoogleTranslator
import joblib
import re
import logging

# ===============================
# Logging
# ===============================
logging.basicConfig(level=logging.INFO)

# ===============================
# FastAPI App
# ===============================
app = FastAPI()

# ===============================
# CORS
# ===============================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===============================
# Load Models
# ===============================
toxic_model = joblib.load("toxic_model.pkl")
emotion_model = joblib.load("emotion_model.pkl")
multilingual_model = joblib.load("multilingual_model.pkl")
rewrite_model = joblib.load("rewrite_model.pkl")
coach_model = joblib.load("coach_model.pkl")
behaviour_model = joblib.load("behaviour_model.pkl")

# ===============================
# History storage
# ===============================
history = []

# ===============================
# Request Models
# ===============================
class Comment(BaseModel):
    text: str

class TranslateRequest(BaseModel):
    text: str
    lang: str

# ===============================
# Clean Text
# ===============================
def clean_text(text: str):

    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

# ===============================
# Translate to English
# ===============================
def translate_to_english(text):

    try:
        translated = GoogleTranslator(
            source="auto",
            target="en"
        ).translate(text)

        return translated

    except:
        return text

# ===============================
# 1️⃣ TOXIC ANALYSIS
# ===============================
@app.post("/analyze")
def analyze(comment: Comment):

    original = comment.text
    translated = translate_to_english(original)
    cleaned = clean_text(translated)

    prediction = toxic_model.predict([cleaned])[0]

    label = str(prediction).lower()

    if label in ["1","toxic"]:
        label = "toxic"
    else:
        label = "non_toxic"

    history.append(label)

    return {
        "original": original,
        "translated": translated,
        "prediction": label
    }

# ===============================
# 2️⃣ EMOTION ANALYSIS
# ===============================
@app.post("/emotion")
def emotion_analysis(comment: Comment):

    original = comment.text
    translated = translate_to_english(original)
    cleaned = clean_text(translated)

    emotion = emotion_model.predict([cleaned])[0]

    return {
        "original": original,
        "translated": translated,
        "emotion": emotion
    }

# ===============================
# 3️⃣ MULTILINGUAL TOXIC
# ===============================
@app.post("/multilingual")
def multilingual_analysis(comment: Comment):

    text = comment.text

    try:
        prediction = multilingual_model.predict([text])[0]

    except:
        translated = translate_to_english(text)
        cleaned = clean_text(translated)
        prediction = toxic_model.predict([cleaned])[0]

    label = str(prediction).lower()

    if label in ["1","toxic"]:
        label = "toxic"
    else:
        label = "non_toxic"

    history.append(label)

    return {
        "text": text,
        "prediction": label
    }

# ===============================
# 4️⃣ BEHAVIOUR ANALYSIS
# ===============================
@app.post("/behaviour")
def behaviour_analysis(comment: Comment):

    original = comment.text
    translated = translate_to_english(original)
    cleaned = clean_text(translated)

    prediction = behaviour_model.predict([cleaned])[0]

    return {
        "original": original,
        "translated": translated,
        "behaviour": prediction
    }

# ===============================
# 5️⃣ SAFE REWRITE
# ===============================
@app.post("/rewrite")
def rewrite(comment: Comment):

    original = comment.text
    translated = translate_to_english(original)
    cleaned = clean_text(translated)

    rewritten = rewrite_model.predict([cleaned])[0]

    return {
        "original": original,
        "translated": translated,
        "rewritten": rewritten
    }

# ===============================
# 6️⃣ SAFE COMMAND COACH
# ===============================
@app.post("/safe-coach")
def safe_coach(comment: Comment):

    original = comment.text
    translated = translate_to_english(original)
    cleaned = clean_text(translated)

    behaviour = behaviour_model.predict([cleaned])[0]
    suggestion = rewrite_model.predict([cleaned])[0]

    return {
        "original": original,
        "translated": translated,
        "behaviour": behaviour,
        "suggestion": suggestion
    }

# ===============================
# 7️⃣ TRANSLATE API
# ===============================
@app.post("/translate")
def translate_text(data: TranslateRequest):

    try:
        translated = GoogleTranslator(
            source=data.lang,
            target="en"
        ).translate(data.text)

    except:
        translated = "Translation failed"

    return {
        "original": data.text,
        "translated": translated
    }

# ===============================
# 8️⃣ DASHBOARD STATS
# ===============================
@app.get("/stats")
def get_stats():

    toxic_count = history.count("toxic")
    non_count = history.count("non_toxic")

    return {
        "total_requests": len(history),
        "toxic": toxic_count,
        "non_toxic": non_count
    }

# ===============================
# 9️⃣ SYSTEM STATE
# ===============================
@app.get("/state")
def get_state():

    return {
        "app_status": "Running",
        "toxic_model_loaded": toxic_model is not None,
        "emotion_model_loaded": emotion_model is not None,
        "multilingual_model_loaded": multilingual_model is not None,
        "rewrite_model_loaded": rewrite_model is not None,
        "coach_model_loaded": coach_model is not None,
        "behaviour_model_loaded": behaviour_model is not None
    }
