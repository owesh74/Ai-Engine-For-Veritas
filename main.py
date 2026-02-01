import cv2
import base64
import numpy as np
from fastapi import FastAPI, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util
from deepface import DeepFace

app = FastAPI()

# --- 1. CONFIGURATION & CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the NLP model for Semantic Similarity
model = SentenceTransformer('all-MiniLM-L6-v2')
filler_words = ["um", "uh", "like", "basically", "actually", "so"]

class AnswerSchema(BaseModel):
    user_answer: str
    ideal_answer: str
    mic_on: bool = False

# --- 2. TECHNICAL & LINGUISTIC ANALYSIS ---
@app.post("/verify_answer")
async def verify_answer(data: AnswerSchema):
    # Semantic Matching: Compare user input to the database reference answer
    emb1 = model.encode(data.user_answer, convert_to_tensor=True)
    emb2 = model.encode(data.ideal_answer, convert_to_tensor=True)
    similarity = float(util.cos_sim(emb1, emb2)[0][0])
    
    # Threshold for correctness
    is_correct = similarity > 0.4
    
    # Fluency Analysis: Check for filler words
    words = data.user_answer.lower().split()
    found_fillers = [w for w in words if w in filler_words]
    fluency_score = max(0, 100 - (len(found_fillers) * 10)) if data.mic_on else 100

    return {
        "is_correct": is_correct,
        "similarity_score": round(similarity * 100, 2),
        "fluency_score": fluency_score,
        "fillers_detected": list(set(found_fillers)),
        "feedback": "Great technical depth!" if is_correct else "Try to use more specific keywords."
    }

# --- 3. BEHAVIORAL & EMOTION ANALYSIS ---
@app.post("/analyze_behavior")
async def analyze_behavior(payload: dict = Body(...)):
    video_on = payload.get("video_on", False)
    if not video_on:
        return {"tip": "Video was off. No behavioral data.", "status": "idle"}
    
    try:
        image_data = payload.get("image_data")
        header, encoded = image_data.split(",", 1)
        data = base64.b64decode(encoded)
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # DeepFace Emotion Detection
        results = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)
        emotion = results[0]['dominant_emotion']
        
        advice = {
            "fear": "You seem anxious. Take a deep breath and stay calm!",
            "sad": "You look tense. Try to relax your facial muscles.",
            "happy": "Excellent confidence! Your energy is great.",
            "neutral": "You look focused and professional."
        }
        
        return {
            "emotion": emotion,
            "tip": advice.get(emotion, "Maintain a steady posture."),
            "isAnxious": emotion in ["fear", "sad", "angry"]
        }
    except Exception as e:
        return {"status": "error", "tip": "Face tracking failed. Check lighting."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)