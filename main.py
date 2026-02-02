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



def calculate_realistic_fluency(transcript, found_fillers, mic_on):
    """
    Calculates fluency by penalizing verbal tics and insufficient answer length.
    """
    if not mic_on or not transcript:
        return 100.0
        
    base_score = 100.0
    
    # 1. Stricter Filler Penalty
    # Each unique filler detected drops the score by 8 points.
    filler_penalty = len(set(found_fillers)) * 8.0
    
    # 2. Answer Flow & Length Penalty
    # Standard technical answers should have sufficient depth to be considered fluent.
    words = transcript.split()
    word_count = len(words)
    
    length_penalty = 0
    if word_count < 5:
        length_penalty = 25  # Too clipped to evaluate flow.
    elif word_count < 15:
        length_penalty = 10  # Somewhat hesitant or brief.
        
    final_score = max(5.0, base_score - filler_penalty - length_penalty)
    return round(final_score, 1)

@app.post("/verify_answer")
async def verify_answer(data: AnswerSchema):
    # --- 1. Technical Accuracy (Semantic Similarity) ---
    # Convert text to tensors and calculate cosine similarity.
    emb1 = model.encode(data.user_answer, convert_to_tensor=True)
    emb2 = model.encode(data.ideal_answer, convert_to_tensor=True)
    similarity = float(util.cos_sim(emb1, emb2)[0][0])
    
    # Set threshold to 0.5 for a professional standard.
    is_correct = similarity > 0.5
    
    # --- 2. Behavioral Analysis (Fluency) ---
    words = data.user_answer.lower().split()
    found_fillers = [w for w in words if w in filler_words]
    
    # Apply the new scoring algorithm.
    fluency_score = calculate_realistic_fluency(data.user_answer, found_fillers, data.mic_on)

    # --- 3. Multimodal Feedback ---
    # Feedback now accounts for both content and delivery.
    if is_correct and fluency_score > 85:
        feedback = "Excellent delivery and technical depth!"
    elif is_correct:
        feedback = "Technically sound, but work on reducing verbal fillers."
    else:
        feedback = "Focus on core concepts and clearer articulation."

    return {
        "is_correct": is_correct,
        "similarity_score": round(similarity * 100, 2),
        "fluency_score": fluency_score,
        "fillers_detected": list(set(found_fillers)),
        "feedback": feedback
    }

# --- 3. BEHAVIORAL & EMOTION ANALYSIS (FIXED) ---
@app.post("/analyze_behavior")
async def analyze_behavior(payload: dict = Body(...)):
    if not payload.get("video_on", False):
        return {"cue": "Video feed inactive.", "status": "idle"}
    
    try:
        # THE FIX: Decode the base64 image data sent from React
        image_data = payload.get("image_data")
        header, encoded = image_data.split(",", 1)
        data = base64.b64decode(encoded)
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # DeepFace analysis
        results = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)
        emotion = results[0]['dominant_emotion']
        
        # High-energy coaching cues for the IIIT Nagpur demo
        cues = {
            "fear": "Take a breath. You're doing great, stay calm!",
            "happy": "Great energy! Keep that confident smile.",
            "neutral": "Looking sharp. Maintain steady eye contact.",
            "sad": "Keep your head up! Focus on the next point.",
            "angry": "Stay professional. Keep a relaxed expression."
        }
        
        return {
            "emotion": emotion,
            "cue": cues.get(emotion, "Stay focused on the camera lens."),
            "status": "success"
        }
    except Exception as e:
        # If decoding or analysis fails, guide the user visually
        return {"cue": "Center your face in the frame.", "status": "searching"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)