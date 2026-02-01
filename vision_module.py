import cv2
from deepface import DeepFace

def analyze_frame(frame):
    try:
        # Analyze for emotion (Confidence vs Nervousness)
        analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        # DeepFace returns a list, we take the first face detected
        main_emotion = analysis[0]['dominant_emotion']
        return main_emotion
    except Exception as e:
        return "neutral"