def get_detailed_feedback(score, user_answer):
    feedback = {
        "strengths": [],
        "weaknesses": [],
        "suggestions": []
    }
    
    # Length Check
    words = user_answer.split()
    if len(words) < 20:
        feedback["weaknesses"].append("Answer is too brief.")
        feedback["suggestions"].append("Try to use the STAR method (Situation, Task, Action, Result) to expand.")
    else:
        feedback["strengths"].append("Good depth of explanation.")

    # Score-based Feedback
    if score > 80:
        feedback["strengths"].append("Highly accurate technical terminology.")
    elif score > 50:
        feedback["weaknesses"].append("Missing some key technical nuances.")
        feedback["suggestions"].append("Review core concepts related to the domain.")
    else:
        feedback["weaknesses"].append("Answer lacks relevance to the specific question.")
        
    return feedback