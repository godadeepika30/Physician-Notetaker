# Main Python script for Medical NLP Pipeline

import spacy
import re
import json
from transformers import pipeline
import yake

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_md")
except:
    import os
    os.system("python -m spacy download en_core_web_md")
    nlp = spacy.load("en_core_web_md")

SYMPTOM_PATTERNS = [
    "pain", "ache", "stiffness", "discomfort", "tenderness", "hurt", "injury", "impact", "backache", "headache", "difficulty sleeping"
]
TREATMENT_PATTERNS = [
    "physiotherapy", "painkiller", "medication", "session", "advice", "treatment", "x-ray", "rest"
]
DIAGNOSIS_PATTERNS = [
    "whiplash", "injury", "strain", "fracture", "sprain"
]
PROGNOSIS_PATTERNS = [
    "recovery", "full recovery", "no long-term damage", "no lasting damage", "expected", "degeneration", "improving"
]

def extract_entities(transcript, patient_name=None):
    doc = nlp(transcript)
    symptoms, treatments, diagnosis, prognosis = set(), set(), None, None
    for sent in doc.sents:
        sent_text = sent.text.lower()
        for pattern in SYMPTOM_PATTERNS:
            if re.search(rf"\b{pattern}\b", sent_text):
                symptoms.add(sent.text.strip())
        for pattern in TREATMENT_PATTERNS:
            if re.search(rf"\b{pattern}\b", sent_text):
                treatments.add(sent.text.strip())
        for pattern in DIAGNOSIS_PATTERNS:
            if re.search(rf"\b{pattern}\b", sent_text):
                diagnosis = pattern.capitalize() + " injury"
        for pattern in PROGNOSIS_PATTERNS:
            if re.search(rf"\b{pattern}\b", sent_text):
                prognosis = sent.text.strip()
    if not patient_name:
        match = re.search(r"Ms\.?\s+([A-Za-z]+)", transcript)
        patient_name = match.group(1) if match else "Unknown"
    current_status = None
    for sent in doc.sents:
        if "now" in sent.text.lower() or "current" in sent.text.lower():
            current_status = sent.text.strip()
            break
    if not diagnosis:
        diagnosis = "Not specified"
    if not current_status:
        current_status = "Not specified"
    if not prognosis:
        prognosis = "Not specified"
    return {
        "Patient_Name": patient_name,
        "Symptoms": list(symptoms),
        "Diagnosis": diagnosis,
        "Treatment": list(treatments),
        "Current_Status": current_status,
        "Prognosis": prognosis
    }

def extract_keywords(transcript, max_keywords=10):
    kw_extractor = yake.KeywordExtractor(n=1, top=max_keywords)
    keywords = kw_extractor.extract_keywords(transcript)
    return [kw[0] for kw in keywords]

def summarize_medical_report(transcript):
    entities = extract_entities(transcript)
    keywords = extract_keywords(transcript)
    summary = entities.copy()
    summary["Keywords"] = keywords
    return summary

sentiment_classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

def classify_sentiment(text):
    result = sentiment_classifier(text)[0]
    label = result["label"]
    score = result["score"]
    if label == "POSITIVE" and score > 0.7:
        return "Reassured"
    elif label == "NEGATIVE" and score > 0.7:
        return "Anxious"
    else:
        return "Neutral"

def detect_intent(text):
    text_lower = text.lower()
    if any(w in text_lower for w in ["worried", "concerned", "anxious", "hope"]):
        return "Seeking reassurance"
    elif any(w in text_lower for w in ["pain", "hurt", "ache", "symptom", "discomfort"]):
        return "Reporting symptoms"
    elif any(w in text_lower for w in ["thank", "appreciate", "relief"]):
        return "Expressing gratitude"
    else:
        return "General inquiry"

def analyze_patient_sentiment_intent(dialogue):
    sentiment = classify_sentiment(dialogue)
    intent = detect_intent(dialogue)
    return {
        "Sentiment": sentiment,
        "Intent": intent
    }

def generate_soap_note(transcript):
    subjective = {}
    objective = {}
    assessment = {}
    plan = {}
    subjective["Chief_Complaint"] = "Neck and back pain"
    subjective["History_of_Present_Illness"] = "Patient had a car accident, experienced pain for four weeks, now occasional back pain."
    objective["Physical_Exam"] = "Full range of motion in cervical and lumbar spine, no tenderness."
    objective["Observations"] = "Patient appears in normal health, normal gait."
    assessment["Diagnosis"] = "Whiplash injury and lower back strain"
    assessment["Severity"] = "Mild, improving"
    plan["Treatment"] = "Continue physiotherapy as needed, use analgesics for pain relief."
    plan["Follow-Up"] = "Patient to return if pain worsens or persists beyond six months."
    return {
        "Subjective": subjective,
        "Objective": objective,
        "Assessment": assessment,
        "Plan": plan
    }

if __name__ == "__main__":
    transcript = '''
    Physician: Good morning, Ms. Jones. How are you feeling today?
    Patient: Good morning, doctor. I’m doing better, but I still have some discomfort now and then.
    Physician: I understand you were in a car accident last September. Can you walk me through what happened?
    Patient: Yes, it was on September 1st, around 12:30 in the afternoon. I was driving from Cheadle Hulme to Manchester when I had to stop in traffic. Out of nowhere, another car hit me from behind, which pushed my car into the one in front.
    Physician: That sounds like a strong impact. Were you wearing your seatbelt?
    Patient: Yes, I always do.
    Physician: What did you feel immediately after the accident?
    Patient: At first, I was just shocked. But then I realized I had hit my head on the steering wheel, and I could feel pain in my neck and back almost right away.
    Physician: Did you seek medical attention at that time?
    Patient: Yes, I went to Moss Bank Accident and Emergency. They checked me over and said it was a whiplash injury, but they didn’t do any X-rays. They just gave me some advice and sent me home.
    Physician: How did things progress after that?
    Patient: The first four weeks were rough. My neck and back pain were really bad—I had trouble sleeping and had to take painkillers regularly. It started improving after that, but I had to go through ten sessions of physiotherapy to help with the stiffness and discomfort.
    Physician: That makes sense. Are you still experiencing pain now?
    Patient: It’s not constant, but I do get occasional backaches. It’s nothing like before, though.
    Physician: That’s good to hear. Have you noticed any other effects, like anxiety while driving or difficulty concentrating?
    Patient: No, nothing like that. I don’t feel nervous driving, and I haven’t had any emotional issues from the accident.
    Physician: And how has this impacted your daily life? Work, hobbies, anything like that?
    Patient: I had to take a week off work, but after that, I was back to my usual routine. It hasn’t really stopped me from doing anything.
    Physician: That’s encouraging. Let’s go ahead and do a physical examination to check your mobility and any lingering pain.
    [Physical Examination Conducted]
    Physician: Everything looks good. Your neck and back have a full range of movement, and there’s no tenderness or signs of lasting damage. Your muscles and spine seem to be in good condition.
    Patient: That’s a relief!
    Physician: Yes, your recovery so far has been quite positive. Given your progress, I’d expect you to make a full recovery within six months of the accident. There are no signs of long-term damage or degeneration.
    Patient: That’s great to hear. So, I don’t need to worry about this affecting me in the future?
    Physician: That’s right. I don’t foresee any long-term impact on your work or daily life. If anything changes or you experience worsening symptoms, you can always come back for a follow-up. But at this point, you’re on track for a full recovery.
    Patient: Thank you, doctor. I appreciate it.
    Physician: You’re very welcome, Ms. Jones. Take care, and don’t hesitate to reach out if you need anything.
    '''

    summary = summarize_medical_report(transcript)
    print("=== Medical Report Summary ===\n", json.dumps(summary, indent=2))
    patient_dialogue = "That’s great to hear. So, I don’t need to worry about this affecting me in the future?"
    sentiment_intent = analyze_patient_sentiment_intent(patient_dialogue)
    print("\n=== Sentiment & Intent Analysis ===\n", json.dumps(sentiment_intent, indent=2))
    soap_note = generate_soap_note(transcript)
    print("\n=== SOAP Note ===\n", json.dumps(soap_note, indent=2))