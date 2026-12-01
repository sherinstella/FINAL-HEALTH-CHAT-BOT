"""
HealthSathi chatbot orchestration.

This is an educational information-retrieval assistant, not a diagnostic
system. Emergency keyword detection is a safety net, not a complete triage
protocol. It can miss emergencies and can occasionally flag non-emergencies.
"""

from __future__ import annotations

import re
from pathlib import Path

import joblib

from src.data_processor import resolve_path
from src.retrieval_engine import HealthcareRetrievalEngine


MEDICAL_DISCLAIMER = (
    "\n\n⚕️ **Clinical Disclaimer:** HealthSathi is an academic educational "
    "information assistant. It does not diagnose conditions, prescribe "
    "medicines, or replace a qualified healthcare professional. For personal "
    "health concerns, consult a qualified clinician."
)

# Deliberately broad safety-net terms. Educational phrasing and explicit
# negation are screened separately to reduce obvious false alarms.
EMERGENCY_TERMS = [
    r"\b(chest\s*pain|heart\s*attack|cardiac\s*arrest)\b",
    r"\b(can'?t\s*breathe|cannot\s*breathe|trouble\s*breathing|"
    r"severe\s*shortness\s*of\s*breath|suffocating)\b",
    r"\b(stroke|facial\s*droop|slurred\s*speech|sudden\s*numbness|"
    r"arm\s*weakness)\b",
    r"\b(suicid(?:e|al)|kill\s*myself|end\s*my\s*life|want\s*to\s*die)\b",
    r"\b(severe\s*bleeding|bleeding\s*heavily|hemorrhage|vomiting\s*blood)\b",
    r"\b(poison(?:ing)?|swallowed\s*(?:bleach|poison)|overdose)\b",
    r"\b(unconscious|unresponsive|not\s*waking\s*up|seizure)\b",
]

EDUCATIONAL_PATTERNS = [
    r"^\s*(what|why|how|when|where|which|define|explain)\b",
    r"\b(symptoms\s+of|causes\s+of|treatment\s+for|information\s+about)\b",
    r"\b(for\s+my\s+(?:assignment|project|research|exam))\b",
]

NEGATION_PATTERNS = [
    r"\b(no|not|never|without|don't|do\s+not|doesn't|does\s+not)\b"
    r".{0,35}\b(chest\s*pain|breathing\s+problem|bleeding|"
    r"suicidal|overdose|seizure)\b",
]

GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|namaste)"
    r"\b[!. ]*$",
    re.IGNORECASE,
)
THANKS_PATTERN = re.compile(
    r"^\s*(thanks|thank\s+you|dhanyawad|appreciate\s+it|great)[!. ]*$",
    re.IGNORECASE,
)


class HealthSathiChatbot:
    def __init__(
        self,
        models_dir="models",
        data_path="data/healthsathi_cleaned.csv",
        retrieval_threshold=0.18,
    ):
        self.models_dir = resolve_path(models_dir)
        self.data_path = resolve_path(data_path)
        self.retrieval_threshold = float(retrieval_threshold)

        self.retrieval_engine = HealthcareRetrievalEngine(
            csv_path=self.data_path,
            models_dir=self.models_dir,
        )

        self.classifier = None
        self.classifier_vec = None
        self.label_encoder = None
        self._load_classifier()

    def _load_classifier(self):
        model_path = self.models_dir / "classification_model.joblib"
        vectorizer_path = self.models_dir / "tfidf_vectorizer.joblib"
        encoder_path = self.models_dir / "label_encoder.joblib"

        if not all(path.exists() for path in (
            model_path, vectorizer_path, encoder_path
        )):
            print("Classifier artifacts missing. Run model_trainer.py first.")
            return

        try:
            self.classifier = joblib.load(model_path)
            self.classifier_vec = joblib.load(vectorizer_path)
            self.label_encoder = joblib.load(encoder_path)
            print("Loaded HealthSathi classification model.")
        except Exception as exc:
            self.classifier = None
            self.classifier_vec = None
            self.label_encoder = None
            print(f"Could not load classifier artifacts: {exc}")

    def check_emergency(self, query: str) -> bool:
        text = query.lower().strip()
        if not text:
            return False

        if any(re.search(pattern, text) for pattern in NEGATION_PATTERNS):
            return False

        educational = any(
            re.search(pattern, text, re.IGNORECASE)
            for pattern in EDUCATIONAL_PATTERNS
        )
        if educational:
            return False

        return any(re.search(pattern, text) for pattern in EMERGENCY_TERMS)

    def _emergency_response(self) -> str:
        return (
            "🚨 **Possible medical emergency**\n\n"
            "If you or someone nearby may be experiencing these symptoms, "
            "seek emergency help now. Do not wait for an answer from this chatbot.\n\n"
            "- **India:** Call **112** for emergency assistance. Ambulance "
            "services may also be reached at **108**, depending on the area.\n"
            "- Go to the nearest emergency department or ask someone nearby "
            "to help you.\n"
            "- Do not drive yourself if you may be seriously unwell.\n"
            "- If there is immediate risk of self-harm, stay with a trusted "
            "person and contact emergency services. In India, Tele-MANAS is "
            "available at **14416**.\n"
            + MEDICAL_DISCLAIMER
        )

    def predict_specialty(self, text: str) -> str:
        if (
            self.classifier is None
            or self.classifier_vec is None
            or self.label_encoder is None
        ):
            return "General Healthcare"

        try:
            vector = self.classifier_vec.transform([text])
            predicted_id = self.classifier.predict(vector)[0]
            return str(self.label_encoder.inverse_transform([predicted_id])[0])
        except Exception:
            return "General Healthcare"

    def respond(self, user_query: str) -> dict:
        query = user_query.strip() if isinstance(user_query, str) else ""

        if not query:
            return {
                "type": "empty",
                "answer": (
                    "Please enter a health-related question, such as "
                    "'What are the symptoms of dengue?'"
                ),
                "confidence": 0.0,
                "similarity_percent": 0.0,
                "source": "System",
                "focus_area": "None",
                "predicted_specialty": "None",
                "is_emergency": False,
                "related_matches": [],
            }

        if self.check_emergency(query):
            return {
                "type": "emergency",
                "answer": self._emergency_response(),
                "confidence": None,
                "similarity_percent": None,
                "source": "Emergency Safety Rule",
                "focus_area": "Emergency Care",
                "predicted_specialty": "Emergency Medicine",
                "is_emergency": True,
                "related_matches": [],
            }

        if GREETING_PATTERN.match(query):
            return {
                "type": "greeting",
                "answer": (
                    "👋 **Hello! I am HealthSathi.** I can retrieve educational "
                    "information about conditions represented in my healthcare "
                    "question-and-answer database.\n\n"
                    "Try asking about symptoms, causes, prevention, or general "
                    "treatment information for a condition."
                    + MEDICAL_DISCLAIMER
                ),
                "confidence": None,
                "similarity_percent": None,
                "source": "HealthSathi Assistant",
                "focus_area": "General Inquiry",
                "predicted_specialty": "General Healthcare",
                "is_emergency": False,
                "related_matches": [],
            }

        if THANKS_PATTERN.match(query):
            return {
                "type": "gratitude",
                "answer": (
                    "You're welcome. Take care, and consult a qualified "
                    "healthcare professional for personal medical concerns."
                    + MEDICAL_DISCLAIMER
                ),
                "confidence": None,
                "similarity_percent": None,
                "source": "HealthSathi Assistant",
                "focus_area": "General Inquiry",
                "predicted_specialty": "General Healthcare",
                "is_emergency": False,
                "related_matches": [],
            }

        predicted_specialty = self.predict_specialty(query)
        matches = self.retrieval_engine.search(
            query,
            top_k=3,
            min_threshold=self.retrieval_threshold,
        )

        if not matches:
            answer = (
                "⚠️ **I couldn't find a sufficiently similar question in my "
                "healthcare database.**\n\n"
                f"The classifier's source-derived category prediction is "
                f"**{predicted_specialty}**, but this is not a diagnosis.\n\n"
                "Try using the full condition name or rephrasing your "
                "educational question. For personal symptoms or urgent "
                "concerns, contact a qualified healthcare professional."
                + MEDICAL_DISCLAIMER
            )
            return {
                "type": "fallback",
                "answer": answer,
                "confidence": 0.0,
                "similarity_percent": 0.0,
                "source": "Fallback Handler",
                "focus_area": "Uncertain",
                "predicted_specialty": predicted_specialty,
                "is_emergency": False,
                "related_matches": [],
            }

        top_match = matches[0]
        similarity = top_match["similarity_percent"]
        answer = (
            "### 📋 Educational Medical Information\n\n"
            f"**Dataset topic:** {top_match['focus_area']}\n\n"
            f"**Closest matching question:** "
            f"*{top_match['matched_question']}*\n\n"
            f"{top_match['answer']}\n\n"
            f"**Information source:** {top_match['source']}\n"
            f"**Text similarity score:** {similarity}%\n"
            + MEDICAL_DISCLAIMER
        )

        return {
            "type": "matched",
            "answer": answer,
            # Compatibility key: this value is lexical similarity, not
            # calibrated confidence. Update the frontend label accordingly.
            "confidence": similarity,
            "similarity_percent": similarity,
            "source": top_match["source"],
            "focus_area": top_match["focus_area"],
            "predicted_specialty": predicted_specialty,
            "is_emergency": False,
            "matched_question": top_match["matched_question"],
            "related_matches": matches[1:],
        }


if __name__ == "__main__":
    bot = HealthSathiChatbot()
    for sample in [
        "Hello!",
        "I have severe chest pain and cannot breathe",
        "What causes glaucoma?",
        "xyzabc nonsense gibberish question 123456",
    ]:
        result = bot.respond(sample)
        print("\nQuery:", sample)
        print("Type:", result["type"])
        print("Answer:", result["answer"][:350])
