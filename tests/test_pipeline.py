"""HealthSathi backend tests. Run after data cleaning and model training."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from src.data_processor import (
    PROJECT_ROOT,
    clean_text,
    preprocess_for_nlp,
    process_and_clean_dataset,
)
from src.chatbot import HealthSathiChatbot
from src.retrieval_engine import HealthcareRetrievalEngine


class TestDataProcessor(unittest.TestCase):
    def test_clean_text_handles_missing(self):
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text(float("nan")), "")
        self.assertEqual(clean_text("  hello\\n world  "), "hello world")

    def test_preprocessing_preserves_negation(self):
        output = preprocess_for_nlp("I do not have fever")
        self.assertIn("not", output)

    def test_cleaner_removes_missing_and_exact_duplicate_pairs(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            raw = temp / "raw.csv"
            out = temp / "clean.csv"
            pd.DataFrame([
                {
                    "question": "What is dengue?",
                    "answer": "Dengue is a mosquito-borne viral infection.",
                    "source": "CDC",
                    "focus_area": "Dengue",
                },
                {
                    "question": None,
                    "answer": "This answer is sufficiently long.",
                    "source": "CDC",
                    "focus_area": "Dengue",
                },
                {
                    "question": "What is dengue?",
                    "answer": "Dengue is a mosquito-borne viral infection.",
                    "source": "CDC",
                    "focus_area": "Dengue",
                },
            ]).to_csv(raw, index=False)

            cleaned = process_and_clean_dataset(
                raw, out, min_answer_chars=15
            )
            self.assertEqual(len(cleaned), 1)
            self.assertTrue(out.exists())
            self.assertTrue((temp / "data_quality_report.json").exists())


class TestHealthSathiArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cleaned_path = PROJECT_ROOT / "data" / "healthsathi_cleaned.csv"
        cls.models_dir = PROJECT_ROOT / "models"
        cls.raw_path = PROJECT_ROOT / "healthsathi_dataset_final.csv"

    def test_required_dataset_exists(self):
        self.assertTrue(self.raw_path.exists(), "Raw CSV is missing")
        self.assertTrue(self.cleaned_path.exists(), "Cleaned CSV is missing")
        df = pd.read_csv(self.cleaned_path)
        self.assertGreater(len(df), 0)
        for column in [
            "question", "answer", "source", "focus_area", "medical_category"
        ]:
            self.assertIn(column, df.columns)

    def test_model_artifacts_exist(self):
        for filename in [
            "classification_model.joblib",
            "tfidf_vectorizer.joblib",
            "label_encoder.joblib",
            "model_metrics.json",
            "model_metadata.json",
        ]:
            path = self.models_dir / filename
            self.assertTrue(path.exists(), f"Missing artifact: {filename}")
            self.assertGreater(path.stat().st_size, 50)

        metrics = json.loads(
            (self.models_dir / "model_metrics.json").read_text(encoding="utf-8")
        )
        for model_name in [
            "Multinomial Naive Bayes",
            "Logistic Regression",
            "Linear SVC",
            "Random Forest",
        ]:
            self.assertIn(model_name, metrics)

        metadata = json.loads(
            (self.models_dir / "model_metadata.json").read_text(encoding="utf-8")
        )
        self.assertIn("best_model", metadata)
        self.assertIn("test_metrics", metadata)

    def test_retrieval_returns_structured_match(self):
        engine = HealthcareRetrievalEngine(
            csv_path=self.cleaned_path,
            models_dir=self.models_dir,
        )
        results = engine.search("symptoms of dengue", top_k=3)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        first = results[0]
        for key in [
            "matched_question", "answer", "source", "focus_area",
            "similarity_score", "similarity_percent",
        ]:
            self.assertIn(key, first)
        self.assertGreaterEqual(first["similarity_score"], 0)
        self.assertLessEqual(first["similarity_score"], 1)

    def test_retrieval_handles_empty_and_unknown_queries(self):
        engine = HealthcareRetrievalEngine(
            csv_path=self.cleaned_path,
            models_dir=self.models_dir,
        )
        self.assertEqual(engine.search("   "), [])
        self.assertEqual(
            engine.search("qzxv blorpt flarn 998877", min_threshold=0.99),
            [],
        )

    def test_chatbot_greeting_emergency_and_medical_query(self):
        bot = HealthSathiChatbot(
            models_dir=self.models_dir,
            data_path=self.cleaned_path,
        )

        greeting = bot.respond("Hello!")
        self.assertEqual(greeting["type"], "greeting")

        emergency = bot.respond(
            "I have severe chest pain and cannot breathe"
        )
        self.assertEqual(emergency["type"], "emergency")
        self.assertTrue(emergency["is_emergency"])
        self.assertIn("112", emergency["answer"])

        educational = bot.respond("What causes chest pain?")
        self.assertNotEqual(educational["type"], "emergency")

        negative = bot.respond("I do not have chest pain")
        self.assertNotEqual(negative["type"], "emergency")

        medical = bot.respond("What causes glaucoma?")
        self.assertIn(medical["type"], ["matched", "fallback"])
        if medical["type"] == "matched":
            self.assertGreaterEqual(medical["similarity_percent"], 0)

        fallback = bot.respond(
            "qzxv blorpt flarn 998877 nonsense"
        )
        self.assertEqual(fallback["type"], "fallback")


if __name__ == "__main__":
    unittest.main(verbosity=2)
