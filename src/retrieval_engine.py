"""
HealthSathi TF-IDF information retrieval engine.

The returned similarity_percent is a lexical similarity score, NOT the
probability that a medical answer is correct.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_processor import PROJECT_ROOT, resolve_path, NLP_STOP_WORDS


class HealthcareRetrievalEngine:
    def __init__(
        self,
        csv_path="data/healthsathi_cleaned.csv",
        models_dir="models",
        ngram_range=(1, 2),
        max_features=25000,
    ):
        self.csv_path = resolve_path(csv_path)
        self.models_dir = resolve_path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.vectorizer_path = self.models_dir / "retrieval_vectorizer.joblib"
        self.matrix_path = self.models_dir / "retrieval_matrix.joblib"
        self.metadata_path = self.models_dir / "retrieval_index_metadata.json"

        self.ngram_range = tuple(ngram_range)
        self.max_features = int(max_features)

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Cleaned dataset not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        required = {"question", "answer", "source", "focus_area"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"Retrieval dataset missing columns: {sorted(missing)}")

        self.df["question"] = self.df["question"].fillna("").astype(str)
        self.df["focus_area"] = self.df["focus_area"].fillna("").astype(str)
        self.df["answer"] = self.df["answer"].fillna("").astype(str)
        self.df["source"] = self.df["source"].fillna("Unknown").astype(str)

        self.vectorizer = None
        self.tfidf_matrix = None
        self._load_or_build_index()

    def _dataset_fingerprint(self):
        digest = hashlib.sha256()
        columns = ["question", "focus_area"]
        for row in self.df[columns].itertuples(index=False, name=None):
            digest.update(str(row[0]).encode("utf-8", errors="replace"))
            digest.update(b"\x1f")
            digest.update(str(row[1]).encode("utf-8", errors="replace"))
            digest.update(b"\n")
        return digest.hexdigest()

    def _load_or_build_index(self):
        fingerprint = self._dataset_fingerprint()
        expected = {
            "dataset_fingerprint": fingerprint,
            "rows": int(len(self.df)),
            "ngram_range": list(self.ngram_range),
            "max_features": self.max_features,
        }

        cache_files_exist = all(
            path.exists()
            for path in (
                self.vectorizer_path,
                self.matrix_path,
                self.metadata_path,
            )
        )

        if cache_files_exist:
            try:
                metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                if all(metadata.get(key) == value for key, value in expected.items()):
                    vectorizer = joblib.load(self.vectorizer_path)
                    matrix = joblib.load(self.matrix_path)
                    if matrix.shape[0] == len(self.df):
                        self.vectorizer = vectorizer
                        self.tfidf_matrix = matrix
                        print("Loaded valid cached retrieval index.")
                        return
            except Exception as exc:
                print(f"Retrieval cache invalid; rebuilding. Reason: {exc}")

        corpus = (
            self.df["question"].str.strip()
            + " "
            + self.df["focus_area"].str.strip()
        )
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            sublinear_tf=True,
            stop_words=sorted(NLP_STOP_WORDS),
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        joblib.dump(self.vectorizer, self.vectorizer_path)
        joblib.dump(self.tfidf_matrix, self.matrix_path)
        self.metadata_path.write_text(
            json.dumps(expected, indent=2), encoding="utf-8"
        )
        print("Built and cached retrieval index.")

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_threshold: float = 0.15,
    ) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            return []
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not 0 <= min_threshold <= 1:
            raise ValueError("min_threshold must be between 0 and 1")

        query_vector = self.vectorizer.transform([query.strip()])
        if query_vector.nnz == 0:
            return []

        similarities = cosine_similarity(
            query_vector, self.tfidf_matrix
        ).ravel()

        candidate_count = min(int(top_k), len(similarities))
        top_indices = np.argsort(similarities)[::-1][:candidate_count]

        results = []
        for index in top_indices:
            score = float(similarities[index])
            if score < min_threshold:
                continue

            row = self.df.iloc[int(index)]
            results.append({
                "matched_question": row["question"],
                "answer": row["answer"],
                "source": row["source"],
                "focus_area": row["focus_area"],
                "medical_category": row.get(
                    "medical_category", "General Healthcare"
                ),
                "similarity_score": round(score, 4),
                "similarity_percent": round(score * 100, 1),
                # Backward-compatible alias for older Streamlit code.
                # UI should label this "Similarity", not "Medical confidence".
                "confidence_percent": round(score * 100, 1),
            })

        return results


if __name__ == "__main__":
    engine = HealthcareRetrievalEngine()
    examples = [
        "What are the symptoms of dengue fever?",
        "How is malaria treated?",
        "What causes glaucoma?",
        "What should I do if I test positive for COVID-19?",
    ]
    for question in examples:
        print(f"\nQuery: {question}")
        matches = engine.search(question, top_k=1)
        if matches:
            best = matches[0]
            print("Matched:", best["matched_question"])
            print("Similarity:", best["similarity_percent"], "%")
            print("Source:", best["source"])
        else:
            print("No sufficiently similar record found.")
