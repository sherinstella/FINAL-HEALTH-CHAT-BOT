"""
HealthSathi data cleaning pipeline.

Important:
- Missing question/answer rows are removed explicitly.
- Source and focus_area are retained as metadata.
- medical_category is derived from source, so it is a SOURCE-DERIVED
  category label, not independently verified clinical ground truth.
- Original input CSV is never modified.
"""

from __future__ import annotations

import json
import os
import re
import string
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import PorterStemmer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_CATEGORY_MAP = {
    "CancerGov": "Oncology & Cancer Care",
    "NHLBI": "Cardiovascular & Pulmonary Health",
    "NINDS": "Neurology & Brain Health",
    "NIDDK": "Endocrine, Digestive & Kidney Health",
    "NIHSeniorHealth": "Geriatrics & Aging Health",
    "CDC": "Infectious Diseases & Public Health",
    "WHO": "Infectious Diseases & Global Health",
    "MoHFW": "Infectious Diseases & National Health",
    "custom": "Infectious Diseases & Pandemic Care",
    "MPlusHealthTopics": "General & Preventive Medicine",
    "GARD": "Genetics & Rare Diseases",
    "GHR": "Genetics & Genomic Medicine",
}

# Keep negation words: removing them can reverse the meaning of a symptom query.
NEGATION_WORDS = {"no", "not", "nor", "never", "without", "neither"}
NLP_STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS

PLACEHOLDERS = {
    "topics",
    "frequently asked queestions (faqs)",
    "frequently asked questions (faqs)",
    "faqs",
}


def resolve_path(path: str | Path) -> Path:
    """Resolve relative paths against the project root, not the shell CWD."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def clean_text(text) -> str:
    """Normalize whitespace safely; missing values become empty strings."""
    if text is None or pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_for_nlp(text: str, stem: bool = False) -> str:
    """
    Lightweight local preprocessing.

    This helper is optional. The TF-IDF models below use the original question
    text so that negation and medically meaningful wording are not accidentally
    discarded by preprocessing.
    """
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9\s'-]", " ", text)
    tokens = text.split()
    tokens = [
        token for token in tokens
        if token not in NLP_STOP_WORDS and len(token) > 1
    ]
    if stem:
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(token) for token in tokens]
    return " ".join(tokens)


def process_and_clean_dataset(
    input_csv_path: str | Path = "healthsathi_dataset_final.csv",
    output_csv_path: str | Path = "data/healthsathi_cleaned.csv",
    min_answer_chars: int = 15,
    remove_exact_duplicate_qa: bool = True,
) -> pd.DataFrame:
    """
    Clean raw healthcare QA data and save a derived CSV plus a JSON audit report.

    Required columns: question, answer, source, focus_area.
    Rows with missing question/answer are removed.
    Missing source/focus_area values are explicitly labelled Unknown.
    """
    input_path = resolve_path(input_csv_path)
    output_path = resolve_path(output_csv_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    initial_count = len(df)

    required_cols = ["question", "answer", "source", "focus_area"]
    missing_columns = [c for c in required_cols if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Capture true missing values before converting to strings.
    missing_question = int(df["question"].isna().sum())
    missing_answer = int(df["answer"].isna().sum())

    df["question"] = df["question"].apply(clean_text)
    df["answer"] = df["answer"].apply(clean_text)
    df["source"] = df["source"].apply(clean_text).replace("", "Unknown")
    df["focus_area"] = df["focus_area"].apply(clean_text).replace("", "Unknown")

    missing_core_mask = (df["question"] == "") | (df["answer"] == "")
    missing_core_dropped = int(missing_core_mask.sum())
    df = df.loc[~missing_core_mask].copy()

    # Normalize comparison copies only; preserve display text.
    q_norm = df["question"].str.casefold().str.rstrip(" ?!.")
    a_norm = df["answer"].str.casefold().str.rstrip(" ?!.")
    exact_qa_mask = q_norm.eq(a_norm)

    placeholder_mask = df["answer"].str.casefold().isin(PLACEHOLDERS)
    short_answer_mask = df["answer"].str.len().lt(min_answer_chars)

    quality_drop_mask = exact_qa_mask | placeholder_mask | short_answer_mask
    quality_dropped = int(quality_drop_mask.sum())
    df = df.loc[~quality_drop_mask].copy()

    duplicate_dropped = 0
    if remove_exact_duplicate_qa:
        before = len(df)
        df = df.drop_duplicates(
            subset=["question", "answer"],
            keep="first"
        )
        duplicate_dropped = before - len(df)

    df = df.reset_index(drop=True)

    # Explicitly source-derived. This is not clinical annotation.
    df["medical_category"] = (
        df["source"].map(SOURCE_CATEGORY_MAP).fillna("General Healthcare")
    )

    df["question_len"] = df["question"].str.len()
    df["answer_len"] = df["answer"].str.len()
    df["question_word_count"] = df["question"].str.split().str.len()
    df["answer_word_count"] = df["answer"].str.split().str.len()

    # Retained for inspection/optional experiments; not used by model training.
    df["cleaned_question"] = df["question"].apply(
        lambda value: preprocess_for_nlp(value, stem=False)
    )
    df["stemmed_question"] = df["question"].apply(
        lambda value: preprocess_for_nlp(value, stem=True)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    report = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "initial_rows": int(initial_count),
        "missing_question_values": missing_question,
        "missing_answer_values": missing_answer,
        "rows_removed_missing_question_or_answer": missing_core_dropped,
        "rows_removed_quality_filters": quality_dropped,
        "rows_removed_duplicate_question_answer_pairs": int(duplicate_dropped),
        "final_rows": int(len(df)),
        "min_answer_chars": int(min_answer_chars),
        "category_label_note": (
            "medical_category is mapped from source and is not independently "
            "verified clinical specialty ground truth."
        ),
        "source_counts": df["source"].value_counts().to_dict(),
        "category_counts": df["medical_category"].value_counts().to_dict(),
    }
    report_path = output_path.with_name("data_quality_report.json")
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print(f"Raw rows: {initial_count}")
    print(f"Cleaned rows: {len(df)}")
    print(f"Removed missing core fields: {missing_core_dropped}")
    print(f"Removed quality-filter rows: {quality_dropped}")
    print(f"Removed duplicate QA pairs: {duplicate_dropped}")
    print(f"Saved cleaned dataset: {output_path}")
    print(f"Saved data quality report: {report_path}")

    return df


if __name__ == "__main__":
    process_and_clean_dataset()
