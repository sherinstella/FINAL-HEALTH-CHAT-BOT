# 🩺 HealthSathi (स्वास्थ्य साथी) — AI Healthcare Chatbot & Clinical QA System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Records-15%2C145%20Verified-green.svg)](#dataset-overview)

**HealthSathi** is an intelligent, offline-capable healthcare query answering chatbot and clinical triaging system. Developed using Natural Language Processing (NLP) and Machine Learning (ML), it indexes and searches over **15,000+ verified medical QA pairs** sourced from global and national health institutes (WHO, CDC, MoHFW India, NIH, GARD, GHR).

---

## 📁 Project Folder Structure

```
FINAL HEALTH CHAT BOT/
│
├── healthsathi_dataset_final.csv    # Original raw dataset (preserved untouched)
├── requirements.txt                 # Project dependencies
├── README.md                        # Documentation & MCA viva defense guide
├── app.py                           # Full-featured Streamlit frontend application
│
├── data/
│   └── healthsathi_cleaned.csv      # Cleaned, preprocessed dataset (15,145 rows)
│
├── src/
│   ├── __init__.py
│   ├── data_processor.py            # Data quality, cleaning, and NLP preprocessing
│   ├── eda.py                       # Exploratory Data Analysis & visual generation
│   ├── model_trainer.py             # Model training, comparison & serialization
│   ├── retrieval_engine.py          # TF-IDF Cosine Similarity QA search engine
│   └── chatbot.py                   # Chatbot core logic (intent, emergency triage, disclaimer)
│
├── models/
│   ├── classification_model.joblib  # Trained Linear SVC model (Best classifier)
│   ├── tfidf_vectorizer.joblib      # TF-IDF vectorizer for specialty classification
│   ├── label_encoder.joblib         # Label encoder for 11 medical specialties
│   ├── retrieval_vectorizer.joblib  # 3-gram TF-IDF vectorizer for question retrieval
│   ├── retrieval_matrix.joblib      # Precomputed sparse matrix over question corpus
│   └── model_metrics.json           # Detailed evaluation metrics (accuracy, F1, reports)
│
├── plots/                           # High-resolution statistical visualizations
│   ├── source_distribution.png      # Records per health institute
│   ├── category_distribution.png    # Records per medical specialty
│   ├── top_focus_areas.png          # Top conditions (Dengue, Malaria, COVID-19, etc.)
│   ├── question_word_distribution.png # Distribution of question lengths
│   ├── answer_length_distribution.png # Distribution of answer lengths
│   ├── most_common_words.png        # Top 20 clinical keywords
│   ├── model_comparison.png         # Bar chart comparing 4 ML models
│   └── confusion_matrix.png         # Confusion matrix of best classifier (Linear SVC)
│
└── tests/
    └── test_pipeline.py             # Automated end-to-end unit and verification test suite
```

---

## 📊 Dataset Overview & Data Quality

The primary dataset `healthsathi_dataset_final.csv` contains verified medical inquiries across 4 core attributes:
- **`question`**: Patient / user clinical query.
- **`answer`**: Expert verified medical answer.
- **`source`**: Health authority / institute (GARD, GHR, NINDS, CDC, WHO, MoHFW, CancerGov, NHLBI, NIDDK, NIHSeniorHealth).
- **`focus_area`**: Specific disease, condition, or clinical topic (5,126 unique conditions).

### Data Cleaning Process (`src/data_processor.py`):
1. **Preservation**: The original CSV was maintained untouched.
2. **Quality Filtering**: Removed 8 placeholder/uninformative entries (where answer was identical to the question, or non-informative single-word placeholders like "Topics" or "FAQs").
3. **Medical Specialty Mapping**: Grouped sources into 11 coherent medical specialties (Infectious Diseases, Oncology & Cancer, Neurology, Genetics & Genomic Medicine, Cardiovascular, Endocrine/Kidney, etc.).
4. **NLP Normalization**: Lowercasing, punctuation stripping, whitespace normalization, and stopword filtering.
5. **Cleaned Output**: Saved 15,145 high-quality records to `data/healthsathi_cleaned.csv`.

---

## 🤖 Machine Learning Model Benchmarking

We framed the **Medical Specialty Domain Classification** task to route user questions to appropriate medical specialties. We evaluated 4 distinct supervised machine learning algorithms using TF-IDF (12,000 features, unigrams + bigrams, sublinear term frequency) and stratified 80/20 train-test splitting:

| Machine Learning Algorithm | Test Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | Training Time |
|---|:---:|:---:|:---:|:---:|:---:|
| **Linear Support Vector Classifier (Linear SVC)** | **85.37%** | **85.49%** | **85.37%** | **85.22%** | **0.492s** |
| **Logistic Regression** | 84.05% | 83.82% | 84.05% | 83.82% | 3.830s |
| **Multinomial Naive Bayes** | 83.36% | 83.56% | 83.36% | 82.95% | 0.013s |
| **Random Forest Classifier** | 64.89% | 65.59% | 64.89% | 61.25% | 1.507s |

### 🏆 Why Linear SVC Performed Best:
Text classification tasks generate high-dimensional, sparse feature vectors. Support Vector Machines maximize the geometric margin between decision boundaries in high-dimensional hyperspace. Unlike tree-based algorithms (like Random Forest) which struggle with sparse 12,000-dimensional bag-of-words spaces, Linear SVC is mathematically suited to linear separability in text domains.

---

## 🔍 Question Retrieval Architecture

The QA chatbot engine operates via an Information Retrieval (IR) pipeline:
1. **Vectorization**: Transforms the user's query into a TF-IDF vector matching the n-gram vocabulary (1-to-3 ngrams).
2. **Cosine Similarity**: Computes the geometric angle between the query vector and all 15,145 precomputed medical question vectors:
   $$\text{Cosine Similarity}(Q, D) = \frac{Q \cdot D}{\|Q\| \|D\|}$$
3. **Multi-Match Ranking**: Ranks top candidates with normalized match confidence percentages.
4. **Confidence Thresholding & Fallback**:
   - $\ge 50\%$: High-confidence match returned with verified answers and source badge.
   - $20\% - 49\%$: Moderate confidence returned with related FAQs.
   - $< 20\%$: Safe clinical fallback advice urging the user to rephrase or consult a physician.

---

## 🚨 Emergency Triaging & Ethical AI Safeguards

1. **Life-Threatening Emergency Detection**:
   Queries mentioning severe chest pain, heart attacks, stroke signs (slurred speech, facial droop), suicidal ideation, poison ingestion, or severe hemorrhage bypass regular search and trigger an **Emergency Alert Screen** displaying Indian emergency numbers (**108**, **112**, Tele-MANAS **14416**) and US emergency numbers (**911**).
2. **Mandatory Clinical Disclaimer**:
   Every response includes a prominent disclaimer stating that HealthSathi is an educational academic system and not a substitute for professional clinical diagnosis.
3. **100% Offline & Zero API Cost**:
   No external paid LLMs or API keys are required. The system runs completely locally on CPU.

---

## 🚀 Installation & Execution

### 1. Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 installed.

### 2. Install Required Packages
```bash
pip install -r requirements.txt
```

### 3. Run Automated Verification Tests
```bash
python tests/test_pipeline.py
```
*(Confirms that all data files, trained models, retrieval matrices, and triage modules are fully functional.)*

### 4. Launch the Streamlit Web Application
```bash
streamlit run app.py
```

The application will automatically open in your default browser at `http://localhost:8501`.

---

## 🎓 MCA Viva & Presentation Defense Guide

### Q1: What problem does HealthSathi solve?
**Answer:** HealthSathi provides instant, verified healthcare information by querying a curated repository of 15,145 medical QA pairs from reputable health agencies. It prevents medical misinformation and immediately triages critical emergencies.

### Q2: Why did you use TF-IDF and Cosine Similarity instead of generic keyword matching?
**Answer:** Simple keyword matching fails on variations in word order, frequency, and document lengths. TF-IDF discounts non-informative common words while weighting distinctive clinical terms (like *Plasmodium*, *platelet*, *glaucoma*). Cosine similarity normalizes vector lengths, measuring the conceptual direction between query and database records.

### Q3: Why did Linear SVC outperform Random Forest?
**Answer:** TF-IDF text representations contain over 12,000 dimensions where each sample has non-zero values for only a handful of words. Decision trees partition feature space parallel to axes, which suffers from the curse of dimensionality in sparse spaces. Linear SVC seeks the maximum-margin hyperplane in high dimensions, which is computationally efficient and resistant to overfitting.

### Q4: How does HealthSathi handle out-of-scope or nonsense queries?
**Answer:** The retrieval engine calculates cosine similarity scores (0% to 100%). If the highest match score is below our empirical confidence threshold (20%), the bot triggers a safe fallback mechanism instead of hallucinating inaccurate clinical advice.
