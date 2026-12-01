"""
HealthSathi - Exploratory Data Analysis (EDA)
Generates high-resolution statistical visualizations of the healthcare dataset.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import Counter

# Set aesthetic styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.autolayout'] = True

def generate_eda_visualizations(
    csv_path: str = "data/healthsathi_cleaned.csv",
    output_dir: str = "plots"
):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Loading data from {csv_path} for EDA...")
    df = pd.read_csv(csv_path)

    # 1. Source Distribution
    print("Generating 1. Source Distribution plot...")
    plt.figure(figsize=(10, 6))
    source_counts = df['source'].value_counts()
    ax = sns.barplot(x=source_counts.values, y=source_counts.index, palette="viridis")
    plt.title("Distribution of Medical Records by Authoritative Health Source", fontsize=14, weight='bold', pad=15)
    plt.xlabel("Number of QA Pairs", fontsize=12)
    plt.ylabel("Data Source", fontsize=12)
    for i, v in enumerate(source_counts.values):
        ax.text(v + 50, i, f"{v:,}", va='center', fontsize=10, weight='semibold')
    plt.xlim(0, max(source_counts.values) * 1.15)
    plt.savefig(os.path.join(output_dir, "source_distribution.png"), dpi=300)
    plt.close()

    # 2. Medical Category Distribution
    print("Generating 2. Medical Category Distribution plot...")
    plt.figure(figsize=(11, 6))
    cat_counts = df['medical_category'].value_counts()
    ax = sns.barplot(x=cat_counts.values, y=cat_counts.index, palette="mako")
    plt.title("Distribution of Medical Specialty Categories", fontsize=14, weight='bold', pad=15)
    plt.xlabel("Number of Questions", fontsize=12)
    plt.ylabel("Medical Category", fontsize=12)
    for i, v in enumerate(cat_counts.values):
        ax.text(v + 50, i, f"{v:,}", va='center', fontsize=10, weight='semibold')
    plt.xlim(0, max(cat_counts.values) * 1.15)
    plt.savefig(os.path.join(output_dir, "category_distribution.png"), dpi=300)
    plt.close()

    # 3. Top Focus Areas / Diseases
    print("Generating 3. Top Focus Areas plot...")
    plt.figure(figsize=(10, 6))
    top_fa = df['focus_area'].value_counts().head(15)
    ax = sns.barplot(x=top_fa.values, y=top_fa.index, palette="rocket")
    plt.title("Top Specific Healthcare Focus Areas (Diseases & Conditions)", fontsize=14, weight='bold', pad=15)
    plt.xlabel("Number of QA Records", fontsize=12)
    plt.ylabel("Focus Area / Condition", fontsize=12)
    for i, v in enumerate(top_fa.values):
        ax.text(v + 0.5, i, str(v), va='center', fontsize=10, weight='semibold')
    plt.xlim(0, max(top_fa.values) * 1.12)
    plt.savefig(os.path.join(output_dir, "top_focus_areas.png"), dpi=300)
    plt.close()

    # 4. Question Word Count Distribution
    print("Generating 4. Question Word Count Distribution plot...")
    plt.figure(figsize=(9, 5))
    sns.histplot(df['question_word_count'], bins=25, kde=True, color="#2b5c8f")
    median_q = df['question_word_count'].median()
    plt.axvline(median_q, color='red', linestyle='--', linewidth=1.5, label=f'Median: {median_q:.0f} words')
    plt.title("Question Word Count Distribution", fontsize=14, weight='bold', pad=15)
    plt.xlabel("Number of Words per Question", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.legend(fontsize=11)
    plt.savefig(os.path.join(output_dir, "question_word_distribution.png"), dpi=300)
    plt.close()

    # 5. Answer Word Count Distribution (Log scale or capped at 95th percentile for clear readability)
    print("Generating 5. Answer Word Count Distribution plot...")
    plt.figure(figsize=(9, 5))
    capped_a = df['answer_word_count'][df['answer_word_count'] <= df['answer_word_count'].quantile(0.95)]
    sns.histplot(capped_a, bins=35, kde=True, color="#2a9d8f")
    median_a = df['answer_word_count'].median()
    plt.axvline(median_a, color='red', linestyle='--', linewidth=1.5, label=f'Median: {median_a:.0f} words')
    plt.title("Answer Word Count Distribution (95% Percentile View)", fontsize=14, weight='bold', pad=15)
    plt.xlabel("Number of Words per Answer", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.legend(fontsize=11)
    plt.savefig(os.path.join(output_dir, "answer_length_distribution.png"), dpi=300)
    plt.close()

    # 6. Most Frequent Medical Keywords in Questions
    print("Generating 6. Top Medical Keywords plot...")
    words = []
    for q in df['cleaned_question'].dropna():
        words.extend(q.split())
    common_words = Counter(words).most_common(20)
    word_df = pd.DataFrame(common_words, columns=['Word', 'Count'])

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x='Count', y='Word', data=word_df, palette="crest")
    plt.title("Top 20 Frequent Clinical Keywords in Questions", fontsize=14, weight='bold', pad=15)
    plt.xlabel("Occurrences", fontsize=12)
    plt.ylabel("Keyword", fontsize=12)
    for i, v in enumerate(word_df['Count']):
        ax.text(v + 50, i, f"{v:,}", va='center', fontsize=9, weight='semibold')
    plt.xlim(0, max(word_df['Count']) * 1.15)
    plt.savefig(os.path.join(output_dir, "most_common_words.png"), dpi=300)
    plt.close()

    print(f"All EDA visualizations generated and saved in {output_dir}/")

if __name__ == "__main__":
    generate_eda_visualizations()
