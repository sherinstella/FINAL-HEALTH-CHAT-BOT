"""
HealthSathi (स्वास्थ्य साथी) - AI Healthcare Chatbot & Clinical QA System
Streamlit Frontend Application
"""

import os
import sys
import json
import pandas as pd
import streamlit as st

# Setup Project Path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.chatbot import HealthSathiChatbot

# Page Configuration
st.set_page_config(
    page_title="HealthSathi - AI Healthcare Chatbot",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished medical UI
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1b4965;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #495057;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 12px;
        border-left: 4px solid #198754;
        margin-bottom: 10px;
    }
    .stAlert {
        border-radius: 8px;
    }
    .source-badge {
        display: inline-block;
        padding: 3px 10px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #0c5460;
        background-color: #d1ecf1;
        border-radius: 12px;
        margin-right: 6px;
    }
    .category-badge {
        display: inline-block;
        padding: 3px 10px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #155724;
        background-color: #d4edda;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# Cache Bot Initialization
@st.cache_resource(show_spinner="Loading HealthSathi Medical Engine...")
def get_chatbot():
    return HealthSathiChatbot()

bot = get_chatbot()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/caduceus.png", width=70)
    st.markdown("## **HealthSathi**")
    st.caption("AI-Powered Healthcare Question Answering & Triage")
    
    st.markdown("---")
    st.markdown("### 🚨 Emergency Helpline Numbers")
    st.error("""
    - **Ambulance (India):** 108 / 112
    - **National Emergency:** 112
    - **Tele-MANAS (Mental Health):** 14416
    - **US/Canada Emergency:** 911
    """)
    
    st.markdown("---")
    st.markdown("### 🏥 System Specs & Data")
    st.markdown("""
    - **Dataset:** 15,145 Verified QA Records
    - **Sources:** WHO, CDC, MoHFW, NIH, GARD, GHR
    - **Classifier:** Linear SVC (85.37% Accuracy)
    - **Retrieval:** Sublinear TF-IDF + Cosine Sim
    """)

    st.markdown("---")
    st.warning("""
    **Medical Disclaimer:**
    *HealthSathi is an educational academic demonstration. It does not replace professional clinical diagnosis or consultation.*
    """)

# Main Title Header
st.markdown('<div class="main-title">🩺 HealthSathi: AI Healthcare Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Intelligent Clinical QA Retrieval, Medical Specialty Classification & Symptom Triage</div>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "💬 Health Chatbot", 
    "📊 Dataset & EDA", 
    "🤖 Model Comparison & Performance", 
    "🔍 Dataset Explorer"
])

# ==========================================
# TAB 1: HEALTH CHATBOT
# ==========================================
with tab1:
    st.markdown("#### Ask a Healthcare Query")
    st.caption("Type any medical inquiry or click one of the suggested sample questions below.")

    # Quick prompt pills
    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    quick_query = None
    if col_p1.button("🦟 Dengue Symptoms", use_container_width=True):
        quick_query = "What are the symptoms of dengue fever?"
    if col_p2.button("🦠 COVID-19 Isolation", use_container_width=True):
        quick_query = "What should I do if I test positive for COVID-19?"
    if col_p3.button("👁️ Glaucoma Causes", use_container_width=True):
        quick_query = "What causes Glaucoma?"
    if col_p4.button("💊 Malaria Treatment", use_container_width=True):
        quick_query = "How is malaria treated?"

    # Session State for Chat History
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Namaste! I am HealthSathi**, your intelligent medical assistant. "
                    "You can ask me questions about symptoms, disease causes, prevention, "
                    "or treatments across infectious diseases, oncology, neurology, and genetics.\n\n"
                    "*How can I assist you today?*"
                ),
                "metadata": None
            }
        ]

    # Clear chat button
    c_clear, _ = st.columns([1, 5])
    with c_clear:
        if st.button("🗑️ Clear History", key="clear_chat"):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "👋 Chat history cleared. How can I help you?",
                    "metadata": None
                }
            ]
            st.rerun()

    # Display Existing Messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("metadata"):
                meta = msg["metadata"]
                if meta.get("confidence", 0) > 0 and not meta.get("is_emergency"):
                    col_m1, col_m2, col_m3 = st.columns([1.5, 2, 2])
                    with col_m1:
                        st.metric("Match Confidence", f"{meta['confidence']:.1f}%")
                    with col_m2:
                        st.markdown(f"**Source:** `{meta['source']}`")
                        st.markdown(f"**Focus Area:** `{meta['focus_area']}`")
                    with col_m3:
                        st.markdown(f"**Specialty:** `{meta['predicted_specialty']}`")

    # Chat Input
    user_input = st.chat_input("Ask a question about symptoms, diseases, diagnosis, treatments...") or quick_query

    if user_input:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Get bot response
        with st.spinner("Analyzing clinical database..."):
            response = bot.respond(user_input)

        # Append assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": response["answer"],
            "metadata": response
        })

        with st.chat_message("assistant"):
            st.markdown(response["answer"])
            if response.get("confidence", 0) > 0 and not response.get("is_emergency"):
                col_m1, col_m2, col_m3 = st.columns([1.5, 2, 2])
                with col_m1:
                    st.metric("Match Confidence", f"{response['confidence']:.1f}%")
                with col_m2:
                    st.markdown(f"**Source:** `{response['source']}`")
                    st.markdown(f"**Focus Area:** `{response['focus_area']}`")
                with col_m3:
                    st.markdown(f"**Specialty:** `{response['predicted_specialty']}`")

            # Show related questions if any
            if response.get("related_matches"):
                with st.expander("🔗 Related Medical Questions"):
                    for rel in response["related_matches"]:
                        st.markdown(f"- **{rel['matched_question']}** (Confidence: {rel['confidence_percent']}%, Source: {rel['source']})")
                        st.caption(f"{rel['answer'][:200]}...")

# ==========================================
# TAB 2: DATASET & EDA
# ==========================================
with tab2:
    st.markdown("### 📊 Exploratory Data Analysis & Healthcare Insights")
    st.write("Exploration of the curated 15,145 medical QA dataset aggregated from global and national health institutes.")

    # High Level Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Verified QA Pairs", "15,145")
    m2.metric("Distinct Medical Conditions", "5,126")
    m3.metric("Authoritative Sources", "12")
    m4.metric("Medical Categories", "11")

    st.markdown("---")
    eda_col1, eda_col2 = st.columns(2)
    
    with eda_col1:
        if os.path.exists("plots/source_distribution.png"):
            st.image("plots/source_distribution.png", caption="Distribution of Records by Authoritative Health Source", use_container_width=True)
        if os.path.exists("plots/question_word_distribution.png"):
            st.image("plots/question_word_distribution.png", caption="Question Word Count Distribution", use_container_width=True)
        if os.path.exists("plots/most_common_words.png"):
            st.image("plots/most_common_words.png", caption="Top 20 Frequent Clinical Keywords", use_container_width=True)

    with eda_col2:
        if os.path.exists("plots/category_distribution.png"):
            st.image("plots/category_distribution.png", caption="Distribution of Medical Specialty Categories", use_container_width=True)
        if os.path.exists("plots/top_focus_areas.png"):
            st.image("plots/top_focus_areas.png", caption="Top Specific Healthcare Focus Areas", use_container_width=True)
        if os.path.exists("plots/answer_length_distribution.png"):
            st.image("plots/answer_length_distribution.png", caption="Answer Word Count Distribution", use_container_width=True)

# ==========================================
# TAB 3: MODEL COMPARISON & PERFORMANCE
# ==========================================
with tab3:
    st.markdown("### 🤖 Machine Learning Model Benchmarking")
    st.write("Empirical comparison of 4 algorithms on multi-class medical specialty domain classification.")

    metrics_path = "models/model_metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)

        table_rows = []
        for model_name, data in metrics_data.items():
            table_rows.append({
                "Algorithm": model_name,
                "Accuracy (%)": f"{data['Accuracy'] * 100:.2f}%",
                "Precision (Weighted)": f"{data['Precision (Weighted)'] * 100:.2f}%",
                "Recall (Weighted)": f"{data['Recall (Weighted)'] * 100:.2f}%",
                "F1-Score (Weighted)": f"{data['F1-Score (Weighted)'] * 100:.2f}%",
                "F1-Score (Macro)": f"{data['F1-Score (Macro)'] * 100:.2f}%",
                "Training Time (s)": f"{data['Training Time (s)']:.3f}s"
            })
        
        comp_df = pd.DataFrame(table_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.success("""
        🏆 **Champion Model: Linear Support Vector Classifier (Linear SVC)**
        - **Accuracy:** 85.37% | **Weighted F1-Score:** 85.22%
        - **Why Linear SVC excels:** Medical text vectorization yields a high-dimensional sparse TF-IDF space (12,000 features). Margin-maximizing linear hyperplanes are mathematically optimal for sparse text categorization, outperforming tree ensembles and naive independence assumptions.
        """)

        mc_col1, mc_col2 = st.columns(2)
        with mc_col1:
            if os.path.exists("plots/model_comparison.png"):
                st.image("plots/model_comparison.png", caption="Comparative Performance: Accuracy & F1-Score", use_container_width=True)
        with mc_col2:
            if os.path.exists("plots/confusion_matrix.png"):
                st.image("plots/confusion_matrix.png", caption="Confusion Matrix of Linear SVC on Test Set", use_container_width=True)

    else:
        st.info("Metrics not found. Please run model_trainer.py to generate benchmarks.")

# ==========================================
# TAB 4: DATASET EXPLORER
# ==========================================
with tab4:
    st.markdown("### 🔍 Dataset Explorer")
    st.write("Browse and filter the curated medical QA records.")

    cleaned_csv = "data/healthsathi_cleaned.csv"
    if os.path.exists(cleaned_csv):
        df_display = pd.read_csv(cleaned_csv)
        
        c_filter1, c_filter2, c_filter3 = st.columns(3)
        with c_filter1:
            all_sources = ["All"] + sorted(df_display['source'].unique().tolist())
            selected_source = st.selectbox("Filter by Source:", all_sources)
        with c_filter2:
            all_cats = ["All"] + sorted(df_display['medical_category'].unique().tolist())
            selected_cat = st.selectbox("Filter by Medical Category:", all_cats)
        with c_filter3:
            search_term = st.text_input("Search in Questions:", "")

        filtered_df = df_display.copy()
        if selected_source != "All":
            filtered_df = filtered_df[filtered_df['source'] == selected_source]
        if selected_cat != "All":
            filtered_df = filtered_df[filtered_df['medical_category'] == selected_cat]
        if search_term.strip():
            filtered_df = filtered_df[filtered_df['question'].str.contains(search_term, case=False, na=False)]

        st.caption(f"Showing {min(len(filtered_df), 100)} of {len(filtered_df)} matching records.")
        st.dataframe(
            filtered_df[['question', 'focus_area', 'medical_category', 'source', 'answer']].head(100),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Cleaned dataset not found.")
