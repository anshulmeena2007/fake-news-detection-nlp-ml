"""Production-Quality Streamlit Web Application for Fake News Detection.

Features:
- Live News Veracity Analyzer (Headline & Article input with instant classification)
- Real vs. Fake Probability Breakdown & Dynamic Confidence Gauges
- Top Contributing Keyword & Feature Importance Extraction
- Pre-populated Real & Fake News Sample Playground for 1-click testing
- Interactive Model Benchmark & Evaluation Metrics Dashboard
- Dataset & Exploratory Data Analysis (EDA) Gallery
- Architectural Flowchart & Ethical AI Transparency Disclaimers
"""

import json
import logging
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import FIGURES_DIR, METADATA_PATH, METRICS_PATH, MODEL_PATH
from src.predict import DISCLAIMER_TEXT, FakeNewsPredictor

# Page Configuration
st.set_page_config(
    page_title="TruthLens | Fake News Detection using NLP & ML",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #555555;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1.2rem;
        border: 1px solid #e9ecef;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        text-align: center;
    }
    .result-box-real {
        background: linear-gradient(135deg, #e8f8f5 0%, #d4efdf 100%);
        border: 2px solid #27ae60;
        border-radius: 12px;
        padding: 1.5rem;
        color: #196f3d;
        margin-bottom: 1.2rem;
    }
    .result-box-fake {
        background: linear-gradient(135deg, #fdedec 0%, #fadbd8 100%);
        border: 2px solid #c0392b;
        border-radius: 12px;
        padding: 1.5rem;
        color: #922b21;
        margin-bottom: 1.2rem;
    }
    .disclaimer-box {
        background-color: #fff9e6;
        border-left: 5px solid #f39c12;
        padding: 0.9rem 1.2rem;
        border-radius: 4px;
        font-size: 0.88rem;
        color: #7f6000;
        margin-top: 1rem;
    }
    .badge-keyword {
        display: inline-block;
        background-color: #e8eaed;
        color: #202124;
        padding: 4px 10px;
        border-radius: 16px;
        font-size: 0.85rem;
        margin: 3px 4px;
        font-weight: 500;
        border: 1px solid #dadce0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_predictor() -> FakeNewsPredictor:
    """Instantiate and cache the predictor model pipeline."""
    return FakeNewsPredictor(model_path=MODEL_PATH)


@st.cache_data
def load_metrics_and_metadata():
    """Load model evaluation summary and training metadata."""
    metadata, metrics = {}, {}
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return metadata, metrics


def main():
    predictor = get_predictor()
    metadata, metrics = load_metrics_and_metadata()

    # Sidebar Navigation & Details
    with st.sidebar:
        st.markdown("### 📰 TruthLens AI")
        st.caption("Fake News Detection System v1.0")
        st.markdown("---")

        active_model = metadata.get("best_model", "Multinomial Naive Bayes / SVM")
        st.markdown(f"**Active Model:** `{active_model}`")
        st.markdown(f"**Vocab Features:** `{metadata.get('vocab_size', 10000)} n-grams`")
        st.markdown(f"**N-Gram Range:** `(1, 2) Unigram + Bigram`")

        st.markdown("---")
        st.markdown("### 🎯 Quick Navigation")
        app_mode = st.radio(
            "Select Module",
            [
                "🔍 Live News Detector",
                "🧪 Sample News Playground",
                "📊 Model Benchmarks & Metrics",
                "📈 Dataset & EDA Insights",
                "📐 Architecture & Methodology"
            ],
            index=0
        )

        st.markdown("---")
        st.markdown("### 🛡️ Ethical AI Notice")
        st.caption(
            "This application uses statistical Natural Language Processing to detect stylistic, linguistic, "
            "and lexical patterns. It does not replace investigative journalism or fact-checking databases."
        )

    # ---------------------------------------------------------
    # TAB 1: LIVE NEWS DETECTOR
    # ---------------------------------------------------------
    if app_mode == "🔍 Live News Detector":
        st.markdown('<div class="main-header">Fake News Veracity Detector</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Analyze news headlines or full-length articles using production-grade NLP and Machine Learning.</div>',
            unsafe_allow_html=True
        )

        col_input, col_info = st.columns([2.3, 1], gap="large")

        with col_input:
            headline_input = st.text_input(
                "Article Headline (Optional)",
                placeholder="e.g. NASA James Webb Space Telescope discovers water vapor on distant exoplanet"
            )
            article_input = st.text_area(
                "Article Body / Main Content",
                height=220,
                placeholder="Paste the full news article body or statement text here for classification analysis..."
            )

            col_btn, col_clear = st.columns([1, 4])
            with col_btn:
                analyze_clicked = st.button("🚀 Analyze News", type="primary", use_container_width=True)

        with col_info:
            st.markdown("#### 💡 How It Analyzes")
            st.markdown("""
            1. **NLP Cleaning**: Strips HTML, URLs, punctuations, and normalizes casing.
            2. **Tokenization**: Filters English stopwords & applies WordNet lemmatization.
            3. **TF-IDF Vectorization**: Evaluates unigram and bigram contextual weights.
            4. **Probabilistic Classifier**: Computes veracity score and confidence level.
            """)

        # Prediction Output Area
        if analyze_clicked:
            combined_text = f"{headline_input} {article_input}".strip()
            if not combined_text:
                st.warning("⚠️ Please provide at least a headline or article text to perform analysis.")
            else:
                with st.spinner("Processing natural language patterns and evaluating classifier..."):
                    result = predictor.predict(combined_text)

                if result["status"] == "error":
                    st.error(f"❌ {result['message']}")
                else:
                    st.markdown("---")
                    st.markdown("### 🎯 Analysis Verdict")

                    is_real = result["class_index"] == 1
                    verdict_class = "result-box-real" if is_real else "result-box-fake"
                    verdict_icon = "✅" if is_real else "⚠️"
                    verdict_title = result["prediction_label"]

                    st.markdown(f"""
                    <div class="{verdict_class}">
                        <h2 style="margin:0; font-size:1.8rem;">{verdict_icon} Classification: {verdict_title.upper()}</h2>
                        <p style="margin-top:0.4rem; font-size:1.05rem;">
                            Model Confidence: <strong>{result['confidence_score']*100:.1f}%</strong> | 
                            Pattern: <strong>{'Authentic News Journalism' if is_real else 'Deceptive / Sensationalist Content'}</strong>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Probabilities Bar & Metrics
                    col_p1, col_p2, col_p3 = st.columns(3)
                    with col_p1:
                        st.metric(
                            label="Confidence Score",
                            value=f"{result['confidence_score']*100:.1f}%",
                            delta=f"{'High Confidence' if result['confidence_score'] > 0.8 else 'Moderate Confidence'}"
                        )
                    with col_p2:
                        st.metric(
                            label="Real News Probability",
                            value=f"{result['probability_real']*100:.1f}%",
                            delta=f"{'+' if is_real else '-'}{abs(result['probability_real'] - 0.5)*100:.1f}%"
                        )
                    with col_p3:
                        st.metric(
                            label="Fake News Probability",
                            value=f"{result['probability_fake']*100:.1f}%",
                            delta=f"{'+' if not is_real else '-'}{abs(result['probability_fake'] - 0.5)*100:.1f}%"
                        )

                    st.progress(result["probability_real"], text=f"Real ({result['probability_real']:.1%}) vs Fake ({result['probability_fake']:.1%})")

                    # Key Extracted Indicators
                    st.markdown("#### 🔑 Influential Linguistic Features Extracted")
                    if result["top_keywords"]:
                        keywords_html = "".join([
                            f"<span class='badge-keyword'>{k['keyword']} <small style='color:#555;'>({k['tfidf_weight']:.3f})</small></span>"
                            for k in result["top_keywords"]
                        ])
                        st.markdown(keywords_html, unsafe_allow_html=True)
                    else:
                        st.info("No dominant sparse n-grams detected above TF-IDF threshold.")

                    # Preprocessed Text Accordion
                    with st.expander("🔍 View Preprocessed NLP Tokens"):
                        st.code(result["cleaned_text"] or "No tokens extracted.", language="text")

                    # Disclaimer
                    st.markdown(f"""
                    <div class="disclaimer-box">
                        <strong>🛡️ Transparency & AI Ethics Notice:</strong> {result['disclaimer']}
                    </div>
                    """, unsafe_allow_html=True)

    # ---------------------------------------------------------
    # TAB 2: SAMPLE NEWS PLAYGROUND
    # ---------------------------------------------------------
    elif app_mode == "🧪 Sample News Playground":
        st.markdown('<div class="main-header">Sample News Playground</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Select curated authentic and deceptive news examples across various domains to test model behavior in 1-click.</div>',
            unsafe_allow_html=True
        )

        samples = [
            {
                "category": "Science & Space (Real)",
                "expected": "Real",
                "title": "NASA James Webb Space Telescope Discovers Atmospheric Water Vapor on Distant Exoplanet",
                "text": "Astronomers analyzing spectroscopic data collected by the James Webb Space Telescope announced the detection of atmospheric water vapor and carbon dioxide signatures on exoplanet WASP-96b. The peer-reviewed findings, published in the journal Nature, provide unprecedented insights into planetary composition outside our solar system."
            },
            {
                "category": "Science Conspiracy (Fake)",
                "expected": "Fake",
                "title": "SCIENTISTS PANIC: 5G Cell Towers Are Actually Weather Control Lasers Causing Earthquakes",
                "text": "Rogue scientists reveal the dark secret behind 5G cellular installations! They are not telecommunication transmitters at all, but rather high-intensity tectonic lasers designed to trigger artificial tsunamis and mind-control frequencies. Government engineers were spotted wearing silver radiation helmets while installing antennas."
            },
            {
                "category": "Medicine & Healthcare (Real)",
                "expected": "Real",
                "title": "FDA Approves New Targeted Immunotherapy for Advanced Melanoma",
                "text": "The Food and Drug Administration granted regulatory approval for a novel dual-action monoclonal antibody therapy targeting metastatic melanoma. In phase 3 randomized clinical trials involving over 1,200 oncology patients, the therapy demonstrated a statistically significant 38% reduction in disease progression risk."
            },
            {
                "category": "Health Miracle Hoax (Fake)",
                "expected": "Fake",
                "title": "MIRACLE CURE: Eating Lemon Peels Cures All Cancers in 24 Hours, Doctors Hate Him!",
                "text": "Big Pharma is terrified of this one simple secret! Dr. Ronald claims that boiling three lemon peels with baking soda and drinking it at sunrise completely destroys every cancer cell in the human body overnight. Hospital executives have offered billions to keep this revolutionary discovery secret!"
            },
            {
                "category": "Politics & Governance (Real)",
                "expected": "Real",
                "title": "Senate Passes Bipartisan Infrastructure Investment and Jobs Bill",
                "text": "WASHINGTON — The United States Senate passed a historic bipartisan infrastructure bill today with broad support across both major political parties. The legislation allocates substantial federal funding toward repairing deteriorating bridges, upgrading municipal water treatment facilities, modernizing national electrical grids, and expanding high-speed broadband internet access."
            },
            {
                "category": "Political Conspiracy (Fake)",
                "expected": "Fake",
                "title": "SHOCKING PROOF: Secret Global Government Replaced World Leaders with Clones!",
                "text": "Unbelievable leaked documents from an anonymous whistleblower prove that top world politicians are actually synthetic human clones manufactured in underground bunkers. Mainstream media is desperately suppressing this bombshell truth to protect shadowy billionaires who control world finances."
            }
        ]

        selected_sample_idx = st.selectbox(
            "Choose a benchmark sample:",
            range(len(samples)),
            format_func=lambda i: f"[{samples[i]['category']}] {samples[i]['title'][:75]}..."
        )

        sample = samples[selected_sample_idx]

        col_left, col_right = st.columns([1.5, 1], gap="medium")
        with col_left:
            st.text_input("Sample Headline", value=sample["title"], disabled=True)
            st.text_area("Sample Body", value=sample["text"], height=160, disabled=True)
            if st.button("⚡ Test Selected Sample", type="primary"):
                result = predictor.predict(f"{sample['title']} {sample['text']}")
                is_real = result["class_index"] == 1
                box_style = "result-box-real" if is_real else "result-box-fake"
                st.markdown(f"""
                <div class="{box_style}">
                    <h3 style="margin:0;">Predicted: {result['prediction_label']} ({result['confidence_score']*100:.1f}%)</h3>
                    <p style="margin:4px 0 0 0;">Ground Truth Reference: <strong>Likely {sample['expected']}</strong></p>
                </div>
                """, unsafe_allow_html=True)

        with col_right:
            st.markdown("#### 📋 Sample Metadata")
            st.markdown(f"- **Category:** `{sample['category']}`")
            st.markdown(f"- **Expected Category:** `{sample['expected']}`")
            st.markdown(f"- **Word Count:** `{len(sample['text'].split())} words`")
            st.info("Click 'Test Selected Sample' to run the text through the full tokenization, vectorization, and inference pipeline.")

    # ---------------------------------------------------------
    # TAB 3: MODEL BENCHMARKS & METRICS
    # ---------------------------------------------------------
    elif app_mode == "📊 Model Benchmarks & Metrics":
        st.markdown('<div class="main-header">Model Benchmarking & Evaluation Hub</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Comparative evaluation metrics across 4 Machine Learning models with Stratified K-Fold Cross-Validation.</div>',
            unsafe_allow_html=True
        )

        if metrics:
            summary_data = []
            for m_name, m_vals in metrics.items():
                summary_data.append({
                    "Model": m_name,
                    "Accuracy": f"{m_vals.get('accuracy', 0.0):.2%}",
                    "Precision (Real)": f"{m_vals.get('precision_real', 0.0):.2%}",
                    "Recall (Real)": f"{m_vals.get('recall_real', 0.0):.2%}",
                    "F1 Score (Real)": f"{m_vals.get('f1_real', 0.0):.2%}",
                    "Macro F1": f"{m_vals.get('macro_f1', 0.0):.2%}",
                    "Weighted F1": f"{m_vals.get('weighted_f1', 0.0):.2%}",
                })
            df_summary = pd.DataFrame(summary_data)
            st.dataframe(df_summary, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("### 📈 Visual Benchmark Reports")

        col_img1, col_img2 = st.columns(2)
        with col_img1:
            img_path = FIGURES_DIR / "model_comparison_metrics.png"
            if img_path.exists():
                st.image(Image.open(img_path), caption="Model Comparison across Key Metrics", use_container_width=True)
        with col_img2:
            img_path = FIGURES_DIR / "confusion_matrices_comparison.png"
            if img_path.exists():
                st.image(Image.open(img_path), caption="Confusion Matrices Across All Models", use_container_width=True)

        img_roc = FIGURES_DIR / "roc_pr_curves.png"
        if img_roc.exists():
            st.image(Image.open(img_roc), caption="ROC and Precision-Recall Curves", use_container_width=True)

    # ---------------------------------------------------------
    # TAB 4: DATASET & EDA INSIGHTS
    # ---------------------------------------------------------
    elif app_mode == "📈 Dataset & EDA Insights":
        st.markdown('<div class="main-header">Exploratory Data Analysis (EDA)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">In-depth statistical breakdown of dataset class balance, text length distributions, and key linguistic indicators.</div>',
            unsafe_allow_html=True
        )

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            img_dist = FIGURES_DIR / "class_distribution.png"
            if img_dist.exists():
                st.image(Image.open(img_dist), caption="Class Balance Distribution", use_container_width=True)
        with col_d2:
            img_len = FIGURES_DIR / "text_length_distribution.png"
            if img_len.exists():
                st.image(Image.open(img_len), caption="Word Count & Document Length Spread", use_container_width=True)

        img_words = FIGURES_DIR / "top_words_real_vs_fake.png"
        if img_words.exists():
            st.image(Image.open(img_words), caption="Top TF-IDF Term Weights: Authentic vs. Fake News", use_container_width=True)

    # ---------------------------------------------------------
    # TAB 5: ARCHITECTURE & METHODOLOGY
    # ---------------------------------------------------------
    elif app_mode == "📐 Architecture & Methodology":
        st.markdown('<div class="main-header">Architecture & NLP Pipeline</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Detailed overview of system design, text normalization stages, and machine learning components.</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        ```
        Raw News Text (Headline + Body)
                      │
                      ▼
        ┌────────────────────────────────────────┐
        │       NLP Preprocessing Pipeline       │
        │ 1. HTML Unescape & Tag Stripping       │
        │ 2. URL & Email Pattern Removal         │
        │ 3. Lowercase Normalization             │
        │ 4. Non-Alphabetic Character Stripping  │
        │ 5. Stopword Filtering (NLTK + Custom)  │
        │ 6. WordNet Lemmatization               │
        └────────────────────────────────────────┘
                      │
                      ▼
        ┌────────────────────────────────────────┐
        │     Feature Extraction (TF-IDF)        │
        │ • N-Gram Range: (1, 2)                 │
        │ • Max Features: 10,000                 │
        │ • Sublinear Term Frequency Scaling     │
        └────────────────────────────────────────┘
                      │
                      ▼
        ┌────────────────────────────────────────┐
        │       Classification Models            │
        │ • Multinomial Naive Bayes              │
        │ • Calibrated Linear SVM                │
        │ • Logistic Regression                  │
        │ • Random Forest Classifier             │
        └────────────────────────────────────────┘
                      │
                      ▼
        ┌────────────────────────────────────────┐
        │        Inference & Transparency        │
        │ • Predicted Veracity Class             │
        │ • Calibrated Probability Score         │
        │ • Key Feature Contribution Badges      │
        │ • Ethical AI Probabilistic Disclaimer  │
        └────────────────────────────────────────┘
        ```
        """)

        st.markdown("### 🔬 NLP Engineering Principles")
        st.markdown("""
        - **Data Leakage Prevention**: Stratified train/test splits occur strictly before TF-IDF fitting.
        - **Pipeline Serialization**: Text preprocessor, vectorizer, and classifier are packaged into a unified Scikit-Learn `Pipeline`.
        - **Probability Calibration**: Linear SVM models use Platt calibration (`CalibratedClassifierCV`) to output valid probability distributions.
        """)

        st.markdown(f"""
        <div class="disclaimer-box">
            <strong>🛡️ Comprehensive AI Disclaimer:</strong> {DISCLAIMER_TEXT}
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
