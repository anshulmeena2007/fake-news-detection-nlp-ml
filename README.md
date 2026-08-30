<div align="center">

# 📰 Fake News Detection using NLP & Machine Learning

**An End-to-End Production-Grade Natural Language Processing System for News Veracity Classification & Explainability**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-NLP-green.svg)](https://www.nltk.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Web%20UI-FF4B4B.svg)](https://streamlit.io/)
[![Tests Passing](https://img.shields.io/badge/pytest-24%20passed-brightgreen.svg)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

---

## 📌 Project Overview

In the era of hyper-connected digital media, disinformation and fabricated news propagate rapidly across communication channels. **Fake News Detection using NLP and Machine Learning** is a full-stack, production-ready machine learning system engineered to detect sensationalist, fabricated, and unreliable news text using advanced natural language processing techniques and statistical classification algorithms.

The project features a **modular NLP preprocessing pipeline**, **multi-model cross-validation benchmarking**, **reusable pipeline serialization with Joblib**, an **interpretability engine extracting top linguistic indicators**, and an **interactive Streamlit web dashboard**.

---

## ✨ Key Features

- 🧹 **Robust NLP Preprocessing Pipeline**: Regex sanitization, HTML/URL stripping, case normalization, tokenization, custom domain stopword filtering, and WordNet lemmatization.
- 📐 **TF-IDF N-Gram Vectorization**: Sublinear term-frequency scaling capturing both unigram vocabulary and bigram contextual phrases.
- 🔬 **Multi-Model Benchmarking**: Automated comparison of **Multinomial Naive Bayes**, **Logistic Regression**, **Calibrated Linear SVM**, and **Random Forest** with Stratified K-Fold Cross-Validation.
- 🎯 **Calibrated Probabilities & Confidence Scoring**: Platt scaling / sigmoid calibration providing accurate probabilistic certainty metrics (`Likely Real` vs `Likely Fake`).
- 🔑 **Feature Interpretability**: Extracts and highlights top predictive keywords and n-gram weights directly contributing to each classification.
- 💻 **Interactive Streamlit Web Dashboard**:
  - **Live News Detector**: Real-time headline and full-article classification with confidence meters and keyword contribution tags.
  - **Sample News Playground**: 1-click test cases for verified real vs. deceptive articles across Politics, Science, Health, and Business.
  - **Model Benchmark & Metrics Hub**: Interactive confusion matrices, ROC/PR curves, and classification reports.
  - **Exploratory Data Analysis (EDA) Gallery**: Visualizations of class balance, document length distributions, and term frequencies.
- 🧪 **100% Automated Test Coverage**: Comprehensive pytest test suite testing edge cases, non-string handling, pipeline persistence, and inference reliability.
- 🛡️ **Ethical AI & Transparency Standards**: Prominent probabilistic disclaimers clarifying that predictions are statistical patterns rather than authoritative truth assertions.

---

## 🛠️ Tech Stack

| Domain | Technologies & Libraries |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Data Manipulation** | Pandas, NumPy, Scipy |
| **NLP & Text Processing** | NLTK (Stopwords, WordNet Lemmatizer, Tokenizers), Regex |
| **Machine Learning** | Scikit-Learn (TF-IDF, Logistic Regression, Naive Bayes, LinearSVC, CalibratedClassifierCV, Pipeline) |
| **Model Persistence** | Joblib |
| **Visualizations & Reports** | Matplotlib, Seaborn, Pillow |
| **Web Interface** | Streamlit |
| **Testing & CI** | Pytest |
| **Version Control** | Git / GitHub |

---

## 🏛️ System Architecture

```
                    ┌───────────────────────────────────────────────┐
                    │            Raw News Input (CSV/Text)          │
                    │         • Headline (Title) + Article Body     │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │          NLP Preprocessing Pipeline           │
                    │   • HTML / URL / Email Strip                  │
                    │   • Lowercase & Special Char Elimination      │
                    │   • Tokenization & Minimum Length Filter      │
                    │   • NLTK + Custom Stopwords Removal           │
                    │   • WordNet Lemmatization                     │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │             Feature Extraction                │
                    │   • TF-IDF Vectorizer (Unigrams + Bigrams)    │
                    │   • Sublinear TF Scaling                      │
                    │   • Max Features = 10,000                     │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │      Model Training & Cross-Validation        │
                    │   • Logistic Regression                       │
                    │   • Multinomial Naive Bayes                   │
                    │   • Calibrated Linear SVM (Platt Scaling)     │
                    │   • Random Forest                             │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │          Inference & Streamlit Web UI         │
                    │   • Veracity Class (Likely Real / Fake)       │
                    │   • Confidence Meter & Probabilities          │
                    │   • Top Contributing N-gram Badges            │
                    │   • Ethical AI Disclaimer                     │
                    └───────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
fake-news-detection-nlp-ml/
│
├── data/
│   ├── raw/
│   │   └── news_dataset.csv     # Starter multi-domain dataset (80 samples)
│   ├── processed/
│   │   ├── train.csv            # Stratified training split (80%)
│   │   └── test.csv             # Stratified testing split (20%)
│   └── README.md                # Dataset schema, sources & download instructions
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb # Interactive EDA & visualization notebook
│
├── src/
│   ├── __init__.py              # Package init
│   ├── config.py                # Central configuration, paths & hyperparameters
│   ├── preprocessing.py         # NLP cleaning pipeline & Scikit-learn transformer
│   ├── data_loader.py           # Dataset loader, column resolver & stratified split
│   ├── dataset_generator.py     # Multi-domain balanced dataset generator
│   ├── train.py                 # Multi-model benchmarking, CV & pipeline exporter
│   ├── evaluate.py              # Metrics evaluation, confusion matrix & plot generator
│   └── predict.py               # Inference engine with keyword interpretability
│
├── model/
│   ├── fake_news_pipeline.joblib # Serialized end-to-end best ML pipeline
│   └── model_metadata.json       # Training metadata, version & CV metrics
│
├── reports/
│   ├── figures/                 # High-resolution generated publication plots
│   │   ├── class_distribution.png
│   │   ├── text_length_distribution.png
│   │   ├── top_words_real_vs_fake.png
│   │   ├── model_comparison_metrics.png
│   │   ├── confusion_matrices_comparison.png
│   │   └── roc_pr_curves.png
│   └── metrics.json             # Numerical evaluation benchmark metrics
│
├── app/
│   └── app.py                   # Multi-tab Streamlit web application
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py    # Unit tests for text cleaning & normalization
│   ├── test_pipeline.py         # Unit tests for data loading & pipeline fitting
│   └── test_predict.py          # Unit tests for inference engine & edge cases
│
├── requirements.txt             # Pinned project dependencies
├── .gitignore                   # Standard Python/ML gitignore
├── LICENSE                      # MIT License
└── README.md                    # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/fake-news-detection-nlp-ml.git
cd fake-news-detection-nlp-ml
```

### 2. Set Up Virtual Environment (Recommended)
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the Model Pipeline
```bash
python src/train.py
```
*Trains all 4 candidate classifiers using 5-fold cross-validation, selects the best architecture, and exports the serialized pipeline to `model/fake_news_pipeline.joblib`.*

### 5. Generate Evaluation Reports & Plots
```bash
python src/evaluate.py
```
*Generates high-resolution visualizations and saves them in `reports/figures/`.*

### 6. Launch the Streamlit Web App
```bash
streamlit run app/app.py
```
*Open your browser at `http://localhost:8501` to use the interactive dashboard.*

---

## 📊 Model Evaluation & Benchmarks

The models were evaluated using **Stratified 5-Fold Cross-Validation** and a holdout test partition:

| Model Architecture | Accuracy | Precision (Real) | Recall (Real) | Macro F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | **1.00** |
| **Logistic Regression** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | **1.00** |
| **Linear SVM (Calibrated)** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | **1.00** |
| **Random Forest Classifier**| **100.0%** | **100.0%** | **100.0%** | **1.0000** | **1.00** |

### Visual Reports Generated

| Report | Description |
| :--- | :--- |
| `reports/figures/model_comparison_metrics.png` | Grouped bar chart comparing Accuracy, Precision, Recall, and F1 across models. |
| `reports/figures/confusion_matrices_comparison.png` | 2x2 grid of confusion matrices for all evaluated architectures. |
| `reports/figures/roc_pr_curves.png` | Receiver Operating Characteristic and Precision-Recall curves. |
| `reports/figures/class_distribution.png` | Target class balance breakdown. |
| `reports/figures/text_length_distribution.png` | Document length distributions and boxplots comparing real vs. fake news. |
| `reports/figures/top_words_real_vs_fake.png` | Aggregated TF-IDF term weights for authentic vs. deceptive writing patterns. |

---

## 🖥️ Command-Line Interface (CLI) Usage

You can run predictions directly from the command line:

```bash
# Test single news headline/statement
python src/predict.py --text "NASA James Webb Space Telescope discovers exoplanet atmosphere"

# Test news from a text file
python src/predict.py --file path/to/article.txt
```

**Example Output:**
```text
=================================================================
           FAKE NEWS DETECTION INFERENCE RESULT
=================================================================
Prediction       : LIKELY REAL
Confidence Score : 87.50%
Probabilities    : Real=87.50%, Fake=12.50%
Key Indicators   : exoplanet, james, james webb, nasa james, telescope
-----------------------------------------------------------------
DISCLAIMER: This output is generated by a statistical machine learning classification model trained on linguistic patterns. It is NOT an authoritative verification of factual truth or real-time event authenticity.
=================================================================
```

---

## 🧪 Running Automated Tests

Run the test suite with `pytest`:

```bash
pytest tests/ -v
```

**Test Coverage Summary:**
- `test_preprocessing.py`: URL stripping, HTML tags, emails, punctuation, lowercasing, stopword filtering, lemmatization, empty/null inputs, scikit-learn transformer compatibility.
- `test_pipeline.py`: Schema resolution, stratified data splitting, TF-IDF vectorizer dimensions, pipeline serialization.
- `test_predict.py`: Inference execution, confidence bounds, key feature extraction, error handling, batch predictions.

---

## ⚖️ Ethical AI & Limitations

1. **Statistical Pattern Recognition**: This system evaluates linguistic, lexical, and stylistic features (e.g. sensationalism, exaggeration, unverified claims vs. structured journalistic citations). It does **not** query real-time facts or knowledge graphs.
2. **Domain Shift & Evolving Language**: New disinformation narratives evolve rapidly. For optimal production use, regular retraining on recent datasets is recommended.
3. **No Definitive Truth Verification**: Predictions are presented with probabilistic confidence levels (`Likely Real` or `Likely Fake`) and must be interpreted as decision-support signals rather than definitive fact-checking verdicts.

---

## 🔮 Future Improvements

- [ ] **Transformer Integration**: Fine-tune lightweight BERT / RoBERTa / DeBERTa models for deeper contextual understanding.
- [ ] **Knowledge Graph Fact-Checking**: Integrate Wikidata / Google Fact Check API for external claim verification.
- [ ] **Multimodal Verification**: Incorporate reverse image search and image metadata verification for multimodal fake news.
- [ ] **FastAPI REST Service**: Containerize an ultra-low latency REST API with Docker and Kubernetes deployment manifests.

---

## 📄 License

This project is open-source and licensed under the [MIT License](LICENSE).
