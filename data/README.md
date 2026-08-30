# Dataset Documentation & Usage Guide

## 1. Overview

This directory contains datasets used for training and evaluating the **Fake News Detection** Natural Language Processing and Machine Learning pipeline.

The pipeline is engineered to accept standard CSV datasets containing news headlines, article body text, and classification labels.

---

## 2. Directory Structure

```
data/
├── raw/
│   └── news_dataset.csv     # Raw dataset (starter benchmark / imported CSV)
├── processed/
│   ├── train.csv            # Stratified training split (80%)
│   └── test.csv             # Stratified test split (20%)
└── README.md                # This documentation file
```

---

## 3. Dataset Schema & Column Requirements

The data loader automatically resolves heterogeneous column naming conventions across public datasets.

| Logical Field | Supported Column Aliases in CSV | Data Type | Description |
| :--- | :--- | :--- | :--- |
| **Headline** | `title`, `headline` | String | Title or headline of the news story (optional if text is present). |
| **Article Body** | `text`, `content`, `article`, `body`, `statement` | String | Full text or main statement of the news article. |
| **Class Label** | `label`, `class`, `target`, `category` | Integer / String | Target classification label (see mapping below). |

### Label Normalization

The preprocessing engine normalizes various ground truth representations into a binary format:

- **Class `1` (`Likely Real`)**: `1`, `"real"`, `"REAL"`, `"true"`, `"factual"`, `"reliable"`
- **Class `0` (`Likely Fake`)**: `0`, `"fake"`, `"FAKE"`, `"false"`, `"unreliable"`, `"hoax"`, `"satire"`

---

## 4. Curated Starter Dataset

The repository includes a curated multi-domain starter dataset (`data/raw/news_dataset.csv`) spanning:
- **Politics & Governance** (Legislative votes, budget audits vs. political conspiracy theories)
- **Science & Technology** (NASA exoplanet discoveries, semiconductor fabrication vs. 5G myths)
- **Health & Medicine** (Peer-reviewed clinical trials, WHO reports vs. miracle cure hoaxes)
- **Business & Finance** (Interest rate policies, trade statistics vs. get-rich-quick crypto schemes)
- **Climate & Environment** (IPCC reports, renewable energy installations vs. weather-control claims)
- **World News & Diplomacy** (UN treaties, international summits vs. tabloid fiction)

To regenerate or reset the starter dataset:
```bash
python src/dataset_generator.py
```

---

## 5. Using External Large Datasets

You can easily train the pipeline on large-scale public fake news benchmark datasets:

### A. Kaggle Fake News Dataset (20,800 articles)
1. Download from Kaggle: [Fake News (Kaggle)](https://www.kaggle.com/c/fake-news/data)
2. Extract `train.csv` and rename/copy it to: `data/raw/news_dataset.csv`
3. Run model training:
   ```bash
   python src/train.py
   ```

### B. ISOT Fake News Dataset (44,898 articles)
1. Download from University of Victoria: [ISOT Fake News Dataset](https://www.uvic.ca/engineering/ece/isot/datasets/fake-news/index.php)
2. Combine `True.csv` (label=1) and `Fake.csv` (label=0) into `data/raw/news_dataset.csv`.
3. Run model training:
   ```bash
   python src/train.py
   ```

### C. WELFake Dataset (72,134 articles)
1. Download from IEEE Dataport or Kaggle: [WELFake Dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)
2. Place `WELFake_Dataset.csv` as `data/raw/news_dataset.csv`.
3. Run model training:
   ```bash
   python src/train.py
   ```

---

## 6. Machine Learning Disclaimer

> [!IMPORTANT]
> **Ethical AI Notice**: This model performs statistical linguistic pattern classification based on training distributions. It does not verify real-time facts or consult knowledge graphs. Predictions must be interpreted as machine-learning probabilistic estimations and should not be used as authoritative verification of factual truth.
