# SMS Spam Detection using Machine Learning

A Natural Language Processing (NLP) and Machine Learning project built in Google Colab to classify SMS messages as **Spam** or **Ham** (legitimate) using TF-IDF vectorization and supervised classification algorithms.

---

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Model Comparison & Results](#model-comparison--results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Technologies Used](#technologies-used)

---

## Overview
Unwanted promotional and fraudulent SMS messages are a common nuisance and security risk. This project builds an automated text classification pipeline that preprocesses raw SMS texts, converts them into numerical TF-IDF features (unigrams and bigrams), and compares multiple classifiers to identify spam messages accurately.

---

## Dataset
- **File:** `spam_sms.csv`
- **Raw Records:** 5,572 SMS messages (`4,825` Ham, `747` Spam)
- **Cleaned Records (after removing null & duplicate entries):** 5,169 unique messages
- **Columns:**
  - `v1` (renamed to `label`): Target class (`ham` or `spam`)
  - `v2` (renamed to `message`): Raw SMS text content

---

## Methodology
1. **Data Cleaning:** Dropped missing values and duplicate SMS records; mapped labels (`ham` → `0`, `spam` → `1`).
2. **Train-Test Split:** Stratified 80/20 split (`4,135` training samples, `1,034` test samples) to preserve class distribution.
3. **Feature Extraction:** `TfidfVectorizer` with lowercase normalization, English stop-word removal, `(1, 2)` n-gram range, and `max_features=5000`.
4. **Model Training & Evaluation:** Trained and evaluated three classifiers inside `scikit-learn` Pipelines using Accuracy, Spam Precision, Spam Recall, and Spam F1-Score.

---

## Model Comparison & Results

Evaluated on the held-out test set (`1,034` messages: `903` Ham, `131` Spam):

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **LinearSVC** | **97.97%** | 97.41% | **86.26%** | **91.50%** |
| **Multinomial Naive Bayes** (`alpha=0.5`) | 97.68% | **99.08%** | 82.44% | 90.00% |
| **Logistic Regression** | 95.74% | 98.88% | 67.18% | 80.00% |

### Key Takeaways
- **LinearSVC** achieved the highest overall accuracy (**97.97%**) and best Spam F1-score (**91.50%**), catching **113 out of 131** spam messages in the test set.
- **Multinomial Naive Bayes** achieved the highest Spam Precision (**99.08%**), producing only 1 false positive while maintaining strong overall accuracy (**97.68%**).

---

## Project Structure
```text
├── SMS_Spam_Detection.ipynb   # Google Colab / Jupyter Notebook with full code
├── spam_sms.csv               # SMS dataset
└── README.md                  # Project documentation
