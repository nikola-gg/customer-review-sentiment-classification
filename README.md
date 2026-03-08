# Customer Review Sentiment Classification (NLP)

A machine learning project that predicts **negative, neutral, or positive sentiment** from customer reviews using classical Natural Language Processing techniques.

**Key highlights**

- Built an end-to-end NLP pipeline for sentiment classification  
- Compared **Logistic Regression, Linear SVM, and Random Forest** models  
- Achieved **~84% accuracy** using Logistic Regression  
- Analyzed **feature importance and model errors** to interpret predictions  
- Investigated the effect of **class imbalance and class weighting**

---

# Project Overview

Customer reviews contain valuable information about user satisfaction, but manually analyzing thousands of reviews is impractical.

This project builds a machine learning pipeline that automatically classifies review sentiment into **negative, neutral, or positive categories**.

The workflow includes:

- text preprocessing and cleaning
- feature extraction using **CountVectorizer**
- training and comparing multiple classification models
- evaluating performance using classification metrics
- analyzing model behaviour through feature importance and error analysis

---

# Tech Stack

- Python  
- pandas  
- numpy  
- scikit-learn  
- matplotlib  

---

# Skills Demonstrated

- Natural Language Processing (NLP)  
- Text preprocessing and cleaning  
- Feature extraction with **CountVectorizer (n-grams)**  
- Machine learning model comparison  
- Classification evaluation (Precision, Recall, F1-score)  
- Confusion matrix analysis  
- Error analysis and model interpretation  
- Handling **class imbalance**

---

# Dataset

https://www.kaggle.com/datasets/arushchillar/disneyland-reviews

The dataset contains customer reviews from Disneyland with associated **star ratings (1–5)**.

For this project, the ratings are mapped to sentiment classes:

- **1–2 → negative**
- **3 → neutral**
- **4–5 → positive**

This creates a **three-class sentiment classification problem**.

The dataset contains **~42,000 reviews**.

---

# Methodology

## 1. Text preprocessing

- Lowercased all text
- Removed punctuation
- Removed English stopwords
- Created a cleaned review column used for modeling

## 2. Feature extraction

Text was converted into numerical features using **CountVectorizer** with:

- unigram and bigram features
- rare token filtering
- removal of extremely frequent tokens

This produces a **high-dimensional sparse feature representation** of the reviews.

## 3. Train/Test split

The dataset was split into:

- **80% training**
- **20% testing**

Stratified sampling was used to preserve the sentiment class distribution.

## 4. Model training

Three classification models were trained and compared:

- Logistic Regression
- Linear Support Vector Machine (Linear SVM)
- Random Forest

## 5. Model evaluation

Model performance was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices

Additional analysis included:

- inspection of most influential features
- analysis of confidently predicted reviews
- error analysis for misclassified examples

## 6. Class imbalance handling

Because positive reviews dominate the dataset, models were retrained using:

`class_weight="balanced"`

to evaluate how class rebalancing affects minority sentiment detection.

---

# Results

Logistic Regression achieved the best performance:

**Accuracy ≈ 84%**

Key observations:

- Linear models perform best on sparse text features
- Random Forest struggles with high-dimensional text representations
- Neutral sentiment is the hardest class to predict
- Class weighting improves recall for minority classes

---

# Repository Structure

```text
├── README.md
├── requirements.txt
├── notebooks
│   └── customer_review_sentiment_classification.ipynb
└── data
    └── DisneylandReviews.csv (download separately)
```

---

# How to Run

1. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:
```bash
.\.venv\Scripts\activate
```

macOS / Linux:
```bash
source .venv/bin/activate
```

2. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Download the dataset from Kaggle and place it in:

```
data/DisneylandReviews.csv
```

4. Run the notebook:

```bash
jupyter notebook notebooks/customer_review_sentiment_classification.ipynb
```

Then select:

```
Kernel → Restart & Run All
```

to reproduce the full analysis.