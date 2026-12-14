# Emotion Detection from Text

A Natural Language Processing (NLP) project for multi-class emotion detection from tweets (13 emotion classes), implementing text preprocessing, Bigram N-gram language modeling, three classic feature extraction techniques, and supervised machine learning classification.

---

## 1. Project Overview

This submission implements the complete end-to-end NLP workflow across two project stages:
1. **Stage 1 — Preprocessing & N-gram Language Modeling:** Clean raw tweets and compute Bigram sequence probabilities under the Markov assumption using Maximum Likelihood Estimation (MLE).
2. **Stage 2 — Feature Extraction & Machine Learning Classification:** Extract Binary Encoding, Bag of Words (Counting), and TF-IDF representations, train Multinomial Naive Bayes and Logistic Regression classifiers, and evaluate all six combinations with Accuracy, Precision, Recall, F1-score, Classification Reports, and 13×13 Confusion Matrices.

---

## 2. Dataset

- **Source:** [Emotion Detection from Text – Kaggle](https://www.kaggle.com/datasets/pashupatigupta/emotion-detection-from-text) (`tweet_emotions/tweet_emotions.csv`)
- **Size:** 40,000 raw tweets → **39,645** non-empty cleaned tweets (`tweets_clean.csv`) after removing missing/duplicate texts and empty post-cleaning rows.
- **Target Classes (13 emotions):** `anger`, `boredom`, `empty`, `enthusiasm`, `fun`, `happiness`, `hate`, `love`, `neutral`, `relief`, `sadness`, `surprise`, `worry`.

---

## 3. Text Preprocessing (`preprocessing.py`)

`preprocessing.py` loads `tweet_emotions/tweet_emotions.csv` and applies:
1. Removing missing and duplicate `content` rows.
2. Lowercasing.
3. Removing URLs and `@mentions`, and stripping `#` symbols.
4. Reducing elongated characters (e.g., `gooooood` → `good`) and expanding negation contractions (`can't`, `won't`, `n't`).
5. Tokenization using NLTK `TweetTokenizer(reduce_len=True)`.
6. Removing punctuation and numbers (`isalpha()`).
7. Removing English stop words while preserving key negation/intensifier words (`not`, `no`, `nor`, `never`, `very`, `too`, `so`, `against`).
8. POS-aware lemmatization using NLTK `WordNetLemmatizer`.

The cleaned dataset is saved as `tweets_clean.csv`.

---

## 4. Bigram Language Model (`ngram_analysis.py`)

`ngram_analysis.py` builds a Bigram Language Model over `tweets_clean.csv` using the Markov assumption (each word depends only on the immediately preceding word) and Maximum Likelihood Estimation (MLE):

$$P(w_i \mid w_{i-1}) = \frac{\text{Count}(w_{i-1}, w_i)}{\text{Count}(w_{i-1})}$$

- Adds sentence boundary markers (`<s>` and `</s>`).
- Counts unigrams and bigrams (`39,645` tweets, `333,476` bigram tokens, `182,310` unique bigrams).
- Displays step-by-step conditional probabilities, complete sentence probability, and log probability for a sample tweet.

---

## 5. Feature Extraction & Classification (`feature_extraction_and_classification.py`)

- **Train/Test Split:** Stratified 80/20 split (`test_size=0.2`, `random_state=42`, `stratify=y`) → **31,716** training samples and **7,929** test samples across all 13 classes.
- **Leakage Prevention:** Every vectorizer is fitted on the training set only (`fit_transform(X_train)`), then applied to the test set (`transform(X_test)`).

### Feature Extraction Methods (`min_df=2`, `8,926` features)
1. **Binary Encoding:** `CountVectorizer(binary=True, min_df=2)`
2. **Bag of Words (Counting):** `CountVectorizer(min_df=2)`
3. **TF-IDF:** `TfidfVectorizer(min_df=2)`

### Machine Learning Classifiers
1. **Multinomial Naive Bayes:** `MultinomialNB()`
2. **Logistic Regression:** `LogisticRegression(max_iter=1000)`

---

## 6. Evaluation Metrics & Verified Baseline Results

Each of the 6 experiments is evaluated on the 7,929-sample test set using **Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1**, **Weighted F1**, full **Classification Reports** (`classification_reports.txt`), and separate 13×13 **Confusion Matrices** (`confusion_matrices/`).

| Feature Extraction | Classifier | Features | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| Binary Encoding | Multinomial Naive Bayes | 8,926 | 0.3190 | 0.2051 | 0.1558 | 0.1503 | 0.2839 |
| Binary Encoding | Logistic Regression | 8,926 | 0.3354 | 0.2141 | 0.1813 | 0.1849 | 0.3109 |
| Counting (BoW) | Multinomial Naive Bayes | 8,926 | 0.3211 | 0.2003 | 0.1574 | 0.1518 | 0.2865 |
| Counting (BoW) | Logistic Regression | 8,926 | 0.3384 | 0.2144 | 0.1818 | 0.1851 | 0.3130 |
| TF-IDF | Multinomial Naive Bayes | 8,926 | 0.3070 | 0.1413 | 0.1278 | 0.1123 | 0.2450 |
| TF-IDF | Logistic Regression | 8,926 | **0.3452** | **0.2976** | 0.1768 | 0.1797 | 0.3111 |

---

## 7. Project Structure

```text
Emotion-Detection-Final-Submission/
├── tweet_emotions/
│   └── tweet_emotions.csv
├── confusion_matrices/
│   ├── cm_binary_encoding_logistic_regression.csv
│   ├── cm_binary_encoding_multinomial_naive_bayes.csv
│   ├── cm_counting_bow_logistic_regression.csv
│   ├── cm_counting_bow_multinomial_naive_bayes.csv
│   ├── cm_tf_idf_logistic_regression.csv
│   └── cm_tf_idf_multinomial_naive_bayes.csv
├── preprocessing.py
├── tweets_clean.csv
├── ngram_analysis.py
├── feature_extraction_and_classification.py
├── feature_extraction_results.csv
├── classification_reports.txt
├── requirements.txt
└── README.md
```

---

## 8. How to Run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. (Optional, if running `preprocessing.py` from scratch) Download required NLTK corpora:
```bash
python -c "import nltk; [nltk.download(p) for p in ['stopwords', 'wordnet', 'omw-1.4', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng']]"
```

3. Run the pipeline in order:
```bash
# Step 1: Preprocessing (generates tweets_clean.csv)
python preprocessing.py

# Step 2: Bigram language model analysis
python ngram_analysis.py

# Step 3: Feature extraction, classification, reports, and confusion matrices
python feature_extraction_and_classification.py
```
