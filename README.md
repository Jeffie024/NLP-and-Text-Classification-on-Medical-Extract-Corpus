# NLP-and-Text-Classification-on-Medical-Extract-Corpus
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-Deep%20Learning-orange?logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-green)

## 📌 Project Overview

Automatically classifying sentences in biomedical abstracts into structured rhetorical sections (`BACKGROUND`, `OBJECTIVE`, `METHODS`, `RESULTS`, and `CONCLUSIONS`) helps clinicians and researchers rapidly extract evidence-based findings. 

Because PubMed abstracts follow a rigid, predictable structure with domain-specific vocabulary, this Master's coursework project (King's College London) systematically investigates a core applied ML question: **Does increasing the complexity of text preprocessing, feature representation, and model architecture actually pay off in sentence classification?**

Across five structured iterations, this project benchmarks classical NLP pipelines against deep learning architectures—evaluating not only predictive performance on imbalanced data, but also training efficiency and domain-specific trade-offs.

---

## 📊 Dataset & Experimental Design

* **Dataset**: **PubMed RCT 20k**
  * **Training Set**: 15,000 abstracts (180,040 sentences)
  * **Development (Validation) Set**: 2,500 abstracts (30,212 sentences)
  * **Held-out Test Set**: 2,500 abstracts
* **Handling Class Imbalance**: Because section counts are heavily skewed (e.g., `METHODS` has 59,353 training sentences vs. `OBJECTIVE` with 13,839), **Macro F1-score** was chosen as the primary evaluation metric alongside Accuracy and Weighted F1.
* **Leak-Free Subsampling for Iteration**: During iterative development, classical ML models and the 1D CNN were trained on a **10% random subsample grouped by abstract/patient ID** (1,500 abstracts; 18,005 sentences) to speed up experimentation without leaking sentences from the same abstract across splits. All models were tuned on the full development set before final blind evaluation on the test set.

---

## 🔬 Iterative Methodology

The project was structured as a controlled, step-by-step ablation study using modular Scikit-learn `Pipeline` / `ColumnTransformer` workflows and TensorFlow/Keras functional models:

1. **Baseline**: Bag-of-Words (`CountVectorizer`, 500 features) + Logistic Regression.
2. **Iteration 1 — Linguistic Preprocessing (NLTK)**:
   * WordNet Lemmatization with mapped Part-of-Speech (POS) tags.
   * Lemmatization + POS Filtering (retaining only nouns and verbs).
   * Lemmatization + POS Appending (e.g., `trial_NOUN`).
3. **Iteration 2 — Text Normalization (Regex)**:
   * Custom regex tokenizer replacing floating-point numbers and integers with generic `<float>` and `<integer>` tokens.
4. **Iteration 3 — Text Representations**:
   * Bag-of-Words vs. TF-IDF (`TfidfVectorizer` with stopword removal) vs. Pre-trained **GloVe Word Embeddings** (`zeugma.embeddings.EmbeddingTransformer`).
5. **Iteration 4 — Classical Machine Learning & Grid Search**:
   * Tuned **K-Nearest Neighbors (KNN)**, **Random Forest**, and **Linear SVM (`LinearSVC`)** via 3-fold `GridSearchCV` optimizing `f1_macro`.
   * Conducted a secondary grid search across 9 combinations of vectorizers and custom tokenizers on the tuned Linear SVM.
6. **Iteration 5 — Deep Learning Architectures**:
   * **1D Convolutional Neural Network (CNN)**: End-to-end Keras model with `TextVectorization` (10k vocab, sequence length 50), trainable 128-dim `Embedding`, `Conv1D` (64 filters, kernel size 5) acting as a local n-gram detector, `GlobalMaxPooling1D`, and `Dense` layers with `EarlyStopping` and `ModelCheckpoint`.
   * **Hierarchical Bidirectional LSTM**: Reshaped data to the abstract level (padded/truncated to 20 sentences) with `PAD` sample-weight masking, `TimeDistributed(GlobalMaxPooling1D)`, `Bidirectional(LSTM(64, return_sequences=True))`, and a custom subclassed Keras `SequentialF1Score` metric to flatten 3D sequence outputs for accurate F1 tracking.

---

## 📈 Experimental Results

### Development Set Benchmarking

| Model / Pipeline Configuration | Dev Accuracy | Dev Macro F1 | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Baseline**: BoW (500) + Logistic Regression | 0.75 | 0.68 | Strong linear baseline on sparse text |
| Lemmatization + BoW + Logistic Regression | 0.73 | 0.65 | Removed tense/grammatical cues |
| Lemmatization + POS Filtering (Nouns/Verbs) | 0.67 | 0.58 | Dropped too much structural signal |
| Lemmatization + POS Appending (1000) | 0.74 | 0.66 | Still underperformed raw tokens |
| Number Normalization (`<float>`/`<integer>`) + BoW | 0.76 | 0.68 | Slight accuracy lift, equal Macro F1 |
| TF-IDF + Logistic Regression | 0.75 | 0.67 | Comparable to BoW baseline |
| Pre-trained GloVe Embeddings + Logistic Regression | 0.58 | 0.49 | Severe domain mismatch |
| Tuned KNN (`k=11`, uniform) + TF-IDF | 0.62 | 0.49 | Struggled with high-dimensional sparsity |
| Tuned Random Forest (`n_estimators=200`) + TF-IDF | 0.71 | 0.62 | Outperformed by linear classifiers |
| Tuned Linear SVM (`C=1`) + TF-IDF | 0.74 | 0.66 | Best tuned TF-IDF classifier |
| Grid-Searched Linear SVM + BoW (1000) + Number Norm | 0.76 | 0.69 | Best classical ML pipeline |
| Bidirectional LSTM + Learned Embeddings | 0.54 | 0.62 | Slower training; harder to optimize |
| **1D CNN + Learned Embeddings (Best Model)** | **0.78** | **0.716** | **Best overall; trained in 18 seconds** |

### Final Blind Test Set Performance (1D CNN)
* **Test Accuracy**: `0.7797`
* **Test Macro F1**: `0.7124`
* **Test Weighted F1**: `0.7775`

![Normalized Confusion Matrix: CNN Test Performance](cnn_confusion_matrix_poster.png)

---

## 💡 Key Findings & Error Analysis

1. **Unnecessary Preprocessing Can Hurt Performance**: Lemmatization and POS filtering degraded Macro F1 from `0.68` to `0.65` and `0.58`. In biomedical abstracts, verb tense carries critical signal—for example, past-tense verbs like *"showed"* strongly indicate `RESULTS`, whereas the base lemma *"show"* often appears in `OBJECTIVE`.
2. **Domain-Specific Embeddings Outperform Generic Pre-trained Vectors**: General-purpose GloVe embeddings (trained on web/Wikipedia text) dropped Macro F1 to `0.49` because they fail to capture dense medical terminology. In contrast, the 1D CNN learned domain-specific embeddings directly from the corpus.
3. **Diminishing Returns in Architectural Complexity**: The 1D CNN delivered the best performance (`0.712` Test Macro F1) in just **18 seconds** by acting as an effective localized phrase/n-gram detector. Escalating further to a hierarchical Bidirectional LSTM increased training time and optimization difficulty, resulting in lower performance than simple linear models.
4. **Class-Level Error Analysis**: On the blind test set, the CNN excelled at identifying `METHODS` (`0.91` recall) and `RESULTS` (`0.82` recall). Most misclassifications occurred between semantically overlapping sections—primarily `OBJECTIVE` predicted as `BACKGROUND` (`0.34`) and `CONCLUSIONS` predicted as `BACKGROUND` (`0.20`) or `RESULTS` (`0.14`).

---

## 🛠️ Tech Stack

* **Languages & Data**: Python 3.12, Pandas, NumPy, Regular Expressions (`re`)
* **NLP & Classical ML**: Scikit-learn, NLTK, Zeugma / Gensim (GloVe)
* **Deep Learning**: TensorFlow / Keras
* **Visualization**: Matplotlib, Seaborn

---

## 📚 References

* Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. EMNLP 2014.
* Dernoncourt, F., & Lee, J. Y. (2017). *PubMed 200k RCT: a Dataset for Sequential Sentence Classification in Medical Abstracts*. IJCNLP 2017.
