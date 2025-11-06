# 🎮 Logistic Regression for German Sentiment Analysis

This repository contains a Python script implementing a **Logistic Regression** model for **sentiment analysis** on German game reviews.

---

## ✨ Features

* **Data Preprocessing:** Concatenates review title and body, and maps ratings to binary sentiment values (**1** for 'gut' (good), **0** for 'schlecht' (bad)).

* **Tokenization & Feature Engineering:**
    * Uses **NLTK's German stopwords** and a **German stemmer** to reduce vocabulary size ($\approx$10k terms) and improve model generalization.
    * Reviews are vectorized using **sparse vectors** for memory efficiency, storing only the counts of present words.

* **Model Training:**
    * A Logistic Regression model is trained via **Gradient Descent**.
    * Training data is processed in **batches of 32**, which are shuffled each epoch for better convergence.

* **Evaluation & Analysis:**
    * Evaluates performance on a test set using **Precision, Recall, and F1 Score**.
    * Visualizes learned word probabilities (model weights).
    * Saves the final model parameters (weights and bias) and some misclassified instances for further inspection.

---

## 🛑 Note

The **raw German game review data is not included** in this repository. The script expects the training and test datasets to be loaded internally.
