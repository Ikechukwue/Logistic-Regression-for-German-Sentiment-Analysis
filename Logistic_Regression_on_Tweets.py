"""Logistic Regression for Sentiment Analysis
This script implements a logistic regression model for sentiment analysis on German game reviews.
It includes data preprocessing, vocabulary building, model training, evaluation, and visualization of word probabilities.

For tokenization, it uses NLTK's German stopwords and a German stemmer.
This reduces the number of vocabulary words by around ~10k and helps to better generalization of the model.

In the beginning it loads the df of the training and test datasets, then it prepares the data by concatenating the review title and body into
a single review text, and mapping ratings to binary values (1 for 'gut', 0 for 'schlecht').
It then builds a vocabulary from the training data, vectorizes the reviews, and trains a logistic regression model using gradient descent.
To make training faster it passes the reviews in batches of 32.
These batches are shuffled each epoch to ensure the model does not learn the order of the data.
To make training more efficient, it uses sparse vectors for the reviews instead of dense vectors.
Meaning that only the words that are present in the review are stored in the vector, along with their counts.
After training, it evaluates the model on the test set, calculating precision, recall, and F1 score.
It also saves the model weights, bias, and some wrong instances for further analysis.
"""
import pandas as pd
import random
import math
import json
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import GermanStemmer
import re
import pickle

"""---------Prepare the data---------
This section loads the training and test datasets, prepares them by mapping ratings to binary values. I did this simply for convenience.
It also concatenates the review title and body into a single review text. This made sense, as the title is often just a short summary of the review 
and does not contain much additional information. Also in some instances one or the other was missing, so I filled NaN with empty strings to ensure that the concatenation works.
This is done to ensure that the model has a single text input for each review, which simplifies the tokenization and vectorization process. 
"""
#Load the training and test datasets
train_df = pd.read_csv('games-train.csv', sep='\t', header=None, names=['Title', 'Rating', 'Review-Head', 'Review-Body'])
test_df = pd.read_csv('games-test.csv', sep='\t', header=None, names=['Title', 'Rating', 'Review-Head', 'Review-Body'])

def prepare_df(df):

    # Turn Ratings into integers (good = 1, bad = 0)
    df['Rating'] = df['Rating'].map({'gut': 1, 'schlecht': 0})
    # Fill NaN with empty strings (so concatenation works even if title or body is missing)
    df['Review-Head'] = df['Review-Head'].fillna('')
    df['Review-Body'] = df['Review-Body'].fillna('')

    # Concatenate review title and review body into a new column
    df['Review-Full'] = df['Review-Head'] + ' ' + df['Review-Body']
prepare_df(train_df)
prepare_df(test_df)

# Initialize once, outside the function for efficiency
stop_words = set(stopwords.words('german'))
stemmer = GermanStemmer()

def tokenize(text):
    # Lowercase
    text = text.lower()
    
    # Tokenize (simple word tokenizer)
    tokens = nltk.word_tokenize(text)
    
    cleaned_tokens = []
    for token in tokens:
        # Remove non-alphabetic characters (basic smoothing)
        token = re.sub(r'[^a-z]', '', token)
        
        # Skip empty tokens or stopwords
        if not token or token in stop_words:
            continue
        
        # Stem the token
        stemmed = stemmer.stem(token)
        
        cleaned_tokens.append(stemmed)
    
    return cleaned_tokens
"""
In the vocabulary every word is mapped to a unique index.
This is done to ensure that the model can efficiently look up the weights for each word during training.
Meanwhile the vectorization function converts a review text into a sparse vector representation.
In this vector, each word is represented by its index in the vocabulary, and the value is the count of that word in the review.
"""
def build_vocab(data):
    vocab = {}
    idx = 0
    for text in data['Review-Full']:
        for word in tokenize(text):
            if word not in vocab:
                vocab[word] = idx
                idx += 1
    return vocab

def vectorize(text, vocab):
    vec = {}
    tokens = tokenize(text)
    for word in tokens:
        if word in vocab:
            idx = vocab[word]
            vec[idx] = vec.get(idx, 0) + 1
    return vec

"""
The weights and bias are initialized to small random values.
One could also use zeros, but small random values help to break symmetry and ensure that the model learns effectively.
To calculate the probability of the positive class (1), the sigmoid function is used.
The sigmoid function maps any real-valued number into the range [0, 1], which is suitable for binary classification tasks like this one.
The predict_proba function calculates the probability of the positive class given an input vector, weights, and bias and is the basic linear function of the logistic regression model.
The predict function takes the sigmoid output and applies a threshold to make a binary prediction. I chose 0.5 at random, as it is the most intuitive.

"""
def initialize_weights(n_features):
    # Small random values
    weights = [random.uniform(-0.01, 0.01) for _ in range(n_features)]
    bias = 0.0
    return weights, bias


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

def predict_proba(vec, weights, bias):
    # vec is a dict {index: count}
    z = bias
    for idx, count in vec.items():
        z += weights[idx] * count
    return sigmoid(z)

def predict(vec, weights, bias):
    return 1 if predict_proba(vec, weights, bias) >= 0.5 else 0

"""
In this section the model is trained using batch gradient descent.
The training function takes the training data, vocabulary, number of epochs, learning rate, and batch size as input.
I used bathcing to speed up training and to make it more efficient.
The model is trained for a specified number of epochs, and in each epoch, the data is shuffled to ensure that the model does not learn the order of the data.
The loss is calculated using cross-entropy.
After each epoch, the model weights and bias are updated using the gradients calculated from the loss.
When the model is trained, it returns the final weights and bias.
The best words for the positive and negative classes are printed based on their probabilities.  
These are calculated by applying the sigmoid function to the weights and bias.
the print_top_words_by_probability function prints the top words for both classes (good and bad) based on their probabilities and sorts them accordingly.
"""
def train(data, vocab, epochs=1, lr=0.01, batch_size=32):
    weights, bias = initialize_weights(len(vocab))
    size = len(data)
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        
        # Shuffle data each epoch
        shuffled_data = data.sample(frac=1).reset_index(drop=True)
        
        for i in tqdm(range(0, len(shuffled_data), batch_size), desc=f"Epoch {epoch+1}"):
            batch = shuffled_data.iloc[i:i+batch_size]
            
            # Initialize gradients
            weight_gradients = [0.0] * len(weights)
            bias_gradient = 0.0
            batch_loss = 0.0
            
            for _, row in batch.iterrows():
                x = vectorize(row['Review-Full'], vocab)  # sparse dict
                if not x:  # Skip empty vectors
                    size -= 1
                    continue
                y = row['Rating']
                if y not in (0, 1):
                    size -= 1
                    continue
                p = predict_proba(x, weights, bias)
                
                # Cross-entropy loss
                loss = -(y * math.log(p + 1e-8) + (1 - y) * math.log(1 - p + 1e-8))
                batch_loss += loss
                
                pred = 1 if p >= 0.5 else 0
                if pred == y:
                    correct += 1
                
                error = p - y
                
                # Update only weights for features present in x
                for idx, count in x.items():
                    weight_gradients[idx] += error * count
                
                bias_gradient += error
            
            batch_len = len(batch)
            # Apply averaged gradients
            for j in range(len(weights)):
                weights[j] -= lr * weight_gradients[j] / batch_len
            bias -= lr * bias_gradient / batch_len
            
            total_loss += batch_loss
        
        avg_loss = total_loss / size
        train_acc = correct / size
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}, Train Acc = {train_acc*100:.2f}%")
    
    return weights, bias

def word_probability(weights, bias, vocab):
    index_to_word = {idx: word for word, idx in vocab.items()}
    word_probs = {}
    for idx, w in enumerate(weights):
        p = sigmoid(w + bias)
        word_probs[index_to_word[idx]] = p
    return word_probs

def print_top_words_by_probability(weights, bias, vocab, top_n=50):
    word_probs = word_probability(weights, bias, vocab)
    
    sorted_words_pos = sorted(word_probs.items(), key=lambda x: x[1], reverse=True)
    sorted_words_neg = sorted(word_probs.items(), key=lambda x: x[1])
    
    print("Top words for 'good':")
    for word, prob in sorted_words_pos[:top_n]:
        print(f"{word}: {prob:.4f}")
    
    print("\nTop words for 'bad':")
    for word, prob in sorted_words_neg[:top_n]:
        print(f"{word}: {prob:.4f}")


"""
In the evaluation function, the model is evaluated on the test set.
It calculates the confusion matrix, precision, recall, and F1 score for both classes (good and bad).
It also collects wrongly classified instances for further analysis. 
These are saved to a file along with the model weights and bias for later inspection.
"""
def evaluate(data, weights, bias, vocab):
    tp = tn = fp = fn = 0
    wrong_instances = []

    for _, row in data.iterrows():
        x = vectorize(row['Review-Full'], vocab)  # sparse dict
        pred = predict(x, weights, bias)
        true = row['Rating']

        if pred == true:
            if pred == 1:
                tp += 1
            else:
                tn += 1
        else:
            if pred == 1:
                fp += 1
            else:
                fn += 1
            wrong_instances.append((row['Review-Full'], true, pred))

    # Metrics for class "good" (label = 1)
    precision_good = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_good = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_good = (2 * precision_good * recall_good) / (precision_good + recall_good) if (precision_good + recall_good) > 0 else 0

    # Metrics for class "bad" (label = 0) – swap roles
    precision_bad = tn / (tn + fn) if (tn + fn) > 0 else 0
    recall_bad = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_bad = (2 * precision_bad * recall_bad) / (precision_bad + recall_bad) if (precision_bad + recall_bad) > 0 else 0

    print(f"\nConfusion Matrix:")
    print(f"True Positives (good): {tp}")
    print(f"True Negatives (bad): {tn}")
    print(f"False Positives (predicted good, actually bad): {fp}")
    print(f"False Negatives (predicted bad, actually good): {fn}")

    print(f"\nMetrics for class 'good':")
    print(f"Precision: {precision_good * 100:.2f}%")
    print(f"Recall: {recall_good * 100:.2f}%")
    print(f"F1 Score: {f1_good * 100:.2f}%")

    print(f"\nMetrics for class 'bad':")
    print(f"Precision: {precision_bad * 100:.2f}%")
    print(f"Recall: {recall_bad * 100:.2f}%")
    print(f"F1 Score: {f1_bad * 100:.2f}%")

    print(f"\nWrongly classified instances (max 5 shown):")
    if not wrong_instances:
        print("No wrong instances found :)")
    for instance in wrong_instances[:5]:
        print(f"Review: {instance[0]}")
        print(f"True Label: {instance[1]}, Predicted Label: {instance[2]}\n")

    # Save model and errors
    with open("model_and_mistakes.pkl", "wb") as f:
        pickle.dump({
            "wrong_instances": wrong_instances,
            "weights": weights,
            "bias": bias
        }, f)


"""
Following code is used to build the vocabulary from the training data and save it to a file.
So I only need to build it once and can reuse it later.
Same was done with the model weights and bias, as training took around 15 minutes on my machine.
This allowed me to quickly test the evaluation and visualization functions without retraining the model.
"""
#vocab = build_vocab(train_df)
#with open("vocab.json", "w", encoding="utf-8") as f:
#    json.dump(vocab, f, ensure_ascii=False, indent=2)
"""
with open("vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)
print(f"Vocabulary size: {len(vocab)}")
weights, bias = train(train_df, vocab, epochs=10, lr=0.01)
model = {
    "weights": weights,
    "bias": bias,
    "vocab": vocab
}
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
"""

with open("model_and_mistakes.pkl", "rb") as f:
    model = pickle.load(f)

# Access the components
weights = model["weights"]
bias = model["bias"]

wrong_instances = model["wrong_instances"]
for instance in wrong_instances[:30]:
    print(f"Review: {instance[0]}")
    print(f"True Label: {instance[1]}, Predicted Label: {instance[2]}\n")
#print_top_words_by_probability(weights,bias, vocab, top_n=100)
#evaluate(test_df, weights, bias, vocab)


"""
I also looked at the distribution of the ratings in the training and test datasets.
From this, I can see that the training set is quite imbalanced, with a higher number of 'gut' ratings compared to 'schlecht'.

"""
print(train_df['Rating'].value_counts())
print(train_df['Rating'].value_counts(normalize=True) * 100)  # Percentages
print(test_df['Rating'].value_counts())
print(test_df['Rating'].value_counts(normalize=True) * 100)  # Percentages

