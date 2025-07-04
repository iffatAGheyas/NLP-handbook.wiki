# Module 4.4: Conditional Random Fields for Sequence Labeling

Conditional Random Fields (CRFs) are discriminative probabilistic graphical models used to predict a sequence of labels for a sequence of input tokens. They model the conditional probability \(P(\mathbf{y}\mid \mathbf{x})\) directly, allowing arbitrary, overlapping features of the input without making independence assumptions about the observed sequence.

---

## Key Concepts

- **Discriminative vs. Generative**  
![image](https://github.com/user-attachments/assets/f40419fe-0b6f-4938-87d2-485e8d3f0633)
![image](https://github.com/user-attachments/assets/0ee39734-f17e-4986-b122-bbcc83039198)

## 1. Installing the CRF Library

```bash
pip install sklearn-crfsuite
```

## 2. Defining Feature Extraction
Features for each token can include the word itself, prefixes/suffixes, word shape, and neighboring words.

```python
The three functions shown only *define* how to extract features and labels—they don’t print anything until they are *called*. To see their output, apply them to a sample sentence and print the results. For example:

```python
# 1. Feature extraction on a list of words
sent_words = ["John", "lives", "in", "London"]
features = sent2features(sent_words)
for i, feat in enumerate(features):
    print(f"Token {i} features:", feat)

# Expected output (approximate):
# Token 0 features: {'bias': 1.0, 'word.lower()': 'john', 'word.isupper()': False, 'word.istitle()': True, 'word.isdigit()': False, 'BOS': True, '+1:word.lower()': 'lives', ...}
# Token 1 features: {'bias': 1.0, 'word.lower()': 'lives', 'word.isupper()': False, 'word.istitle()': False, 'word.isdigit()': False, '-1:word.lower()': 'john', 'BOS': False, '+1:word.lower()': 'in', ...}
# …and so on for each token

# 2. Label extraction on a list of (word, tag) pairs
sent_labeled = [("John", "B-PER"), ("lives", "O"), ("in", "O"), ("London", "B-LOC")]
labels = sent2labels(sent_labeled)
print("Labels:", labels)
# Expected output:
# Labels: ['B-PER', 'O', 'O', 'B-LOC']
```
### Output:
```text
Token 0 features: {'bias': 1.0, 'word.lower()': 'john', 'word.isupper()': False, 'word.istitle()': True, 'word.isdigit()': False, 'BOS': True, '+1:word.lower()': 'lives', '+1:word.istitle()': False, '+1:word.isupper()': False}
Token 1 features: {'bias': 1.0, 'word.lower()': 'lives', 'word.isupper()': False, 'word.istitle()': False, 'word.isdigit()': False, '-1:word.lower()': 'john', '-1:word.istitle()': True, '-1:word.isupper()': False, '+1:word.lower()': 'in', '+1:word.istitle()': False, '+1:word.isupper()': False}
Token 2 features: {'bias': 1.0, 'word.lower()': 'in', 'word.isupper()': False, 'word.istitle()': False, 'word.isdigit()': False, '-1:word.lower()': 'lives', '-1:word.istitle()': False, '-1:word.isupper()': False, '+1:word.lower()': 'london', '+1:word.istitle()': True, '+1:word.isupper()': False}
Token 3 features: {'bias': 1.0, 'word.lower()': 'london', 'word.isupper()': False, 'word.istitle()': True, 'word.isdigit()': False, '-1:word.lower()': 'in', '-1:word.istitle()': False, '-1:word.isupper()': False, 'EOS': True}
Labels: ['B-PER', 'O', 'O', 'B-LOC']

```
## 3. Preparing a Toy Dataset
```python
# Original train_sents: list of (word, tag) tuples
train_sents = [
    [('John','B-PER'), ('lives','O'), ('in','O'), ('London','B-LOC')],
    [('Mary','B-PER'), ('works','O'), ('at','O'), ('Google','B-ORG')],
]

# Build X_train by passing only the words to sent2features()
X_train = [
    sent2features([ word for word, tag in sent ]) 
    for sent in train_sents
]
y_train = [ sent2labels(sent) for sent in train_sents ]

# Likewise for test:
test_sents = [
    [('Alice','B-PER'), ('visited','O'), ('Paris','B-LOC')],
]
X_test = [
    sent2features([ word for word, tag in sent ]) 
    for sent in test_sents
]
y_test  = [ sent2labels(sent) for sent in test_sents ]

```
## 4. Training and Prediction
```python
import sklearn_crfsuite

crf = sklearn_crfsuite.CRF(
    algorithm='lbfgs',
    c1=0.1,            # L1 penalty
    c2=0.1,            # L2 penalty
    max_iterations=100,
    all_possible_transitions=True
)
crf.fit(X_train, y_train)

# Predict tags for the test sentence
y_pred = crf.predict(X_test)
print("Input Sentence:", [w for w,_ in test_sents[0]])
print("Predicted Tags:", y_pred[0])
```
### Output:
```text
Input Sentence: ['Alice', 'visited', 'Paris']
Predicted Tags: ['B-PER' 'O' 'B-ORG']
```
Continue to Module 4.5: Evaluation Metrics – Precision, Recall & F₁-Score


