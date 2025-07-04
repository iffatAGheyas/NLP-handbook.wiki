# Module 4.2: Naïve Bayes Classifier

Naïve Bayes is a simple, efficient probabilistic classifier based on Bayes’ theorem with the “naïve” assumption that features are conditionally independent given the class. In text classification, it often uses a multinomial model over word counts.

---
## 1. Theory Recap
![image](https://github.com/user-attachments/assets/10c715b3-6177-4af3-92ca-894538cfbf84)
![image](https://github.com/user-attachments/assets/7c5327db-e4b7-44ab-978b-28f16878ba15)

---
## 2. scikit-learn `MultinomialNB` Example

This example uses `CountVectorizer` to extract word‐count features and `MultinomialNB` for classification.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Toy dataset
docs  = [
    "free offer just for you",
    "win money now",
    "project meeting at noon",
    "team lunch scheduled",
    "cheap meds available",
    "report due tomorrow"
]
labels = ['spam','spam','ham','ham','spam','ham']

# Build a pipeline: CountVectorizer → MultinomialNB
model = make_pipeline(
    CountVectorizer(ngram_range=(1,2), stop_words='english'),
    MultinomialNB(alpha=1.0)
)

# Train & predict
model.fit(docs, labels)
tests = [
    "limited time offer",
    "lunch with project team",
    "win cheap money",
    "report meeting tomorrow"
]
preds = model.predict(tests)

for text, pred in zip(tests, preds):
    print(f"'{text}' → {pred}")

```
### Output:
![image](https://github.com/user-attachments/assets/291bed60-54dd-4e91-aae0-4287ebd6704f)

## 3. Manual Multinomial NB Implementation
Below is a manual implementation mirroring the scikit-learn behavior:
```python
import math
from collections import Counter, defaultdict

# 1. Prepare counts
vocab = set()
class_docs = defaultdict(list)
for doc, lab in zip(docs, labels):
    tokens = doc.lower().split()
    vocab.update(tokens)
    class_docs[lab].append(tokens)

V = len(vocab)
alpha = 1.0

# 2. Compute class priors
total_docs = len(docs)
priors = {c: len(class_docs[c])/total_docs for c in class_docs}

# 3. Compute likelihoods with Laplace smoothing
likelihoods = {}
for c, texts in class_docs.items():
    word_counts = Counter(w for doc in texts for w in doc)
    total_count = sum(word_counts.values())
    likelihoods[c] = {
        w: (word_counts.get(w, 0) + alpha) / (total_count + alpha*V)
        for w in vocab
    }

# 4. Prediction function
def manual_predict(text):
    tokens = text.lower().split()
    scores = {}
    for c in priors:
        logp = math.log(priors[c])
        for w in tokens:
            logp += math.log(likelihoods[c].get(w, alpha/(total_count + alpha*V)))
        scores[c] = logp
    return max(scores, key=scores.get)

# 5. Demo
for text in tests:
    print(f"'{text}' → {manual_predict(text)}")
```
### Output:
![image](https://github.com/user-attachments/assets/b035f5f8-e14a-4ce9-a1fe-c2a328394971)

Continue to [Module 4.3: Support Vector Machines](https://github.com/iffatAGheyas/NLP-handbook/wiki/Module-4-3-Support-Vector-Machines)