# Module 3.3: Bag-of-Words & Count Vectors

Bag-of-Words (BoW) represents each document as a vector of term counts (ignoring word order). The resulting **Document-Term Matrix** (DTM) has shape `(n_docs, n_terms)`.

---

## 1. Using scikit-learn’s `CountVectorizer`
```python
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd

# Toy corpus
corpus = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "the cat saw the dog"
]

# Initialize and fit
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(corpus)

# Convert to DataFrame for readability
df = pd.DataFrame(
    X.toarray(),
    index=[f"doc{i+1}" for i in range(len(corpus))],
    columns=vectorizer.get_feature_names_out()
)

print(df)
```
### Output:
![image](https://github.com/user-attachments/assets/74a7e9f9-30f8-407f-a32f-6d99b89eaf66)
