# Module 4.1: Feature Engineering – n-grams & POS Tags

Feature engineering transforms raw text into numerical features for classical ML models. This section covers:

1. **n-grams**: contiguous sequences of tokens  
2. **POS tags**: part-of-speech annotations as features  

---

## 1. n-grams

An *n-gram* is a contiguous sequence of *n* tokens.  
- **Unigrams** (n=1): single words  
- **Bigrams** (n=2): pairs of consecutive words  
- **Trigrams** (n=3): triples, etc.  

n-grams capture local context and collocations.

### 1.1. scikit-learn `CountVectorizer` with n-grams
```python
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd

# Toy corpus
corpus = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "the cat saw the dog"
]

# Create unigram + bigram features
vectorizer = CountVectorizer(ngram_range=(1, 2))
X = vectorizer.fit_transform(corpus)

df = pd.DataFrame(
    X.toarray(),
    index=[f"doc{i+1}" for i in range(len(corpus))],
    columns=vectorizer.get_feature_names_out()
)

print(df)
```

### Output:
![image](https://github.com/user-attachments/assets/bb8c295c-10f5-4b02-9a14-29e1857b9132)

## 2. Part-of-Speech (POS) Tags

POS tags label each token with its grammatical role (noun, verb, adjective, etc.). They can serve as features (e.g., POS unigrams, POS n-grams, or combined word+POS).

