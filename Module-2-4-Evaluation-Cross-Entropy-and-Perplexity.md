# Module 2.4: Language Model Evaluation – Cross-Entropy & Perplexity

Language model evaluation quantifies how well a model predicts unseen text. Two common metrics:

- **Cross-Entropy**  

![image](https://github.com/user-attachments/assets/11e6448d-0efc-4060-b9db-77c92ba85c6b)


- **Perplexity**  
![image](https://github.com/user-attachments/assets/b9b698b9-4eba-4a3d-be2c-a89975e145be)

## 1. Build a Bigram Model with Laplace Smoothing
```python
import math
from collections import Counter, defaultdict

# Toy training corpus
corpus = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "the cat saw the dog"
]

# 1. Count unigrams & bigrams
unigrams = Counter()
bigrams  = Counter()
for sent in corpus:
    tokens = sent.split()
    unigrams.update(tokens)
    bigrams.update(zip(tokens, tokens[1:]))

# Vocabulary size
V = len(unigrams)

# 2. Build Laplace-smoothed bigram probabilities
bi_probs = defaultdict(float)
for prev in unigrams:
    for curr in unigrams:
        count_bg = bigrams.get((prev, curr), 0)
        bi_probs[(prev, curr)] = (count_bg + 1) / (unigrams[prev] + V)

# 3. Print some example bigram probabilities
print(f"Vocabulary size: {V}\n")
examples = [('the','cat'), ('the','dog'), ('cat','sat'), ('dog','sat')]
for prev, curr in examples:
    p = bi_probs[(prev, curr)]
    print(f"P({curr!r} | {prev!r}) = {p:.3f}")
    
# 4. Show the top-5 highest-probability bigrams
print("\nTop 5 bigrams by smoothed probability:")
# Sort by probability, descending
top5 = sorted(bi_probs.items(), key=lambda x: x[1], reverse=True)[:5]
for (prev, curr), p in top5:
    print(f"P({curr!r} | {prev!r}) = {p:.3f}")

```

### Output:

![image](https://github.com/user-attachments/assets/5bd9845d-017a-4f05-b59a-1932990a3758)
