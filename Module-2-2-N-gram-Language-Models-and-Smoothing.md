# Module 2.2: N-gram Language Models & Smoothing Techniques

N-gram language models estimate the probability of a word given its \(n-1\) predecessors. This section covers:

1. **Maximum Likelihood Estimation (MLE)** for unigrams and bigrams  
2. **Laplace (Add-1) Smoothing**  
3. **Other smoothing methods** (e.g., Add-\(\kappa\), Good-Turing)  
4. **Perplexity** as an evaluation metric  

---

## 1. N-gram Counts and MLE
![image](https://github.com/user-attachments/assets/829402df-c765-4db8-9259-85618739cf8d)
```python
from collections import Counter, defaultdict

# Toy corpus: list of sentences
corpus = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "the cat saw the dog"
]

# Tokenize and count unigrams & bigrams
unigrams = Counter()
bigrams  = Counter()
for sent in corpus:
    tokens = sent.split()
    unigrams.update(tokens)
    bigrams.update(zip(tokens, tokens[1:]))

# MLE probabilities
total_unigrams = sum(unigrams.values())
uni_prob = {w: unigrams[w]/total_unigrams for w in unigrams}
bi_prob  = {bg: bigrams[bg]/unigrams[bg[0]] for bg in bigrams}

print("Unigram MLE:", uni_prob)
print("Bigram MLE:", bi_prob)
```
### Output
![image](https://github.com/user-attachments/assets/790b9145-e3fd-40b7-98b3-595ab9667add)

## 2. Laplace (Add-1) Smoothing
To avoid zero probabilities for unseen events:
![image](https://github.com/user-attachments/assets/6de1106e-378e-45f3-a383-b1fe0280678e)

where _V_ is vocabulary size.