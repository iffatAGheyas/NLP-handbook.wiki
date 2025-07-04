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

```python
V = len(unigrams)
laplace_bi_prob = defaultdict(float)

for prev in unigrams:
    for w in unigrams:
        count_bg = bigrams.get((prev, w), 0)
        laplace_bi_prob[(prev, w)] = (
            (count_bg + 1) /
            (unigrams[prev] + V)
        )

# Example: P("dog"|"the")
print(f"P(dog|the) with Laplace = {laplace_bi_prob[('the','dog')]:.3f}")
```
### Output:
![image](https://github.com/user-attachments/assets/ac753e66-ec8b-46ff-b40d-d5dd5ac289a7)

## 3. Perplexity
![image](https://github.com/user-attachments/assets/517aa824-479e-4746-b15a-d4201ca7486e)
```python
import math

def sentence_perplexity(sentence, bi_prob_dict):
    tokens = sentence.split()
    N = len(tokens)
    log_prob = 0.0
    for prev, curr in zip(tokens, tokens[1:]):
        p = bi_prob_dict.get((prev, curr), 1/V)  # back-off to uniform if missing
        log_prob += math.log(p)
    return math.exp(-log_prob / (N-1))

test_sent = "the cat sat on the log"
pp = sentence_perplexity(test_sent, laplace_bi_prob)
print(f"Perplexity = {pp:.2f}")
```
### Output:
![image](https://github.com/user-attachments/assets/c027b583-d96e-47d3-a6bd-5dc8795a0e4f)

Continue to [Module 2.3: Sequence Probability & Chain Rule](https://github.com/iffatAGheyas/NLP-handbook/wiki/Module-2-3-Sequence-Probability-and-Chain-Rule)