## Key Concepts

### Stem  
The minimal form of a word that carries its core meaning.

- **running** → `run`  
- **happily** → `happi` (as produced by a simple stemmer)

---

### Affix  
A bound morpheme attached to a stem to modify its meaning or function.

- **Prefix**: Added before the stem (e.g., `un-` + `happy` → **unhappy**)  
- **Suffix**: Added after the stem (e.g., `happi` + `-ness` → **happiness**)

---

### Stemming vs. Lemmatization

- **Stemming**  
  A heuristic process that crudely strips affixes from words, which may result in non-words or incomplete roots.

- [**Lemmatization**](Lemmatization)  
  Uses vocabulary and part-of-speech (POS) tags to return the dictionary or canonical form of a word (lemma), ensuring valid words.

## 1. Rule-Based Stemmer (Toy Example)

A simple stemmer that strips common English suffixes:

```python
# simple_stemmer_demo.ipynb

# 1. Define the stemmer
def simple_stemmer(word):
    """Strip common suffixes if word length remains ≥ 3."""
    for suffix in ('ing', 'ly', 'ed', 'ness', 's'):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word

# 2. Sample paragraph
paragraph = (
    "Learning natural language processing can be challenging, "
    "especially when understanding the underlying patterns requires "
    "careful thinking and extensive testing. However, with consistent "
    "practice and thoughtful analysis, researchers and students alike "
    "find themselves improving steadily and achieving success."
)

# 3. Tokenise into words (simple split, stripping punctuation)
import string

tokens = []
for raw in paragraph.split():
    # Remove surrounding punctuation and convert to lowercase
    token = raw.strip(string.punctuation).lower()
    if token:
        tokens.append(token)

# 4. Stem each token
stems = [simple_stemmer(tok) for tok in tokens]

# 5. Display results
print(f"{'Original':<15} → Stemmed")
print("-" * 28)
for orig, stem in zip(tokens, stems):
    print(f"{orig:<15} → {stem}")
```
![image](https://github.com/user-attachments/assets/56bb44c4-0884-49cb-a799-fcd089832592)

## 2. Using NLTK’s Stemmer Implementations

NLTK provides established stemmers like the Porter and Snowball stemmers:
```python
import nltk
from nltk.stem import PorterStemmer, SnowballStemmer

nltk.download('punkt')  # for tokenization if needed

words = ['running', 'happily', 'tested', 'kindness', 'cats', 'play']
porter = PorterStemmer()
snowball = SnowballStemmer('english')

print("Word       Porter     Snowball")
for w in words:
    print(f"{w:10} {porter.stem(w):10} {snowball.stem(w):10}")

```
![image](https://github.com/user-attachments/assets/db09fc56-dbd2-475b-91e2-b4f8f28dcc44)
