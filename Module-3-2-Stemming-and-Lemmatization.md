# Module 3.2: Stemming & Lemmatization

Morphological normalization reduces words to a base form.  
- **Stemming** uses heuristic rules to strip affixes (may yield non-words).  
- **Lemmatization** uses vocabulary and POS information to return valid lemmas.

---

## 1. Toy Rule-Based Stemmer
```python
def simple_stemmer(word):
    """Strip common suffixes if word length remains ≥ 3."""
    for suffix in ('ing', 'ly', 'ed', 'ness', 's'):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word

words = ['running', 'happily', 'tested', 'kindness', 'cats', 'play']
stems = [(w, simple_stemmer(w)) for w in words]
for w, s in stems:
    print(f"{w:10} → {s}")
```

### Output:
![image](https://github.com/user-attachments/assets/b35a49b5-62f7-47c1-ab93-18d6d2ca017d)
