# Module 1.2: Tokenization – Regex & Rule-based Methods

Tokenization is the process of splitting raw text into meaningful units (“tokens”), such as words, punctuation, numbers, or special symbols. In this section, we’ll cover:

- [**Simple regex-based tokenization**](#simple-regex-tokenizer)  
- **Enhanced regex for contractions & special tokens**  
- **NLTK’s `word_tokenize`**  
- **Custom rule-based tokenizers**

---

## 1. Simple Regex Tokenizer (#simple-regex-tokenizer)

A Simple Regex Tokenizer is a straightforward technique used in Natural Language Processing (NLP) to split text into individual tokens (such as words or punctuation marks) using regular expressions (regex). This method is often used as a quick and efficient way to preprocess text for further analysis.

### How It Works

- **Splitting Logic:**  
  The tokenizer uses a regular expression to define what constitutes a “token.” Typically, it splits the text based on word characters (letters, digits, and underscores) and separates them from non-word characters (such as punctuation or whitespace).

### Example Regex Pattern

A common pattern is ``\w+``, which matches sequences of word characters, or ``\W+``, which matches sequences of non-word characters. By splitting on these patterns, you can extract words and punctuation as separate tokens.


A Simple Regex Tokenizer is a straightforward technique used in Natural Language Processing (NLP) to split text into individual tokens (such as words or punctuation marks) using regular expressions (regex). This method is often used as a quick and efficient way to preprocess text for further analysis.

---

### How It Works

- **Splitting Logic:**  
  The tokenizer uses a regular expression to define what constitutes a “token.” Typically, it splits the text based on word characters (letters, digits, and underscores) and separates them from non-word characters (such as punctuation or whitespace).

---

### Example Regex Pattern

A common pattern is ``\w+``, which matches sequences of word characters, or ``\W+``, which matches sequences of non-word characters. By splitting on these patterns, you can extract words and punctuation as separate tokens.  

# simple_regex_tokenizer_demo.py
```python
import re

def simple_regex_tokenize(text):
    """
    Split text into tokens of word characters or standalone non-whitespace symbols.
    
    :param text: Input string to tokenize.
    :return: List of token strings.
    """
    # \w+ matches one or more word characters (letters, digits, underscore)
    # [^\w\s] matches any single character that is neither a word character nor whitespace
    return re.findall(r"\w+|[^\w\s]", text)

if __name__ == "__main__":
    # 1. Sample text
    text = "Hello, NLP world! Let's tokenize: words & punctuation."
    
    # 2. Tokenise
    tokens = simple_regex_tokenize(text)
    
    # 3. Display results
    print("Original text:")
    print(text)
    print("\nTokens:")
    print(tokens)
```
![image](https://github.com/user-attachments/assets/f2eb6bb0-b4e3-4ee3-8b2e-3c3d4c2190de)

