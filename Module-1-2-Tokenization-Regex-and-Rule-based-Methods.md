# Module 1.2: Tokenization – Regex & Rule-based Methods

Tokenization is the process of splitting raw text into meaningful units (“tokens”), such as words, punctuation, numbers, or special symbols. In this section, we’ll cover:

- **Simple regex-based tokenization**  
- **Enhanced regex for contractions & special tokens**  
- **NLTK’s `word_tokenize`**  
- **Custom rule-based tokenizers**

---
## 1. Simple Regex Tokenizer

A Simple Regex Tokenizer is a straightforward technique used in Natural Language Processing (NLP) to split text into individual tokens (such as words or punctuation marks) using regular expressions (regex). This method is often used as a quick and efficient way to preprocess text for further analysis.

---

### How It Works

- **Splitting Logic:**  
  The tokenizer uses a regular expression to define what constitutes a “token.” Typically, it splits the text based on word characters (letters, digits, and underscores) and separates them from non-word characters (such as punctuation or whitespace).

---

### Example Regex Pattern

A common pattern is ``\w+``, which matches sequences of word characters, or ``\W+``, which matches sequences of non-word characters. By splitting on these patterns, you can extract words and punctuation as separate tokens.  

**Example**

Suppose you have the following sentence:

