# Module 3.1: Text Cleaning & Normalization

Before any modeling, raw text must be cleaned and normalized into a consistent form. This section covers:

1. **Unicode Normalization & Lowercasing**  
2. **Removing HTML, URLs & Emails**  
3. **Stripping Punctuation & Digits**  
4. **Collapsing Whitespace**  
5. **(Optional) Stop-word Removal**

---

## 1. Unicode Normalization & Lowercasing

Normalize to Unicode NFC (or NFKC) so that visually identical characters have the same codepoints, then lowercase:

```python
import unicodedata

def normalize_unicode(text: str) -> str:
    # NFC: canonical decomposition, followed by canonical composition
    return unicodedata.normalize('NFC', text)

def lowercase(text: str) -> str:
    return text.lower()

# Demo
raw = "Café — HELLO World! 𝒜𝓁𝓅𝒽𝒶"
clean = lowercase(normalize_unicode(raw))
print(clean)
# → "café — hello world! 𝒜𝓁𝓅𝒽𝒶"
```

### Output:
![image](https://github.com/user-attachments/assets/65b08a94-746e-498f-a00d-be2cb8fc4627)

## 2. Removing HTML, URLs & Emails
Strip out HTML tags, hyperlinks and email addresses:
```python
import re

def remove_html(text: str) -> str:
    return re.sub(r'<[^>]+>', ' ', text)

def remove_urls_emails(text: str) -> str:
    # URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    # Emails
    text = re.sub(r'\S+@\S+\.\S+', ' ', text)
    return text

# Demo
raw = "<p>Visit https://example.com or mail me@example.com!</p>"
step = remove_urls_emails(remove_html(raw))
print(step)
# → " Visit   or mail  ! "
```
### Output:
![image](https://github.com/user-attachments/assets/81445f27-bad3-4813-80d2-5fd6e0786e6f)
