# Module 4.4: Conditional Random Fields for Sequence Labeling

Conditional Random Fields (CRFs) are discriminative probabilistic graphical models used to predict a sequence of labels for a sequence of input tokens. They model the conditional probability \(P(\mathbf{y}\mid \mathbf{x})\) directly, allowing arbitrary, overlapping features of the input without making independence assumptions about the observed sequence.

---

## Key Concepts

- **Discriminative vs. Generative**  
![image](https://github.com/user-attachments/assets/f40419fe-0b6f-4938-87d2-485e8d3f0633)
![image](https://github.com/user-attachments/assets/0ee39734-f17e-4986-b122-bbcc83039198)

## 1. Installing the CRF Library

```bash
pip install sklearn-crfsuite
```