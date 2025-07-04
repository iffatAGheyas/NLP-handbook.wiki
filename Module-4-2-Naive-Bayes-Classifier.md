# Module 4.2: Naïve Bayes Classifier

Naïve Bayes is a simple, efficient probabilistic classifier based on Bayes’ theorem with the “naïve” assumption that features are conditionally independent given the class. In text classification, it often uses a multinomial model over word counts.

---
## 1. Theory Recap
![image](https://github.com/user-attachments/assets/10c715b3-6177-4af3-92ca-894538cfbf84)
![image](https://github.com/user-attachments/assets/7c5327db-e4b7-44ab-978b-28f16878ba15)

---
## 2. scikit-learn `MultinomialNB` Example

This example uses `CountVectorizer` to extract word‐count features and `MultinomialNB` for classification.

