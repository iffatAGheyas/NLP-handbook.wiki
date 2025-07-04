# Module 4.5: Evaluation Metrics – Precision, Recall & F₁-Score

After training a classifier, it is crucial to evaluate its performance. For binary or multiclass classification, common metrics are:

- **True Positives (TP)**: correctly predicted positive examples  
- **False Positives (FP)**: negative examples incorrectly predicted positive  
- **False Negatives (FN)**: positive examples incorrectly predicted negative  
- **True Negatives (TN)**: correctly predicted negative examples  

From these we derive:
![image](https://github.com/user-attachments/assets/145d8f9a-8f74-4540-949d-b4a3f414d781)
## 1. Evaluation with scikit-learn

Using the spam/ham example from Module 4.2 or 4.3, suppose:
```python
tests      = ["limited time offer", "lunch with project team",
              "win cheap money", "report meeting tomorrow"]
y_true     = ['spam', 'ham', 'spam', 'ham']
y_pred     = ['spam', 'ham', 'spam', 'ham']  # replace with actual model predictions
```
