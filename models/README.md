# Trained Models

Model files are not tracked in this repository. Two options to get them:

## Regenerate Models

Classical models (`tfidf_vectorizer.pkl`, `nb_model.pkl`, `lr_model.pkl`, `svm_model.pkl`) retrain in ~5–10 minutes on CPU:

```bash
python src/train.py --skip-bert
```

## Loading Models for Inference

Use the provided inference script:

```bash
python src/inference.py --model svm "This game is incredible."
python src/inference.py --model bert "Constant crashes, terrible optimization."
```

Or load directly in Python:

```python
import pickle
from pathlib import Path

ROOT      = Path(__file__).parent.parent
vectorizer = pickle.load(open(ROOT / "models" / "tfidf_vectorizer.pkl", "rb"))
svm       = pickle.load(open(ROOT / "models" / "svm_model.pkl", "rb"))

pred = svm.predict(vectorizer.transform(["This game is amazing!"]))
print("Recommended" if pred[0] == 1 else "Not Recommended")
```

## Model Details

| Model | File | Size | Notes |
|---|---|---|---|
| TF-IDF Vectorizer | `tfidf_vectorizer.pkl` | ~4 MB | 50K features, unigrams + bigrams |
| Naive Bayes | `nb_model.pkl` | <1 MB | MultinomialNB, α=1.0 |
| Logistic Regression | `lr_model.pkl` | ~1 MB | L2, C=1.0, class_weight=balanced |
| SVM | `svm_model.pkl` | ~1 MB | LinearSVC, C=1.0, class_weight=balanced |
| BERT | `bert_best/` | ~420 MB | bert-base-uncased, 3 epochs, fp16 |
