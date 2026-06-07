# Sentiment Classification of Steam Game Reviews

Binary sentiment classification of **555,498 Steam game reviews** across 37 titles, comparing classical machine learning (Naive Bayes, Logistic Regression, SVM) against fine-tuned BERT.

**UNH CS 759/859 · Natural Language Processing · Spring 2026 · Michael Vinciguerra**

---

## Results

| Model | Accuracy | Macro F1 | Not Rec F1 | Rec F1 |
|---|---|---|---|---|
| Naive Bayes | 0.9548 | 0.8784 | 0.7819 | 0.9748 |
| Logistic Regression | 0.9592 | 0.9123 | 0.8481 | 0.9765 |
| SVM | 0.9724 | 0.9385 | 0.8927 | 0.9842 |
| **BERT (fine-tuned)** | **0.9961** | **0.9909** | **0.9839** | **0.9978** |

Test set: 55,498 held-out reviews. **Macro F1 is the primary metric** — with 87.9% class imbalance, accuracy alone is misleading (a model that always predicts *Recommended* scores 87.9% with zero minority-class recall).

![Confusion matrices for all four models](results/confusion_matrices.png)

### Key Findings

- **SVM outperforms Logistic Regression by +2.6 macro F1** despite using identical TF-IDF features — margin optimization is more robust on high-dimensional sparse inputs, consistent with Pang et al. (2002).
- **BERT outperforms SVM by +5.2 macro F1** (+0.95 accuracy). The largest gain is on the minority class: Not Recommended F1 jumps from 0.8927 → 0.9839 (+9.1 pts), driven by contextual embeddings capturing negation and sentiment nuance that bag-of-words misses.
- **Short reviews (~200K under 5 words) are the main failure mode** across all models — almost no lexical signal to work with.
- **Per-game accuracy varies widely** (Logistic Regression: 0.852 on Dead by Daylight → 1.000 on four games), which further motivates macro F1 over accuracy.

---

## Dataset

555,498 reviews self-scraped from the [Steam public API](https://partner.steamgames.com/doc/store/getreviews) across 37 games spanning AAA, indie, strategy, and horror genres. Mixed-reception titles (Redfall, Saints Row 2022, Skull and Bones) were deliberately included to reduce positivity bias.

![Class distribution and review length](results/class_dist.png)

- **Class imbalance:** 87.9% Recommended / 12.1% Not Recommended
- **Review length:** Median 9 words, max 1,995 words
- **Split:** Stratified 80/10/10 — Train: 443,983 · Dev: 55,498 · Test: 55,498

See [`data/README.md`](data/README.md) for instructions to regenerate from scratch.

---

## Setup

```bash
git clone https://github.com/mjv0611/sentiment-analysis-steam-reviews
cd sentiment-analysis-steam-reviews

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

> **GPU note:** BERT fine-tuning was done on an NVIDIA RTX 4080 Super with fp16 mixed precision. Classical models and inference run on CPU. Install PyTorch with your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/) before running BERT training.

---

## Reproducing the Results

```bash
# Step 1 — Collect reviews (or download dataset per data/README.md)
python src/scrape_steam_reviews.py          # ~3-4 hours

# Step 2 — Clean data and generate splits
python src/clean_data.py

# Step 3 — Train and evaluate (classical + BERT)
python src/train.py

# Classical models only (no GPU needed, ~5-10 min):
python src/train.py --skip-bert
```

---

## Quick Inference

Run a prediction on any review text using a trained model (download models per [`models/README.md`](models/README.md)):

```bash
# SVM (fastest, CPU-only):
python src/inference.py --model svm "This game is incredible, best RPG of the year."

# BERT (most accurate, GPU recommended):
python src/inference.py --model bert "Constant crashes and terrible optimization. Avoid."
```

## Citation

```bibtex
@misc{vinciguerra2026steam,
  title  = {Sentiment Classification of Steam Game Reviews: Classical Models vs. Fine-Tuned BERT},
  author = {Vinciguerra, Michael},
  year   = {2026},
  url    = {https://github.com/mjv0611/sentiment-analysis-steam-reviews}
}
```

## License

MIT — see [LICENSE](LICENSE).
