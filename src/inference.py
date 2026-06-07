# Predict Steam review sentiment from the command line.
# Usage: python src/inference.py --model svm "Your review text here"

import argparse
import pickle
from pathlib import Path

ROOT = Path(__file__).parent.parent


def predict_classical(model_name: str, review: str) -> str:
    vec = pickle.load(open(ROOT / "models" / "tfidf_vectorizer.pkl", "rb"))
    clf = pickle.load(open(ROOT / "models" / f"{model_name}_model.pkl", "rb"))
    pred = clf.predict(vec.transform([review]))[0]
    return "Recommended" if pred == 1 else "Not Recommended"


def predict_bert(review: str) -> tuple[str, float]:
    import torch
    from transformers import BertForSequenceClassification, BertTokenizer

    model_dir = ROOT / "models" / "bert_best"
    tokenizer = BertTokenizer.from_pretrained(str(model_dir))
    model = BertForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    enc = tokenizer(review, return_tensors="pt", truncation=True,
                    max_length=256, padding=True)
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred].item()

    label = "Recommended" if pred == 1 else "Not Recommended"
    return label, confidence


def main():
    parser = argparse.ArgumentParser(description="Predict Steam review sentiment")
    parser.add_argument("review", help="Review text to classify")
    parser.add_argument(
        "--model",
        choices=["nb", "lr", "svm", "bert"],
        default="svm",
        help="Model to use: nb, lr, svm (default), or bert",
    )
    args = parser.parse_args()

    if args.model == "bert":
        label, confidence = predict_bert(args.review)
        print(f"Prediction : {label}")
        print(f"Confidence : {confidence:.1%}")
    else:
        label = predict_classical(args.model, args.review)
        print(f"Prediction : {label}")


if __name__ == "__main__":
    main()
