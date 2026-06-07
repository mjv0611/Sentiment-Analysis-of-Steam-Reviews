# TF-IDF + classical ML baselines (NB, LR, SVM) and BERT fine-tuning.
# Run clean_data.py first. Flags: --skip-bert, --skip-classic

import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score

os.makedirs("models",  exist_ok=True)
os.makedirs("results", exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument('--skip-bert',    action='store_true', help='Skip BERT training')
parser.add_argument('--skip-classic', action='store_true', help='Skip classical models')
args = parser.parse_args()

print("Loading splits...")
train_df = pd.read_csv('data/train.csv')
dev_df   = pd.read_csv('data/dev.csv')
test_df  = pd.read_csv('data/test.csv')

print(f"  Train: {len(train_df):,}  Dev: {len(dev_df):,}  Test: {len(test_df):,}")

y_train = train_df['label'].values
y_dev   = dev_df['label'].values
y_test  = test_df['label'].values

print("\nFitting TF-IDF vectorizer...")
vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=5,
    sublinear_tf=True,    # log(1+tf), dampens long-review dominance
    stop_words='english'
)

X_train = vectorizer.fit_transform(train_df['review'])
X_dev   = vectorizer.transform(dev_df['review'])
X_test  = vectorizer.transform(test_df['review'])

print(f"  Feature matrix: {X_train.shape}")
pickle.dump(vectorizer, open('models/tfidf_vectorizer.pkl', 'wb'))
print("  Saved models/tfidf_vectorizer.pkl")

dev_results  = {}
test_results = {}
results_rows = []

if not args.skip_classic:
    print("\n--- Naive Bayes ---")
    nb = MultinomialNB(alpha=1.0)
    nb.fit(X_train, y_train)
    nb_dev  = nb.predict(X_dev)
    nb_test = nb.predict(X_test)
    dev_results['Naive Bayes']  = nb_dev
    test_results['Naive Bayes'] = nb_test
    pickle.dump(nb, open('models/nb_model.pkl', 'wb'))
    print(classification_report(y_dev, nb_dev, target_names=['Not Rec', 'Rec']))

    print("\n--- Logistic Regression ---")
    lr = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        solver='saga',
        max_iter=1000,
        n_jobs=-1,
        random_state=42
    )
    lr.fit(X_train, y_train)
    lr_dev  = lr.predict(X_dev)
    lr_test = lr.predict(X_test)
    dev_results['Logistic Regression']  = lr_dev
    test_results['Logistic Regression'] = lr_test
    pickle.dump(lr, open('models/lr_model.pkl', 'wb'))
    print(classification_report(y_dev, lr_dev, target_names=['Not Rec', 'Rec']))

    print("\n--- LinearSVC ---")
    svm = LinearSVC(
        C=1.0,
        class_weight='balanced',
        max_iter=2000,
        random_state=42
    )
    svm.fit(X_train, y_train)
    svm_dev  = svm.predict(X_dev)
    svm_test = svm.predict(X_test)
    dev_results['SVM']  = svm_dev
    test_results['SVM'] = svm_test
    pickle.dump(svm, open('models/svm_model.pkl', 'wb'))
    print(classification_report(y_dev, svm_dev, target_names=['Not Rec', 'Rec']))

    print("\n=== Dev set comparison ===")
    dev_rows = []
    for name, preds in dev_results.items():
        r = classification_report(y_dev, preds, output_dict=True)
        dev_rows.append({
            'Model':     name,
            'Acc':       round(r['accuracy'], 4),
            'Macro F1':  round(r['macro avg']['f1-score'], 4),
            'NotRec F1': round(r['0']['f1-score'], 4),
            'Rec F1':    round(r['1']['f1-score'], 4),
        })
    print(pd.DataFrame(dev_rows).to_string(index=False))

bert_test_preds  = None
bert_test_labels = None

if not args.skip_bert:
    print("\n--- BERT fine-tuning ---")
    import torch
    from torch.nn import CrossEntropyLoss
    from torch.utils.data import DataLoader
    from transformers import (BertTokenizer, BertForSequenceClassification,
                              TrainingArguments, Trainer)
    from datasets import Dataset

    tokenizer_bert = BertTokenizer.from_pretrained('bert-base-uncased')

    def tokenize(batch):
        return tokenizer_bert(
            batch['review'],
            padding='max_length',
            truncation=True,
            max_length=256
        )

    print("  Tokenizing...")
    hf_train = Dataset.from_pandas(train_df[['review', 'label']].reset_index(drop=True))
    hf_dev   = Dataset.from_pandas(dev_df[['review', 'label']].reset_index(drop=True))
    hf_test  = Dataset.from_pandas(test_df[['review', 'label']].reset_index(drop=True))

    hf_train = hf_train.map(tokenize, batched=True)
    hf_dev   = hf_dev.map(tokenize, batched=True)
    hf_test  = hf_test.map(tokenize, batched=True)

    hf_train = hf_train.with_format('torch', columns=['input_ids', 'attention_mask', 'label'])
    hf_dev   = hf_dev.with_format('torch', columns=['input_ids', 'attention_mask', 'label'])
    hf_test  = hf_test.with_format('torch', columns=['input_ids', 'attention_mask', 'label'])

    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    total     = len(y_train)
    weights   = torch.tensor(
        [total / (2 * neg_count), total / (2 * pos_count)],
        dtype=torch.float
    )
    print(f"  Class weights: {weights}")

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels  = inputs.pop('labels')
            outputs = model(**inputs)
            loss    = CrossEntropyLoss(
                weight=weights.to(outputs.logits.device)
            )(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {'macro_f1': f1_score(labels, preds, average='macro')}

    model = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2
    )

    training_args = TrainingArguments(
        output_dir='models/bert',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='macro_f1',
        fp16=torch.cuda.is_available(),
        report_to='none',
        logging_steps=200,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=hf_train,
        eval_dataset=hf_dev,
        compute_metrics=compute_metrics,
    )

    print("  Training BERT...")
    trainer.train()
    trainer.save_model('models/bert_best')
    print("  Saved models/bert_best/")

    print("  Evaluating BERT on test set...")
    bert_model = BertForSequenceClassification.from_pretrained('models/bert_best')
    bert_model.eval()
    loader = DataLoader(hf_test, batch_size=64)
    bert_preds, bert_labels = [], []

    with torch.no_grad():
        for batch in loader:
            logits = bert_model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask']
            ).logits
            bert_preds.extend(torch.argmax(logits, 1).cpu().numpy())
            bert_labels.extend(batch['label'].cpu().numpy())

    bert_test_preds  = bert_preds
    bert_test_labels = bert_labels
    test_results['BERT'] = bert_preds

    print(classification_report(bert_labels, bert_preds, target_names=['Not Rec', 'Rec']))

print("\n=== Final test set results ===")

for name, preds in test_results.items():
    truth = bert_test_labels if name == 'BERT' else y_test
    r = classification_report(truth, preds, output_dict=True)
    results_rows.append({
        'Model':     name,
        'Accuracy':  round(r['accuracy'], 4),
        'Macro F1':  round(r['macro avg']['f1-score'], 4),
        'NotRec F1': round(r['0']['f1-score'], 4),
        'Rec F1':    round(r['1']['f1-score'], 4),
    })

df_results = pd.DataFrame(results_rows)
print(df_results.to_string(index=False))
df_results.to_csv('results/final_results.csv', index=False)
print("Saved results/final_results.csv")

# LaTeX table
print("\n--- LaTeX table (paste into your paper) ---")
print("\\begin{table}[h]")
print("  \\centering\\small")
print("  \\begin{tabular}{lcccc}")
print("    \\hline")
print("    \\textbf{Model} & \\textbf{Acc} & \\textbf{Macro F1} & \\textbf{NotRec F1} & \\textbf{Rec F1} \\\\")
print("    \\hline")
for _, row in df_results.iterrows():
    print(f"    {row['Model']:<22} & {row['Accuracy']} & {row['Macro F1']} & {row['NotRec F1']} & {row['Rec F1']} \\\\")
print("    \\hline")
print("  \\end{tabular}")
print("  \\caption{Test set results across 37 Steam games. Macro F1 is the primary metric due to class imbalance.}")
print("  \\label{tab:results}")
print("\\end{table}")

if test_results:
    print("\nGenerating confusion matrices...")
    n_models = len(test_results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, (name, preds) in zip(axes, test_results.items()):
        truth = bert_test_labels if name == 'BERT' else y_test
        cm = confusion_matrix(truth, preds)
        sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                    xticklabels=['Not Rec', 'Rec'],
                    yticklabels=['Not Rec', 'Rec'])
        ax.set_title(name, fontsize=11)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')

    plt.tight_layout()
    plt.savefig('results/confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved results/confusion_matrices.png")

# per-game accuracy (LR)
if 'Logistic Regression' in test_results:
    print("\nGenerating per-game accuracy breakdown...")
    err_df = test_df.copy().reset_index(drop=True)
    err_df['word_count'] = err_df['review'].str.split().str.len()
    err_df['lr_pred']    = test_results['Logistic Regression']
    err_df['correct']    = err_df['label'] == err_df['lr_pred']

    by_game = err_df.groupby('game').agg(
        n=('label', 'count'),
        pos_rate=('label', 'mean'),
        lr_accuracy=('correct', 'mean')
    ).round(3).sort_values('lr_accuracy')

    print(by_game.to_string())
    by_game.to_csv('results/per_game_accuracy.csv')
    print("  Saved results/per_game_accuracy.csv")


# error analysis
if 'Logistic Regression' in test_results:
    print("\nRunning error analysis...")
    err_df['word_count'] = err_df['review'].str.split().str.len()

    fn = err_df[(err_df['label'] == 0) & (err_df['lr_pred'] == 1)]
    fp = err_df[(err_df['label'] == 1) & (err_df['lr_pred'] == 0)]

    lines = []
    lines.append("ERROR ANALYSIS — Logistic Regression on test set")
    lines.append("=" * 60)
    lines.append(f"False negatives (actual=Not Rec, predicted=Rec): {len(fn):,}")
    lines.append(f"False positives (actual=Rec, predicted=Not Rec): {len(fp):,}")
    lines.append("")

    lines.append("--- Accuracy by review length ---")
    for max_len in [5, 10, 20, 50, 100]:
        sub = err_df[err_df['word_count'] <= max_len]
        if len(sub) > 0:
            acc = sub['correct'].mean()
            lines.append(f"  <= {max_len:3d} words  n={len(sub):6,}  accuracy={acc:.3f}")
    lines.append("")

    lines.append("--- Sample false negatives (missed Not Recommended) ---")
    for _, row in fn.sample(min(10, len(fn)), random_state=1).iterrows():
        lines.append(f"  [{row['game']}] [{row['word_count']} words]")
        lines.append(f"  {row['review'][:300]}")
        lines.append("")

    with open('results/error_analysis.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print("  Saved results/error_analysis.txt")

print("\nAll done.")
print("Check results/ for figures, final_results.csv, and error_analysis.txt.")
