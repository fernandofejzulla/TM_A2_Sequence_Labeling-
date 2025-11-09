"""
1. convert the IOB data to the correct data structure for token classification in Huggingface, convert the IOB data to the correct data structure for token 
classification in Huggingface (SOS!!! the data conversion is a necessary step for using the Huggingface training function)

2. Fine-tune a model with the default hyperparameter settings on the train set and evaluate 
the model on the test set

3 Extend the evaluation function so that it shows the Precision, Recall and F-score for each of 
the token labels (B- and I-) as well as the full entities (an entity is completely found if all the 
tokens of the entity are correctly labelled).

4. Extend the evaluation function so that it shows the Precision, Recall and F-score for each 
entity type (location, artefact, etc.)

5. Look up the definitions of macro- and micro-average scores and compute the macro- and 
micro average F1 scores over all entities
"""

import argparse
import os
import json
import collections
import itertools
import random
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from typing import List, Tuple, Dict
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoConfig, AutoModelForTokenClassification, DataCollatorForTokenClassification, TrainingArguments, Trainer
from seqeval.metrics import classification_report, precision_score, recall_score, f1_score

# Loading IOB Data (Step 1, Part A)
def read_iob(path: str) -> Tuple[List[List[str]], List[List[str]]]:
    s_words, s_labels = [], []
    words, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if words:
                    s_words.append(words); s_labels.append(labels)
                    words, labels = [], []
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            token, tag = parts[0], parts[-1]
            words.append(token); labels.append(tag)
    if words:
        s_words.append(words); s_labels.append(labels)
    return s_words, s_labels

# Create Label HuggingFace Mapping (Step 1, Part B)
def build_label_list(all_labels: List[List[str]]) -> List[str]:
    uniq = set(itertools.chain.from_iterable(all_labels))

    # make sure 'O' exists; if not, add it
    if "O" not in uniq:
        uniq.add("O")

    # exclude ONLY the 'O' label (capital letter O)
    labels = sorted([l for l in uniq if l != "O"])
    b_labels = sorted([l for l in labels if l.startswith("B-")])
    i_labels = sorted([l for l in labels if l.startswith("I-")])
    return ["O"] + b_labels + i_labels

def get_entity_types(label_list: List[str]) -> List[str]:
    return sorted({l[2:] for l in label_list if l.startswith(("B-", "I-"))})

# Tokenization and Alignment (Step 1, Part C)
def tokenize_and_align(tokenizer, words_batch, labels_batch, label2id):
    enc = tokenizer(words_batch, is_split_into_words=True, truncation=True, padding=False)
    aligned_labels = []
    for i in range(len(words_batch)):
        word_ids = enc.word_ids(batch_index=i)
        example_labels = labels_batch[i]
        prev_word_id = None
        label_ids = []
        for wid in word_ids:
            if wid is None:
                label_ids.append(-100)
            elif wid != prev_word_id:
                label_ids.append(label2id[example_labels[wid]])
            else:
                label_ids.append(-100)
            prev_word_id = wid
        aligned_labels.append(label_ids)
    enc["labels"] = aligned_labels
    return enc

# Dataset Stats (Step 2)
def label_distribution(labels: List[List[str]]) -> Dict[str, int]:
    counter = collections.Counter(itertools.chain.from_iterable(labels))
    return dict(sorted(counter.items(), key=lambda x: (-x[1], x[0])))

def entity_type_distribution(labels: List[List[str]]) -> Dict[str, int]:
    counter = collections.Counter()
    for sent in labels:
        for lab in sent:
            if lab.startswith(("B-", "I-")):
                counter[lab[2:]] += 1
    return dict(sorted(counter.items(), key=lambda x: (-x[1], x[0])))

# Evaluation Functions (Step 3, 4)
def decode_predictions(pred_logits, labels, id2label):
    """
    Convert model outputs + gold labels (with -100 on subtokens) into
    seqeval-ready sequences of label strings for *tokens only* (ignoring subtokens).
    """
    preds = np.argmax(pred_logits, axis=2)
    true_out, pred_out = [], []
    for p_seq, l_seq in zip(preds, labels):
        t_seq, pr_seq = [], []
        for p_id, l_id in zip(p_seq, l_seq):
            if l_id == -100:
                continue
            t_seq.append(id2label[l_id])
            pr_seq.append(id2label[p_id])
        true_out.append(t_seq)
        pred_out.append(pr_seq)
    return true_out, pred_out

# Table
def save_table(rows, headers, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    colw = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(h.ljust(colw[i]) for i, h in enumerate(headers)) + "\n")
        for r in rows:
            f.write("\t".join(str(r[i]).ljust(colw[i]) for i in range(len(headers))) + "\n")

# Evaluate per token label (Step 3)
def _flatten(seqs):
    return list(itertools.chain.from_iterable(seqs))

def token_label_tables(y_true, y_pred, entity_types):
    """
    Token-level BIO metrics (Precision/Recall/F1) per B-XXX and I-XXX label.
    Uses scikit-learn on flattened tokens. 'O' is excluded by passing an explicit label list.
    """
    label_order = [f"{p}{et}" for p in ("B-","I-") for et in entity_types]

    y_true_flat = _flatten(y_true)
    y_pred_flat = _flatten(y_pred)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true_flat, y_pred_flat,
        labels=label_order, average=None, zero_division=0
    )

    rows = []
    k = 0
    for prefix in ["B-","I-"]:
        for et in entity_types:
            rows.append([
                prefix.strip("-"),
                et,
                round(100*p[k], 2),
                round(100*r[k], 2),
                round(100*f1[k], 2),
            ])
            k += 1

    headers = ["Tag", "Entity", "Precision%", "Recall%", "F1%"]
    return headers, rows

# Full entity span evaluation (Step 4)
def entity_span_tables(y_true, y_pred, entity_types):
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    rows = []
    for et in entity_types:
        if et in report:
            p = round(100 * report[et]["precision"], 2)
            r = round(100 * report[et]["recall"], 2)
            f1 = round(100 * report[et]["f1-score"], 2)
        else:
            p = r = f1 = 0.0
        rows.append([et, p, r, f1])
    headers = ["Entity", "Precision%", "Recall%", "F1%"]
    return headers, rows, report

def macro_micro_from_report(report_dict, entity_types):
    """
    STEP 5 – Macro and Micro F1 scores over all entity types
    Macro = unweighted average
    Micro = weighted by frequency
    """
    per_f1 = []
    for et in entity_types:
        if et in report_dict and report_dict[et]["support"] > 0:
            per_f1.append(report_dict[et]["f1-score"])
        else:
            per_f1.append(0.0)
    macro_f1 = float(np.mean(per_f1)) if per_f1 else 0.0

    if "micro avg" in report_dict:
        micro_f1 = report_dict["micro avg"]["f1-score"]
    else:
        # should not happen with seqeval
        micro_f1 = 0.0
    return macro_f1, micro_f1

# main function
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=".", type=str)
    parser.add_argument("--train", default="train.txt", type=str)
    parser.add_argument("--val", default="val.txt", type=str)
    parser.add_argument("--test", default="test.txt", type=str)
    parser.add_argument("--model_name", default="distilbert-base-uncased", type=str)
    parser.add_argument("--outdir", default="ner_output", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)

    # STEP 1 – Load raw IOB dataset (tokens + labels)
    tr_words, tr_labels = read_iob(os.path.join(args.data_dir, args.train))
    va_words, va_labels = read_iob(os.path.join(args.data_dir, args.val))
    te_words, te_labels = read_iob(os.path.join(args.data_dir, args.test))

    print(f"Loaded datasets:")
    print(f"  Train sentences: {len(tr_words)}  tokens: {sum(len(s) for s in tr_words)}")
    print(f"  Val   sentences: {len(va_words)}  tokens: {sum(len(s) for s in va_words)}")
    print(f"  Test  sentences: {len(te_words)}  tokens: {sum(len(s) for s in te_words)}\n")

    # Stats for report
    tok_dist = label_distribution(tr_labels + va_labels + te_labels)
    ent_dist = entity_type_distribution(tr_labels + va_labels + te_labels)
    print("Label distribution:", tok_dist)
    print("Entity-type counts:", ent_dist)

    # STEP 1 - Build HuggingFace label maps
    label_list = build_label_list(tr_labels + va_labels + te_labels)
    entity_types = get_entity_types(label_list)
    id2label = {i: l for i, l in enumerate(label_list)}
    label2id = {l: i for i, l in id2label.items()}
    print("\nLabel list:", label_list)
    print("Entity types:", entity_types, "\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def to_dataset(words, labels):
        return Dataset.from_dict({"tokens": words, "ner_tags": labels})

    raw = DatasetDict({
        "train": to_dataset(tr_words, tr_labels),
        "validation": to_dataset(va_words, va_labels),
        "test": to_dataset(te_words, te_labels)
    })

    def preprocess(batch):
        return tokenize_and_align(tokenizer, batch["tokens"], batch["ner_tags"], label2id)

    # STEP 1 - Fully convert data to HF tokenized format
    tokenized = raw.map(preprocess, batched=True, remove_columns=["tokens", "ner_tags"])

    # STEP 2 – Define NER model and default HF training config
    config = AutoConfig.from_pretrained(args.model_name,
                                        num_labels=len(label_list),
                                        id2label=id2label,
                                        label2id=label2id)
    model = AutoModelForTokenClassification.from_pretrained(args.model_name, config=config)
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    os.makedirs(args.outdir, exist_ok=True)
    try:
    # New(er) transformers (v4.x)
        training_args = TrainingArguments(
            output_dir=args.outdir,
            learning_rate=5e-5,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            seed=args.seed,
            logging_steps=50,
            report_to=[]
    )
    except TypeError:
   
        training_args = TrainingArguments(
            output_dir=args.outdir,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            seed=args.seed,
    )

    # Minimal metric callback for training logs
    def trainer_metrics(eval_pred):
        logits, labels = eval_pred
        y_true, y_pred = decode_predictions(logits, labels, id2label)
        return {
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred)
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=trainer_metrics
    )

    print("\n==== TRAINING (STEP 2) ====")
    trainer.train()

    print("\n==== EVALUATION ON TEST SET ====")
    test_out = trainer.predict(tokenized["test"])
    y_true, y_pred = decode_predictions(test_out.predictions, test_out.label_ids, id2label)

    # STEP 3 – Token-level metrics
    headers_tok, rows_tok = token_label_tables(y_true, y_pred, entity_types)
    print("\nToken-level (B/I) metrics:")
    print("\t".join(headers_tok))
    for r in rows_tok:
        print("\t".join(map(str, r)))
    save_table(rows_tok, headers_tok, os.path.join("results", "token_level_BI_per_entity.tsv"))

    # STEP 4 – Entity-level span metrics 
    headers_ent, rows_ent, report = entity_span_tables(y_true, y_pred, entity_types)
    print("\nFull-entity span metrics:")
    print("\t".join(headers_ent))
    for r in rows_ent:
        print("\t".join(map(str, r)))
    save_table(rows_ent, headers_ent, os.path.join("results", "entity_span_per_entity.tsv"))

    # STEP 5 – Macro & Micro F1 scores
    macro_f1, micro_f1 = macro_micro_from_report(report, entity_types)
    print(f"\nMacro-F1: {macro_f1:.4f}")
    print(f"Micro-F1: {micro_f1:.4f}")
    save_table([[round(100*macro_f1,2), round(100*micro_f1,2)]],
               ["MacroF1%", "MicroF1%"],
               os.path.join("results", "macro_micro.tsv"))

    # Save dataset stats for report
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "label_distribution.json"), "w") as f:
        json.dump(tok_dist, f, indent=2)
    with open(os.path.join("results", "entity_token_counts.json"), "w") as f:
        json.dump(ent_dist, f, indent=2)

    print("\nAll required outputs saved in ./results/")

if __name__ == "__main__":
    main()