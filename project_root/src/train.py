import os
import json
from typing import List, Dict, Any

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from transformers import (
    MBartTokenizerFast,
    MBartForConditionalGeneration,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from config import paths, model_cfg, train_cfg
from .dataset import TranslationDataset, WSDClassifierDataset
from .utils_sense import (
    load_special_sense_tokens_from_lexicon,
    build_label_space_from_lexicon,
)
from .wsd_classifier import WSDClassifier


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


# ============================================================
#                    NMT TRAINING (mBART)
# ============================================================

def train_nmt(device: str = "cuda"):
    print("=== NMT TRAINING START ===")

    # 1) Load tokenizer & model
    tokenizer = MBartTokenizerFast.from_pretrained(model_cfg.nmt_model_name)

    # ✅ IMPORTANT: set language codes for mBART-50
    # Hindi source, English target
    tokenizer.src_lang = "hi_IN"
    tokenizer.tgt_lang = "en_XX"

    model = MBartForConditionalGeneration.from_pretrained(
        model_cfg.nmt_model_name
    ).to(device)

    # 2) Add special <sense_*> tokens to tokenizer & model embeddings
    special_sense_tokens = load_special_sense_tokens_from_lexicon(paths.lexicon_path)
    if special_sense_tokens:
        print(f"Adding {len(special_sense_tokens)} special sense tokens.")
        added = tokenizer.add_tokens(list(special_sense_tokens))
        if added > 0:
            model.resize_token_embeddings(len(tokenizer))

    # 3) Load train/val data
    train_data = load_jsonl(paths.processed_nmt_train)
    val_data = load_jsonl(paths.processed_nmt_val)

    print(f"NMT train examples: {len(train_data)}")
    print(f"NMT val examples:   {len(val_data)}")

    train_dataset = TranslationDataset(
        train_data,
        tokenizer,
        max_source_len=model_cfg.max_source_length,
        max_target_len=model_cfg.max_target_length,
    )
    val_dataset = TranslationDataset(
        val_data,
        tokenizer,
        max_source_len=model_cfg.max_source_length,
        max_target_len=model_cfg.max_target_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.nmt_batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=train_dataset.collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.nmt_batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_dataset.collate_fn,
    )

    # 4) Optimizer & scheduler
    optimizer = AdamW(model.parameters(), lr=train_cfg.nmt_learning_rate)
    num_training_steps = train_cfg.nmt_num_epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=train_cfg.warmup_steps,
        num_training_steps=num_training_steps,
    )

    global_step = 0
    model.train()

    # 5) Training loop
    for epoch in range(train_cfg.nmt_num_epochs):
        print(f"\n=== NMT Epoch {epoch+1}/{train_cfg.nmt_num_epochs} ===")
        epoch_loss = 0.0

        for batch in tqdm(train_loader, desc=f"NMT Epoch {epoch+1}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % train_cfg.gradient_accumulation_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_train_loss = epoch_loss / max(1, len(train_loader))
        print(f"NMT Epoch {epoch+1} - Train loss: {avg_train_loss:.4f}")

        # 6) Simple validation (optional loss)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="NMT Val"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                val_loss += outputs.loss.item()
        val_loss = val_loss / max(1, len(val_loader))
        print(f"NMT Epoch {epoch+1} - Val   loss: {val_loss:.4f}")

        model.train()

        # 7) Save checkpoint
        ckpt_dir = os.path.join("checkpoints", f"nmt_epoch{epoch+1}")
        os.makedirs(ckpt_dir, exist_ok=True)
        print(f"Saving NMT checkpoint to {ckpt_dir}")
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)

    print("=== NMT TRAINING DONE ===")


# ============================================================
#                 WSD CLASSIFIER TRAINING
# ============================================================

def train_wsd(device: str = "cuda"):
    print("\n=== WSD CLASSIFIER TRAINING START ===")

    # 1) Label space from lexicon
    label_names, label2id = build_label_space_from_lexicon(paths.lexicon_path)
    id2label = {v: k for k, v in label2id.items()}
    num_labels = len(label_names)

    print(f"WSD labels ({num_labels}): {label_names}")

    # 2) Tokenizer & model
    clf_tokenizer = AutoTokenizer.from_pretrained(model_cfg.clf_model_name)
    clf_model = WSDClassifier(
        model_cfg.clf_model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    # 3) Data
    train_data = load_jsonl(paths.processed_clf_train)
    val_data = load_jsonl(paths.processed_clf_val)

    print(f"WSD train examples: {len(train_data)}")
    print(f"WSD val examples:   {len(val_data)}")

    train_dataset = WSDClassifierDataset(
        train_data,
        clf_tokenizer,
        max_length=model_cfg.max_source_length,
        label2id=label2id,
    )
    val_dataset = WSDClassifierDataset(
        val_data,
        clf_tokenizer,
        max_length=model_cfg.max_source_length,
        label2id=label2id,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.clf_batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=train_dataset.collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.clf_batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_dataset.collate_fn,
    )

    optimizer = AdamW(clf_model.parameters(), lr=train_cfg.clf_learning_rate)
    num_training_steps = train_cfg.clf_num_epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=train_cfg.warmup_steps,
        num_training_steps=num_training_steps,
    )

    global_step = 0
    clf_model.train()

    for epoch in range(train_cfg.clf_num_epochs):
        print(f"\n=== WSD Epoch {epoch+1}/{train_cfg.clf_num_epochs} ===")
        epoch_loss = 0.0
        correct = 0
        total = 0

        for batch in tqdm(train_loader, desc=f"WSD Epoch {epoch+1}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = clf_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs["loss"]
            logits = outputs["logits"]

            loss.backward()
            epoch_loss += loss.item()
            global_step += 1

            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if global_step % train_cfg.gradient_accumulation_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        train_acc = correct / max(1, total)
        avg_train_loss = epoch_loss / max(1, len(train_loader))
        print(f"WSD Epoch {epoch+1} - Train loss: {avg_train_loss:.4f}, acc: {train_acc:.4f}")

        # simple val
        clf_model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="WSD Val"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = clf_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs["loss"]
                logits = outputs["logits"]
                val_loss += loss.item()

                preds = torch.argmax(logits, dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(1, val_total)
        val_loss = val_loss / max(1, len(val_loader))
        print(f"WSD Epoch {epoch+1} - Val loss: {val_loss:.4f}, acc: {val_acc:.4f}")

        clf_model.train()

        # save classifier checkpoint
        ckpt_path = os.path.join("checkpoints", f"wsd_epoch{epoch+1}.pt")
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        print(f"Saving WSD checkpoint to {ckpt_path}")
        torch.save(
            {
                "model_state_dict": clf_model.state_dict(),
                "label2id": label2id,
                "id2label": id2label,
            },
            ckpt_path,
        )

    print("=== WSD CLASSIFIER TRAINING DONE ===")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1) Train NMT with sense tags
    train_nmt(device=device)

    # 2) Train WSD classifier
    train_wsd(device=device)
