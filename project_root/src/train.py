import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    MBartTokenizerFast,
    MBartForConditionalGeneration,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from config import paths, model_cfg, train_cfg
from .dataset import TranslationDataset, WSDClassifierDataset
from .wsd_classifier import WSDClassifier
from .utils_sense import (
    load_special_sense_tokens_from_lexicon,
    build_label_space_from_lexicon,
)


def add_special_tokens(tokenizer, model):
    special_sense_tokens = load_special_sense_tokens_from_lexicon()
    print(f"Adding {len(special_sense_tokens)} special sense tokens.")
    special_tokens = {"additional_special_tokens": special_sense_tokens}
    num_added = tokenizer.add_special_tokens(special_tokens)
    if num_added > 0:
        model.resize_token_embeddings(len(tokenizer))


def train_nmt(device: str = "cuda"):
    tokenizer = MBartTokenizerFast.from_pretrained(model_cfg.nmt_model_name)
    model = MBartForConditionalGeneration.from_pretrained(
        model_cfg.nmt_model_name
    ).to(device)

    add_special_tokens(tokenizer, model)

    train_dataset = TranslationDataset(
        paths.processed_nmt_train,
        tokenizer,
        max_source_length=model_cfg.max_source_length,
        max_target_length=model_cfg.max_target_length,
    )
    val_dataset = TranslationDataset(
        paths.processed_nmt_val,
        tokenizer,
        max_source_length=model_cfg.max_source_length,
        max_target_length=model_cfg.max_target_length,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=train_cfg.nmt_batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=train_cfg.nmt_batch_size, shuffle=False
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.nmt_learning_rate,
        weight_decay=train_cfg.weight_decay,
    )
    total_steps = len(train_loader) * train_cfg.nmt_num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=train_cfg.warmup_steps,
        num_training_steps=total_steps,
    )

    model.train()
    global_step = 0

    for epoch in range(train_cfg.nmt_num_epochs):
        epoch_loss = 0.0
        for batch in tqdm(train_loader, desc=f"NMT Epoch {epoch+1}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % train_cfg.logging_steps == 0:
                print(f"[NMT] Step {global_step}, loss = {loss.item():.4f}")

        print(
            f"[NMT] Epoch {epoch+1} avg loss = {epoch_loss / len(train_loader):.4f}"
        )

        # TODO: optional validation step using val_loader

        if (epoch + 1) % train_cfg.save_every_epochs == 0:
            out_dir = f"checkpoints/nmt_epoch{epoch+1}"
            os.makedirs(out_dir, exist_ok=True)
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            print(f"[NMT] Saved checkpoint to {out_dir}")


def train_wsd_classifier(device: str = "cuda"):
    label_names, label2id = build_label_space_from_lexicon()
    print(f"Classifier label space: {label_names}")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.clf_model_name)
    model = WSDClassifier(
        model_cfg.clf_model_name,
        num_labels=len(label_names),
    ).to(device)

    train_dataset = WSDClassifierDataset(
        paths.processed_clf_train,
        tokenizer,
        max_length=model_cfg.max_source_length,
        label2id=label2id,
    )
    val_dataset = WSDClassifierDataset(
        paths.processed_clf_val,
        tokenizer,
        max_length=model_cfg.max_source_length,
        label2id=label2id,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=train_cfg.clf_batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=train_cfg.clf_batch_size, shuffle=False
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.clf_learning_rate,
        weight_decay=train_cfg.weight_decay,
    )
    total_steps = len(train_loader) * train_cfg.clf_num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=train_cfg.warmup_steps,
        num_training_steps=total_steps,
    )

    global_step = 0

    for epoch in range(train_cfg.clf_num_epochs):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0

        for batch in tqdm(train_loader, desc=f"WSD Epoch {epoch+1}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")

            outputs = model(**batch, labels=labels)
            loss = outputs["loss"]
            logits = outputs["logits"]

            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            global_step += 1

            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if global_step % train_cfg.logging_steps == 0:
                print(f"[WSD] Step {global_step}, loss = {loss.item():.4f}")

        train_acc = correct / total if total > 0 else 0.0
        print(
            f"[WSD] Epoch {epoch+1} avg loss = {epoch_loss / len(train_loader):.4f}, "
            f"train acc = {train_acc:.4f}"
        )

        # TODO: evaluate on val_loader

        if (epoch + 1) % train_cfg.save_every_epochs == 0:
            out_path = f"checkpoints/wsd_epoch{epoch+1}.pt"
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "label2id": label2id,
                },
                out_path,
            )
            print(f"[WSD] Saved checkpoint to {out_path}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_nmt(device=device)
    train_wsd_classifier(device=device)
