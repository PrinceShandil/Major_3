import json
from typing import Dict, Tuple

import torch
from transformers import (
    AutoTokenizer,
    MBartTokenizerFast,
    MBartForConditionalGeneration,
)

from config import paths, model_cfg
from .wsd_classifier import WSDClassifier
from .utils_sense import build_label_space_from_lexicon


def load_lexicon() -> Dict:
    """Load Hindi→sense lexicon."""
    with open(paths.lexicon_path, "r", encoding="utf-8") as f:
        return json.load(f)


def inject_tag_after_homograph(hindi_text: str, sense_name: str, lexicon: Dict) -> str:
    """
    Insert <sense_name> right after the first homograph token found in the sentence.
    Fallback: append tag at the end if no homograph token is found.
    """
    tag = f"<{sense_name}>"
    tokens = hindi_text.split()

    # try exact match with lexicon keys
    for i, tok in enumerate(tokens):
        if tok in lexicon:
            tokens.insert(i + 1, tag)
            return " ".join(tokens)

    # fallback: append
    return hindi_text + " " + tag


def load_models(device: str = "cuda"):
    """
    Load:
      - WSD Classifier (Hindi → sense)
      - NMT model (tagged Hindi → English)
      - Lexicon and label mappings
    """
    # 1) Label space from lexicon
    label_names, label2id = build_label_space_from_lexicon(paths.lexicon_path)
    id2label = {v: k for k, v in label2id.items()}

    # 2) Load classifier tokenizer & model
    clf_tokenizer = AutoTokenizer.from_pretrained(model_cfg.clf_model_name)
    clf_model = WSDClassifier(
        model_cfg.clf_model_name,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    # Load classifier checkpoint
    clf_ckpt_path = "checkpoints/wsd_epoch1.pt"  # adjust epoch if needed
    state = torch.load(clf_ckpt_path, map_location=device)
    clf_model.load_state_dict(state["model_state_dict"])
    clf_model.eval()

    # 3) Load NMT model + tokenizer (from fine-tuned checkpoint or base model)
    # Here we assume you want to use nmt_epoch1
    nmt_ckpt_dir = "checkpoints/nmt_epoch1"  # adjust epoch if needed
    nmt_tokenizer = MBartTokenizerFast.from_pretrained(nmt_ckpt_dir)

    # ✅ IMPORTANT: set language codes for mBART-50
    nmt_tokenizer.src_lang = "hi_IN"   # Hindi
    nmt_tokenizer.tgt_lang = "en_XX"   # English

    nmt_model = MBartForConditionalGeneration.from_pretrained(nmt_ckpt_dir).to(device)
    nmt_model.eval()

    # 4) Load lexicon
    lexicon = load_lexicon()

    return clf_model, clf_tokenizer, id2label, nmt_model, nmt_tokenizer, lexicon


def translate_with_disambiguation(
    hindi_text: str,
    clf_model,
    clf_tokenizer,
    id2label,
    nmt_model,
    nmt_tokenizer,
    lexicon,
    device: str = "cuda",
) -> Tuple[str, str, str]:
    """
    End-to-end:
      1. WSD classifier predicts sense for the homograph.
      2. Insert <sense_* > tag in Hindi sentence.
      3. NMT translates tagged Hindi into English.

    Returns:
      (translation, predicted_sense_name, tagged_hindi)
    """
    # 1) WSD Step: predict sense
    clf_inputs = clf_tokenizer(
        hindi_text,
        return_tensors="pt",
        truncation=True,
        max_length=model_cfg.max_source_length,
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = clf_model(**clf_inputs)
        logits = outputs["logits"]
        probs = torch.softmax(logits, dim=-1)
        pred_id = probs.argmax(dim=-1).item()
        predicted_sense_name = id2label[pred_id]

    # 2) Tag injection (after homograph)
    tagged_hi = inject_tag_after_homograph(hindi_text, predicted_sense_name, lexicon)

    # 3) NMT translation
    nmt_inputs = nmt_tokenizer(
        tagged_hi,
        return_tensors="pt",
        truncation=True,
        max_length=model_cfg.max_source_length,
        padding=True,
    ).to(device)

    with torch.no_grad():
        gen_ids = nmt_model.generate(
            **nmt_inputs,
            max_length=model_cfg.max_target_length,
            num_beams=4,
        )

    translation = nmt_tokenizer.batch_decode(
        gen_ids, skip_special_tokens=True
    )[0].strip()

    return translation, predicted_sense_name, tagged_hi


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device for inference: {device}")

    (
        clf_model,
        clf_tokenizer,
        id2label,
        nmt_model,
        nmt_tokenizer,
        lexicon,
    ) = load_models(device=device)

    print("Models loaded. You can now type Hindi sentences (with homographs).")

    while True:
        hindi_text = input("\nEnter a Hindi sentence (or 'quit'): ").strip()
        if hindi_text.lower() == "quit":
            break

        translation, sense_name, tagged_hi = translate_with_disambiguation(
            hindi_text,
            clf_model,
            clf_tokenizer,
            id2label,
            nmt_model,
            nmt_tokenizer,
            lexicon,
            device=device,
        )

        print(f"\nTagged Hindi:   {tagged_hi}")
        print(f"Predicted sense: {sense_name}")
        print(f"Translation:     {translation}")


if __name__ == "__main__":
    main()
