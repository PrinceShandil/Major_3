import json
from typing import Dict

import torch
from transformers import (
    AutoTokenizer,
    MBartTokenizerFast,
    MBartForConditionalGeneration,
)

from config import paths, model_cfg
from .wsd_classifier import WSDClassifier
from .utils_sense import build_label_space_from_lexicon, load_special_sense_tokens_from_lexicon


def load_lexicon() -> Dict:
    with open(paths.lexicon_path, "r", encoding="utf-8") as f:
        return json.load(f)


def inject_tag_after_homograph(hindi_text: str, sense_name: str, lexicon: Dict) -> str:
    """
    Insert <sense_name> right after the first homograph token found in the sentence.
    Fallback: append at end if no known homograph token is found.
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
    # load label space & classifier
    label_names, label2id = build_label_space_from_lexicon()
    id2label = {v: k for k, v in label2id.items()}

    clf_tokenizer = AutoTokenizer.from_pretrained(model_cfg.clf_model_name)
    clf_model = WSDClassifier(
        model_cfg.clf_model_name,
        num_labels=len(label_names),
    ).to(device)
    # load classifier checkpoint manually (choose whichever epoch you want)
    clf_ckpt = "checkpoints/wsd_epoch1.pt"
    state = torch.load(clf_ckpt, map_location=device)
    clf_model.load_state_dict(state["model_state_dict"])
    clf_model.eval()

    # load NMT model
    nmt_ckpt = "checkpoints/nmt_epoch1"
    nmt_tokenizer = MBartTokenizerFast.from_pretrained(nmt_ckpt)
    nmt_model = MBartForConditionalGeneration.from_pretrained(nmt_ckpt).to(device)
    nmt_model.eval()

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
):
    # 1) WSD Step
    inputs = clf_tokenizer(
        hindi_text,
        return_tensors="pt",
        truncation=True,
        max_length=model_cfg.max_source_length,
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = clf_model(**inputs)
        logits = outputs["logits"]
        probs = torch.softmax(logits, dim=-1)
        pred_id = probs.argmax(dim=-1).item()
        predicted_sense_name = id2label[pred_id]

    # 2) Tag injection at homograph position
    tagged_hi = inject_tag_after_homograph(hindi_text, predicted_sense_name, lexicon)

    # 3) NMT Translation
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
    (
        clf_model,
        clf_tokenizer,
        id2label,
        nmt_model,
        nmt_tokenizer,
        lexicon,
    ) = load_models(device=device)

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
        print(f"Tagged Hindi: {tagged_hi}")
        print(f"Predicted sense: {sense_name}")
        print(f"Translation: {translation}")


if __name__ == "__main__":
    main()
