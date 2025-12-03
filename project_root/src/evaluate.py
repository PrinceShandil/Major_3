import json
from typing import List

import torch
from torch.utils.data import DataLoader
from transformers import MBartTokenizerFast, MBartForConditionalGeneration
import sacrebleu

from config import paths, model_cfg
from .dataset import TranslationDataset


def compute_bleu(model_dir: str, data_path: str, device: str = "cuda") -> float:
    tokenizer = MBartTokenizerFast.from_pretrained(model_dir)
    model = MBartForConditionalGeneration.from_pretrained(model_dir).to(device)

    dataset = TranslationDataset(
        data_path,
        tokenizer,
        max_source_length=model_cfg.max_source_length,
        max_target_length=model_cfg.max_target_length,
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    preds: List[str] = []
    refs: List[str] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            gen_ids = model.generate(
                **batch, max_length=model_cfg.max_target_length, num_beams=4
            )
            decoded_preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            decoded_refs = tokenizer.batch_decode(
                labels, skip_special_tokens=True
            )

            preds.extend(decoded_preds)
            refs.extend(decoded_refs)

    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    print(f"BLEU: {bleu:.2f}")
    return bleu


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_bleu("checkpoints/nmt_epoch1", paths.processed_nmt_test, device=device)
