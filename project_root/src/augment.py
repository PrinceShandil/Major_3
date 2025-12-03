import os
from typing import List, Dict, Any

import torch
from tqdm import tqdm
from transformers import MarianMTModel, MarianTokenizer

from config import paths
from .preprocess import save_jsonl


class BackTranslator:
    """
    Backtranslation: English → Hindi using pre-trained Marian model.
    """

    def __init__(self, device: str = "cuda"):
        model_name = "Helsinki-NLP/opus-mt-en-hi"
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name).to(device)
        self.device = device

    def generate_synthetic_hindi(
        self,
        english_sentences: List[str],
        batch_size: int = 16,
        max_length: int = 128,
    ) -> List[Dict[str, str]]:
        synthetic_data: List[Dict[str, str]] = []

        for i in tqdm(
            range(0, len(english_sentences), batch_size),
            desc="Back-translating (En→Hi)",
        ):
            batch = english_sentences[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(self.device)

            with torch.no_grad():
                gen_ids = self.model.generate(
                    **inputs, max_length=max_length, num_beams=4
                )

            hi_trans = self.tokenizer.batch_decode(
                gen_ids, skip_special_tokens=True
            )

            for en, hi in zip(batch, hi_trans):
                synthetic_data.append({"en": en, "hi": hi.strip()})

        return synthetic_data


def main():
    # Example usage: assume you have monolingual English lines containing homographs
    monolingual_en_path = "data/raw/monolingual_en_for_bt.txt"
    if not os.path.exists(monolingual_en_path):
        print(
            f"{monolingual_en_path} not found. Create it with English sentences containing your homograph lemmas."
        )
        return

    with open(monolingual_en_path, "r", encoding="utf-8") as f:
        english_lines = [l.strip() for l in f if l.strip()]

    bt = BackTranslator(device="cuda" if torch.cuda.is_available() else "cpu")
    synthetic_pairs = bt.generate_synthetic_hindi(english_lines)

    save_jsonl(synthetic_pairs, paths.synthetic_raw_path)
    print(f"✅ Saved synthetic En–Hi pairs to {paths.synthetic_raw_path}")


if __name__ == "__main__":
    main()
