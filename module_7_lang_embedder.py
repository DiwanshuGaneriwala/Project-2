from typing import Dict, Any, List, Union
import numpy as np
import torch
import torch.nn as nn

class LanguageConditionEmbeddingGenerator(nn.Module):
    ISO_VOCAB = {
        "<UNK>": 0,
        "en": 1,
        "hi": 2,
        "fr": 3,
        "ko": 4,
        "es": 5,
        "de": 6,
        "zh": 7,
        "ja": 8,
        "ru": 9,
        "ar": 10
    }

    def __init__(self, embedding_dim: int = 64):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = len(self.ISO_VOCAB)

        self.embedding_layer = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embedding_dim
        )

        torch.manual_seed(42)
        nn.init.normal_(self.embedding_layer.weight, mean=0.0, std=0.02)

    def get_code_index(self, iso_code: str) -> int:
        clean_code = iso_code.strip().lower().split('-')[0]
        return self.ISO_VOCAB.get(clean_code, self.ISO_VOCAB["<UNK>"])

    def generate_single_embedding(self, iso_code: str) -> Dict[str, Any]:
        idx = self.get_code_index(iso_code)
        tensor_idx = torch.tensor([idx], dtype=torch.long)

        with torch.no_grad():
            embedding_tensor = self.embedding_layer(tensor_idx).squeeeze(0)

        return {
            "iso_code": iso_code,
            "vocab_index": idx,
            "embedding_dim": self.embedding_dim,
            "embedding_vector": embedding_tensor.tolist()
        }

    def generate_weight_multilingual_embedding(self, detected_languages: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not detected_languages:
            return self.generated_single_embedding("<UNK>")

        fused_vector = torch.zeros(self.embedding_dim, dtype=torch.float32)
        total_prob = 0.0

        for item in detected_languages:
            code = item.get("code", "<UNK>")
            prob = float(item.get("probability", 0.0))

            idx = self.get_code_index(code)
            tensor_idx = torch.tensor([idx], dtype=torch.long)

            with torch.no_grad():
                vec = self.embedding_layer(tensor_idx).squeeze(0)

            fused_vector += vec * prob
            total_prob += prob

        if total_prob > 0:
            fused_vector /= total_prob

        return {
            "primary_code": detected_languages[0].get("code", "<UKN>"),
            "embedding_dim": self.embedding_dim,
            "fussed_embedding_vector": fused_vector.tolist()
        }

if __name__ == "__main__":
    embedder = LanguageConditionEmbeddingGenerator(embedding_dim=64)
    res_en = embedder.generate_single_embedding("en")
    print("--- Test 1: Single ISO Embedding ('en') ---")
    print(f"Dimmension: {res_en['embedding_dim']} | Vocab Index: {res_en['vocab_index']}")
    print(f"First 5 vector values: {res_en['embedding_vector'][:5]}")

    mock_module6_output = [
        {"code": "hi", "probability": 0.75},
        {"code": "en", "probability": 0.25},
    ]
    res_fused = embedder.generate_weight_multilingual_embedding(mock_module6_output)
    print("\n--- Test 2: Weight Multilingual Vector (Hindi 75% + English 25%) ---")
    print(f"Dimensional: {res_fused['embedding_dim']}")
    print(f"First 5 fused vector values: {res_fused['fused_embedding_vector'][:5]}")