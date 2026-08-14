from typing import Dict, Any, List, Union, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

class TargetTransformerEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        embedding_dim: int = 768,
        device: Optional[str] = None,
        shared_backbone = None
    ):
        super().__init__()
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self._tokenizer = None

        if shared_backbone is not None:
            self._backbone = shared_backbone.to(self.device)
        else:
            self._backbone = None

    def _load_model(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._backbone is None:
            self._backbone = AutoModel.from_pretrained(self.model_name).to(self.device)
            self._backbone.eval()

    def _mean_pooling(self, model_output, attention_mask: torch.Tensor) -> torch.Tensor:
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask

    def encode_text(self, text: str, max_length: int = 512) -> Dict[str, Any]:
        if not text or not text.strip():
            return {
                "embedding_dim": self.embedding_dim,
                "target_vector": [0.0] * self.embedding_dim,
                "sequence_hidden_states": [],
                "token_count": 0
            }

        self._load_model()

        encoded = self._tokenizer(
            text, 
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self._backbone(**encoded)
            pooled_embedding = self._mean_pooling(outputs, encoded["attention_mask"])
            normalized_embedding = F.normalize(pooled_embedding, p=2, dim=1)

        target_vec = normalized_embedding.squeeze(0).cpu().tolist()
        hidden_states = outputs.last_hidden_state.squeeze(0).cpu().tolist()

        return {
            "embedding_dim": len(target_vec),
            "target_vector": target_vec,
            "sequence_length": outputs.last_hidden_state.size(1),
            "sequence_hidden_states": hidden_states,
            "token_count": int(encoded["attention_mask"].sum().item())
        }

    def encode_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not chunks:
            return {
                "chunk_counts": 0,
                "target_vector": [0.0] * self.embedding_dim
            }

        self._load_model()
        chunk_vectors = []

        for chunk in chunks: 
            input_ids = torch.tensor([chunk["input_ids"]], dtype=torch.long).to(self.device)
            attention_mask = torch.ones_like(input_ids).to(self.device)

            with torch.no_grad():
                outputs = self._backbone(input_ids=input_ids, attention_mask=attention_mask)
                pooled = self._mean_pooling(outputs, attention_mask)
                norm_pooled = F.normalize(pooled, p=2, dim=1)

            chunk_vectors.append(norm_pooled.squeeze(0))

        stacked_chunks = torch.stack(chunk_vectors, dim=0)
        aggregated_target_vec = torch.mean(stacked_chunks, dim=0)
        final_normalized_vec = F.normalize(aggregated_target_vec.unsqueeze(0), p=2, dim=1).squeeze(0)

        return {
            "chunk_count": len(chunks),
            "embedding_dim": self.embedding_dim,
            "target_vector": final_normalized_vec.cpu().tolist(),
            "chunk_vectors": [v.cpu().tolist() for v in chunk_vectors]
        }

if __name__ == "__main__":
    encoder = TargetTransformerEncoder(model_name="xlm-roberta-base")

    sample_essay = (
        "Artificial Intelligence models demonstrate remarkable efficiency in multi-lingual"
        "essay classification and cross-linual features extraction task."
    )

    print("Running Branch A (Target Transformer Encoder)...")
    res = encoder.encode_text(sample_essay)

    print(f"\n--- Output Embedding Dimension: {res['embedding_dim']} ---")
    print(f"--- Processed Tokens: {res['token_count']} ---")
    print(f"--- First 5 Embedding Values ---")
    print(res["target_vector"][:5])