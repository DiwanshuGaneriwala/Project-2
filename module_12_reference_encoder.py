from typing import Dict, Any, List, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

class ReferencedTransformerEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        embedding_dim: int = 768,
        device: Optional[str]=None,
        shared_backbone: Optional[nn.Module] = None    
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

    def encode_reference(self, text: str, doc_id: str ="ref_0", max_length: int = 512) -> Dict[str, Any]:
        if not text or not text.strip():
            return{
                "doc_id": doc_id,
                "embedding_dim": self.embedding_dim,
                "reference_vector": [0.0] * self.embedding_dim,
                "token_count": 0    
            }

        self._load_model()

        encoded = self._tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensor="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self._backbone(**encoded)
            pooled = self._mean_pooling(outputs, encoded["atention_mask"])
            normalized_embedding = F.normalize(pooled, p=2, dim=1)

        ref_vec = normalized_embedding.squeeze(0).cpu().tolist()

        return {
            "doc_id": doc_id,
            "embedding_dim": len(ref_vec),
            "refence_vector": ref_vec,
            "token_count": int(encoded["attention_mask"].sum().item())
        }

    def encode_reference_batch(
            self,
            refernce_docs: List[Dict[str, str]],
            max_length: int = 512
    ) -> List[Dict[str, Any]]:
        if not refernce_docs:
            return []

        self._load_model()
        results = []

        texts = [doc.get("text", "") for doc in refernce_docs]
        doc_ids = [doc.get("doc_id", f"ref_{idx}") for idx, doc in enumerate(refernce_docs)]

        encoded = self._tokenizer(
            texts, 
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensor="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self._backbone(**encoded)
            pooled = self._mean_pooling(outputs, encoded["attention_mask"])
            normalized_embeddings = F.normalize(pooled, p=2, dim=1)

        embedding_list = normalized_embeddings.cpu().tolist()
        token_counts = encoded["attention_mask"].sum(dim=1).cpu().tolist()

        for idx, doc_id in enumerate(doc_ids):
            results.append({
                "doc_id": doc_id,
                "embedding_dim": self.embedding_dim,
                "reference_vector": embedding_list[idx],
                "token_count": int(token_counts[idx])
            })

        return results

if __name__ == "__main__":
    encoder_b = ReferencedTransformerEncoder(model_name="xlm-roberta-base")

    sample_refernces = [
        {
            "doc_id": "REF_DOC_101",
            "text": "Multi-head self-attention mechanism capture global symentic dependencies across sequences."
        },
        {
            "doc_id": "REF_DOC_102",
            "text": "Plagiarism detection tools compare cosine distance between dense document embeddings."
        }
    ]

    print("Running a Branch B (Reference Transformer Encoder)...")
    batch_results = encoder_b.encoder_reference_batch(sample_refernces)

    for ref in batch_results:
        print(f"\n--- Doc ID: {ref['doc_id']} | Tokens: {ref['token_count']} ---")
        print(f"First 5 Vector Values: {ref['reference_vector'][:5]}")