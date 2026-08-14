from typing import Dict, Any, List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SiameseParagraphDistanceModule(nn.Module):
    def __init__(self, projection_dim: int = 128):
        super().__init__()
        self.projection_dim = projection_dim

    def compute_pair_distance(
        self,
        target_vec: Union[List[float], torch.Tensor],
        reference_vec: Union[List[float], torch.Tensor]
    ) -> Dict[str, Any]:
        u = torch.tensor(target_vec, dtype=torch.float32) if not isinstance(target_vec, torch.Tensor) else target_vec
        v = torch.tensor(reference_vec, dtype=torch.float32) if not isinstance(reference_vec, torch.Tensor) else reference_vec

        if u.dim() == 1:
            u = u.unsqueeze(0)
        if v.dim() == 1:
            v = v.unsqueeze(0)

        cos_sim = F.cosine_similarity(u, v, dim=1).item()
        cos_dist = 1.0 - cos_sim

        l1_diff_vec = torch.abs(u - v)
        l1_dist = torch.norm(u - v, p=1, dim=1).item()

        l2_dist = torch.norm(u - v, p=2, dim=1).item()

        prod_vec = u * v

        fused_distance_vec = torch.cat([u, v, l1_diff_vec, prod_vec], dim=1).squeeze(0)

        return {
            "cosine_similarity": round(float(cos_sim), 4),
            "cosine_distance": round(float(cos_dist), 4),
            "l1_distance": round(float(l1_dist), 4),
            "l2_distance": round(float(l2_dist), 4),
            "l1_diff_vector_sample": l1_diff_vec.squeeze(0)[:10].tolist(),
            "fused_distance_vector_dim": fused_distance_vec.size(0),
            "fused_distance_vetor": fused_distance_vec.tolist()
        }

    def compute_batch_distance(
            self,
            target_vec: Union[List[float], torch.Tensor],
            reference_docs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not reference_docs:
            return {
                "max_similarity": 0.0,
                "closest_match_doc_id": None,
                "matches": []
            }

        matches = []
        for ref in reference_docs:
            doc_id = ref.get("doc_id", "unknown_ref")
            ref_vec = ref.get("reference_vector", [])

            if not ref_vec:
                continue

            dist_result = self.compute_pair_distance(target_vec, ref_vec)
            dist_result["doc_id"] = doc_id
            matches.append(dist_result)

        matches.sort(key=lambda x: x["cosine_similarity"], reverse=True)

        top_match = matches[0] if matches else None

        return {
            "max_similarity": top_match["cosine_similarity"] if top_match else 0.0,
            "closest_match_doc_id": top_match["doc_id"] if top_match else None,
            "match_count": len(matches),
            "matches": matches
        }

if __name__ == "__main__":
    siamese_module = SiameseParagraphDistanceModule()
    torch.manual_seed(42)
    target_vec = torch.randn(768)
    ref_vec_1 = target_vec + torch.randn(768) * 0.2
    ref_vec_2 = torch.rand(768)

    sample_references = [
        {"doc_id": "REF_PARAPHRASED_01", "reference_vector": ref_vec_1.tolist()},
        {"doc_id": "REF_UNRELATED_02", "reference_vector": ref_vec_2.tolist()},
    ]

    print("Running Module 13 (Siamese Paragraph Distance Module)...")
    batch_res = siamese_module.compute_batch_distance(target_vec.tolist(), sample_references)

    print(f"\n--- Closest Match Doc ID: {batch_res['closest_match_doc_id']} ---")
    print(f"--- Highest Cosine Similarity: {batch_res['max_similarity']} ---")

    for match in batch_res["matches"]:
        print(f"\nDoc ID: {match['doc_id']}")
        print(f"Cosine Similarity: {match['cosine_similarity']} | Cosine Distance: {match['cosine_distance']}")
        print(f"L2 Distance: {match['l2_distance']} | Fused Vector Dimension: {match['fused_distance_vector_dim']}")