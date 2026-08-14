from typing import Dict, Any, List
import numpy as np
import torch
import torch.nn as nn

class StylometericFeatureAggregator:
    def __init__(self, target_vector_dim: int = 32):
        self.target_vector_dim = target_vector_dim

        self.features_bounds = {
            "perplexity": (1.0, 500.0),
            "mean_entropy": (0.0, 8.0),
            "max_entropy": (0.0, 10.0),
            "lexical_entropy": (0.0, 1.0),
            "flesch_reading_ease": (-20.0, 120.0),
            "flesch_kincaid_grade": (0.0, 25.0),
            "avg_sentence_length": (1.0, 60.0),
            "sentence_length_std": (0.0, 30.0),
            "avg_word_length": (1.0, 15.0)
        }

    def normalize_val(self, val: float, key: str) -> float:
        min_v, max_v = self.features_bounds.get(key, (0.0, 1.0))
        clamped = max(min_v, min(max_v, float(val)))
        return (clamped - min_v) / (max_v - min_v)

    def aggregate_features(
            self,
            entorpy_data: Dict[str, Any],
            syntatic_data: Dict[str, Any],
            lexical_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        norm_ppl = self.normalize_val(entorpy_data.get("perplexity", 10.0), "perplexity")
        norm_mean_ent = self.normalize_val(entorpy_data.get("mean_entropy", 4.0), "mean_entropy")
        norm_max_ent = self.normalize_val(entorpy_data.get("max_entropy", 6.0), "max_entropy")
        token_count_norm = min(1.0, entorpy_data.get("token_count", 0) / 2000.0)

        entropy_features = [norm_ppl, norm_mean_ent, norm_max_ent, token_count_norm]

        readability = lexical_data.get("readability", {})
        norm_lex_div = self.normalize_val(lexical_data.get("lexical_diversity", 0.5), "lexical_entropy")
        norm_fre = self.normalize_val(readability.get("flesch_reading_ease", 60), "flesch_reading_ease")
        norm_fkg = self.normalize_val(readability.get("flesch_kincaid_grade", 8.0), "flesch_kincaid_grade")
        reading_time = min(1.0, readability.get("reading_time_seconds", 0.0) / 600.0)

        lexical_features = [norm_lex_div, norm_fre, norm_fkg, reading_time]

        syntatic_vec = syntatic_data.get("syntactic_summary_vector", [0.0]*12)
        syntatic_vec[0] = self.normalize_val(syntatic_vec[0], "avg_sentence_length")
        syntatic_vec[1] = self.normalize_val(syntatic_vec[1], "sentence_length_std")
        syntatic_vec[2] = self.normalize_val(syntatic_vec[2], "avg_word_length")

        raw_concatenated = entropy_features + lexical_features + syntatic_vec

        padding_needed = self.target_vector_dim - len(raw_concatenated)
        if padding_needed > 0:
            unified_vector = raw_concatenated + [0.0] * padding_needed
        else:
            unified_vector = raw_concatenated[:self.target_vector_dim]

        tensor_vector = torch.tensor(unified_vector, dtype=torch.float32)

        return {
            "feature_dim": self.target_vector_dim,
            "unified_dense_vector": unified_vector,
            "tensor_shape": list(tensor_vector.shape),
            "feature_breakdown":{
                "entropy_dims": len(entropy_features),
                "lexical_dims": len(lexical_features),
                "syntatic_dims": len(syntatic_vec),
                "padding_dims": max(0, padding_needed)
            }
        }

if __name__ == "__main__":
    aggregator = StylometericFeatureAggregator(target_vector_dim=32)

    mock_entropy = {
        "perplexity": 24.5,
        "mean_entropy": 4.12,
        "max_entropy": 7.85,
        "token_count": 142
    }

    mock_lexical = {
        "lexical_diversity": 0.62,
        "readability": {
            "flesch_reading_ease": 58.4,
            "flesch_kincaid_grade": 9.2,
            "reading_time_seconds": 32.5
        }
    }

    mock_syntatic = {
        "syntactic_summary_vector": [18.2, 5.4, 4.8, 0.22, 0.15, 0.08, 0.04, 0.05, 0.11, 0.33, 0.10, 0.12]
    }

    print("Aggregating the stylemometeric Features into Dense Vector...")
    result = aggregator.aggregate_features(mock_entropy, mock_syntatic, mock_lexical)

    print(f"\n--- Unified Vector Dimension: {result['feature_dim']} ---")
    print(f"--- Breakdown: {result['feature_breakdown']} ---")
    print(f"\n--- Output Dense Vector (first 10 Values) ---")
    print(result["unified_dense_vector"][:10])