from typing import Dict, Any, List, Union, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class ContextualSelfAttentionMechanism(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        bilstm_hidden_states: Union[List[List[float]], torch.Tensor],
        anomaly_threshold_std: float = 1.5
    ) -> Dict[str, Any]:
        if not isinstance(bilstm_hidden_states, torch.Tensor):
            x = torch.tensor(bilstm_hidden_states, dtype=torch.float32)
        else:
            x = bilstm_hidden_states

        if x.dim() == 2:
            x = x.unsqueeze(0)  # Add batch dimension: [1, seq_len, embed_dim]

        seq_len = x.size(1)
        if seq_len == 0:
            return {
                "attended_vector_dim": self.embed_dim,
                "attended_feature_vector": [0.0] * self.embed_dim,
                "token_attention_weights": [],
                "flagged_anomaly_indices": []
            }

        attn_output, attn_weights = self.multihead_attn(x, x, x, need_weights=True)

        norm_output = self.layer_norm(x + attn_output)

        pooled_attended_vec = torch.mean(norm_output, dim=1).squeeze(0)

        mean_attn_per_token = attn_weights.squeeze(0).mean(dim=0).cpu().detach().numpy()

        attn_mean = float(mean_attn_per_token.mean()) if seq_len > 0 else 0.0
        attn_std = float(mean_attn_per_token.std()) if seq_len > 0 else 0.0

        flagged_anomalies = []
        for idx, score in enumerate(mean_attn_per_token):
            if abs(score - attn_mean) > (anomaly_threshold_std * attn_std + 1e-6):
                flagged_anomalies.append({
                    "token_index": idx,
                    "attention_score": round(float(score), 4),
                    "anomaly_type": "high_disparity" if score > attn_mean else "structural_break"
                })

        return {
            "attended_vector_dim": self.embed_dim,
            "sequence_length": seq_len,
            "attended_feature_vector": pooled_attended_vec.tolist(),
            "token_attention_weights": [round(float(w), 4) for w in mean_attn_per_token],
            "flagged_anomaly_indices": flagged_anomalies
        }


if __name__ == "__main__":
    attn_mechanism = ContextualSelfAttentionMechanism(embed_dim=512, num_heads=8)
    torch.manual_seed(42)
    mock_bilstm_output = torch.randn(40, 512)
    mock_bilstm_output[15] += 5.0

    print("Running Module 15 (Contextual Self-Attention Mechanism)...")
    result = attn_mechanism.forward(mock_bilstm_output)

    print(f"\n--- Attended Vector Dimension: {result['attended_vector_dim']} ---")
    print(f"--- Processed Sequence Length: {result['sequence_length']} ---")
    print(f"--- Structural Anomalies Flagged ({len(result['flagged_anomaly_indices'])} detected) ---")
    for anomaly in result["flagged_anomaly_indices"]:
        print(anomaly)
    print(f"\n--- First 5 Values of Attended Feature Vector ---")
    print(result["attended_feature_vector"][:5])