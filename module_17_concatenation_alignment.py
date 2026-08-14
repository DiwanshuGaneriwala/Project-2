from typing import Dict, Any, List, Union, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConcatenationLayerAlignmentModule(nn.Module):
    """
    Module 17: Concatenation & Layer Alignment Module
    Projects, normalizes, and fuses heterogeneous feature vectors from Subsystems 2 and 3 
    (Siamese distance, Attended BiLSTM flow, Stylometric dense vector, and Language embedding)
    into a single multi-modal representation.
    """

    def __init__(
        self,
        lang_dim: int = 64,
        stylo_dim: int = 32,
        attn_dim: int = 512,
        siamese_dim: int = 3072,  # 768 * 4 (from Module 13 concatenated distance vector)
        aligned_projection_dim: int = 256
    ):
        super().__init__()
        
        self.lang_dim = lang_dim
        self.stylo_dim = stylo_dim
        self.attn_dim = attn_dim
        self.siamese_dim = siamese_dim
        self.aligned_projection_dim = aligned_projection_dim

        # Alignment Projection Heads (Linear -> LayerNorm -> GELU)
        self.align_lang = nn.Sequential(
            nn.Linear(lang_dim, aligned_projection_dim),
            nn.LayerNorm(aligned_projection_dim),
            nn.GELU()
        )

        self.align_stylo = nn.Sequential(
            nn.Linear(stylo_dim, aligned_projection_dim),
            nn.LayerNorm(aligned_projection_dim),
            nn.GELU()
        )

        self.align_attn = nn.Sequential(
            nn.Linear(attn_dim, aligned_projection_dim),
            nn.LayerNorm(aligned_projection_dim),
            nn.GELU()
        )

        self.align_siamese = nn.Sequential(
            nn.Linear(siamese_dim, aligned_projection_dim),
            nn.LayerNorm(aligned_projection_dim),
            nn.GELU()
        )

        # Final fused vector dimension = 4 * aligned_projection_dim
        self.total_fused_dim = aligned_projection_dim * 4

    def forward(
        self,
        lang_vector: Union[List[float], torch.Tensor],
        stylo_vector: Union[List[float], torch.Tensor],
        attn_vector: Union[List[float], torch.Tensor],
        siamese_vector: Optional[Union[List[float], torch.Tensor]] = None
    ) -> Dict[str, Any]:
        """
        Projects each incoming modality into an aligned latent dimension and concatenates them.

        :param lang_vector: Dense language condition vector from Module 7 (64 dims)
        :param stylo_vector: Aggregated stylometric vector from Module 10 (32 dims)
        :param attn_vector: Contextually attended BiLSTM vector from Module 15 (512 dims)
        :param siamese_vector: Fused distance vector from Module 13 (3072 dims or zeros if no reference matched)
        :return: Dict containing the unified multi-modal feature vector.
        """
        
        def _to_tensor(v: Union[List[float], torch.Tensor], expected_dim: int) -> torch.Tensor:
            if v is None:
                t = torch.zeros(expected_dim, dtype=torch.float32)
            elif not isinstance(v, torch.Tensor):
                t = torch.tensor(v, dtype=torch.float32)
            else:
                t = v
            if t.dim() == 1:
                t = t.unsqueeze(0)
            return t

        # Prepare and pad tensors
        t_lang = _to_tensor(lang_vector, self.lang_dim)
        t_stylo = _to_tensor(stylo_vector, self.stylo_dim)
        t_attn = _to_tensor(attn_vector, self.attn_dim)
        t_siamese = _to_tensor(siamese_vector, self.siamese_dim)

        # Align magnitudes and dimensions via projection heads
        proj_lang = self.align_lang(t_lang)
        proj_stylo = self.align_stylo(t_stylo)
        proj_attn = self.align_attn(t_attn)
        proj_siamese = self.align_siamese(t_siamese)

        # Concatenate aligned representations into a single multi-modal vector
        fused_tensor = torch.cat([proj_lang, proj_stylo, proj_attn, proj_siamese], dim=-1)

        fused_list = fused_tensor.squeeze(0).detach().cpu().tolist()

        return {
            "fused_vector_dim": self.total_fused_dim,
            "aligned_modality_dim": self.aligned_projection_dim,
            "multi_modal_fused_vector": fused_list,
            "modality_breakdown": {
                "language_branch_dim": self.aligned_projection_dim,
                "stylometric_branch_dim": self.aligned_projection_dim,
                "bilstm_attention_branch_dim": self.aligned_projection_dim,
                "siamese_distance_branch_dim": self.aligned_projection_dim
            }
        }


if __name__ == "__main__":
    alignment_module = ConcatenationLayerAlignmentModule(
        lang_dim=64,
        stylo_dim=32,
        attn_dim=512,
        siamese_dim=3072,
        aligned_projection_dim=256
    )

    # Mock inputs from previous modules
    mock_lang = [0.05] * 64
    mock_stylo = [0.12] * 32
    mock_attn = [0.88] * 512
    mock_siamese = [0.34] * 3072

    print("Executing Module 17 (Concatenation & Layer Alignment Module)...")
    result = alignment_module.forward(
        lang_vector=mock_lang,
        stylo_vector=mock_stylo,
        attn_vector=mock_attn,
        siamese_vector=mock_siamese
    )

    print(f"\n--- Total Fused Multi-Modal Vector Dimension: {result['fused_vector_dim']} ---")
    print(f"--- Modality Breakdown: {result['modality_breakdown']} ---")
    print(f"--- First 10 Values of Aligned Fused Vector ---")
    print(result["multi_modal_fused_vector"][:10])