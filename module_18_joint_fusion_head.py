from typing import Dict, Any, List, Union, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class JointFusionHead(nn.Module):
    """
    Module 18: Joint Fusion Head (MLP Meta-Classifier)
    Deep Multi-Layer Perceptron trained with multi-task loss to evaluate 
    combined feature representations from Module 17.
    """

    def __init__(
        self,
        input_dim: int = 1024,  # Matching 4 * 256 from Module 17
        hidden_dim1: int = 512,
        hidden_dim2: int = 256,
        dropout_rate: float = 0.2
    ):
        """
        :param input_dim: Dimension of the aligned fused multi-modal vector from Module 17.
        :param hidden_dim1: Dimension of the first hidden MLP layer.
        :param hidden_dim2: Dimension of the second hidden MLP layer.
        :param dropout_rate: Dropout probability for regularization.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2

        # Layer 1
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.ln1 = nn.LayerNorm(hidden_dim1)
        self.dropout1 = nn.Dropout(dropout_rate)

        # Layer 2
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.ln2 = nn.LayerNorm(hidden_dim2)
        self.dropout2 = nn.Dropout(dropout_rate)

        # Multi-Task Prediction Heads
        self.plagiarism_head = nn.Linear(hidden_dim2, 2)  # Binary logits [non_plagiarized, plagiarized]
        self.ai_detection_head = nn.Linear(hidden_dim2, 2)  # Binary logits [human_written, ai_generated]

    def forward(
        self, 
        fused_vector: Union[List[float], torch.Tensor]
    ) -> Dict[str, Any]:
        """
        Processes multi-modal fused vectors to compute multi-task latent representations and logits.

        :param fused_vector: Aligned fused vector from Module 17 [input_dim]
        :return: Dict containing latent features, plagiarism logits, and synthetic AI logits.
        """
        if not isinstance(fused_vector, torch.Tensor):
            x = torch.tensor(fused_vector, dtype=torch.float32)
        else:
            x = fused_vector

        if x.dim() == 1:
            x = x.unsqueeze(0)  # Add batch dimension [1, input_dim]

        # Forward Pass Layer 1
        h1 = self.dropout1(F.gelu(self.ln1(self.fc1(x))))

        # Forward Pass Layer 2
        h2 = self.dropout2(F.gelu(self.ln2(self.fc2(h1))))

        # Multi-Task Logits
        plag_logits = self.plagiarism_head(h2)
        ai_logits = self.ai_detection_head(h2)

        return {
            "input_dim": self.input_dim,
            "latent_feature_dim": self.hidden_dim2,
            "latent_representation": h2.squeeze(0).detach().cpu().tolist(),
            "plagiarism_logits": plag_logits.squeeze(0).detach().cpu().tolist(),
            "ai_logits": ai_logits.squeeze(0).detach().cpu().tolist()
        }


if __name__ == "__main__":
    fusion_head = JointFusionHead(input_dim=1024, hidden_dim1=512, hidden_dim2=256)

    # Mock 1024-dimensional fused multi-modal vector from Module 17
    torch.manual_seed(42)
    mock_fused_vector = torch.randn(1024).tolist()

    print("Executing Module 18 (Joint Fusion Head MLP Meta-Classifier)...")
    result = fusion_head.forward(mock_fused_vector)

    print(f"\n--- Input Dimension: {result['input_dim']} ---")
    print(f"--- Latent Feature Dimension: {result['latent_feature_dim']} ---")
    print(f"--- Plagiarism Logits: {result['plagiarism_logits']} ---")
    print(f"--- Synthetic AI Logits: {result['ai_logits']} ---")