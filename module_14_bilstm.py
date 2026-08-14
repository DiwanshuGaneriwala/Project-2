from typing import Dict, Any, List, Union
import torch
import torch.nn as nn

class BiLstmStructureFlowBranch(nn.Module):
    def __init__(
        self, 
        input_dim: int = 768, 
        hidden_dim: int = 256, 
        num_layers: int = 2,
        dropout: float = 0.2
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)

    def forward(self, sequence_hidden_states: Union[List[List[float]], torch.Tensor]) -> Dict[str, Any]:
        """
        Processes sequence hidden states through BiLSTM layers.

        :param sequence_hidden_states: Tensor or list of shape [seq_len, input_dim] (from Module 11)
        :return: Dict containing sequence flow representation and bidirectional hidden outputs.
        """
        if not isinstance(sequence_hidden_states, torch.Tensor):
            x = torch.tensor(sequence_hidden_states, dtype=torch.float32)
        else:
            x = sequence_hidden_states

        if x.dim() == 2:
            x = x.unsqueeze(0)  # Add batch dimension: [1, seq_len, input_dim]

        if x.size(1) == 0:
            return {
                "bilstm_output_dim": self.hidden_dim * 2,
                "sequence_flow_vector": [0.0] * (self.hidden_dim * 2),
                "hidden_states": []
            }

        lstm_out, (hn, cn) = self.bilstm(x)
        normalized_out = self.layer_norm(lstm_out)

        pooled_flow = torch.mean(normalized_out, dim=1).squeeze(0)

        return {
            "bilstm_output_dim": self.hidden_dim * 2,
            "sequence_length": normalized_out.size(1),
            "sequence_flow_vector": pooled_flow.tolist(),
            "hidden_states": normalized_out.squeeze(0).tolist()
        }


if __name__ == "__main__":
    bilstm_branch = BiLstmStructureFlowBranch(input_dim=768, hidden_dim=256, num_layers=2)
    torch.manual_seed(42)
    mock_hidden_states = torch.randn(50, 768)

    print("Running Module 14 (BiLSTM Structure Flow Branch)...")
    result = bilstm_branch.forward(mock_hidden_states)

    print(f"\n--- BiLSTM Output Dimension: {result['bilstm_output_dim']} ---")
    print(f"--- Processed Sequence Length: {result['sequence_length']} ---")
    print(f"--- First 10 Values of Structural Flow Vector ---")
    print(result["sequence_flow_vector"][:10])