from typing import Dict, Any, List, Union, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class PlagiarismScoringHead(nn.Module):
    """
    Module 19: Plagiarism Probability Scoring Head
    Normalizes multi-task logits and distance metrics to output a 0%-100% score
    indicating exact matching and paraphrased content overlap.
    """

    def __init__(self, temperature: float = 1.0):
        """
        :param temperature: Temperature scaling factor for logit calibration.
        """
        super().__init__()
        self.temperature = temperature

    def compute_score(
        self, 
        plagiarism_logits: Union[List[float], torch.Tensor],
        max_cosine_similarity: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Computes normalized plagiarism probability, risk level, and match breakdowns.

        :param plagiarism_logits: Raw logits [non_plag_logit, plag_logit] from Module 18.
        :param max_cosine_similarity: Optional highest similarity score from Module 13/16.
        :return: Dict containing normalized percentage score (0-100%), label, and confidence.
        """
        if not isinstance(plagiarism_logits, torch.Tensor):
            logits = torch.tensor(plagiarism_logits, dtype=torch.float32)
        else:
            logits = plagiarism_logits

        if logits.dim() == 1:
            logits = logits.unsqueeze(0)  # Shape: [1, 2]

        # Apply Temperature-Scaled Softmax
        scaled_logits = logits / self.temperature
        probabilities = F.softmax(scaled_logits, dim=-1).squeeze(0)

        # Non-Plagiarized Prob = probs[0], Plagiarized Prob = probs[1]
        raw_plag_prob = probabilities[1].item()

        # If a direct high-cosine similarity reference was retrieved from ANN (Module 16),
        # calibrate score to prevent false negatives on verbatim copies
        if max_cosine_similarity is not None:
            # Blend neural logit probability with explicit cosine vector similarity
            fused_prob = max(raw_plag_prob, max_cosine_similarity * 0.95)
        else:
            fused_prob = raw_plag_prob

        # Normalized Score (0.0% to 100.0%)
        score_percentage = round(fused_prob * 100.0, 2)

        # Determine Risk Level Category
        if score_percentage < 20.0:
            risk_level = "Low / Clean"
            description = "No significant content overlap detected."
        elif 20.0 <= score_percentage < 55.0:
            risk_level = "Moderate Paraphrase Match"
            description = "Partial semantic rephrasing or structural overlap identified."
        else:
            risk_level = "High Plagiarism Risk"
            description = "Significant exact matching or heavily paraphrased content detected."

        # Compute breakdown estimation (Exact vs Paraphrased)
        exact_match_est = round(min(score_percentage, (max_cosine_similarity or 0.0) * 100.0), 2)
        paraphrased_est = round(max(0.0, score_percentage - exact_match_est), 2)

        return {
            "plagiarism_score_percentage": score_percentage,
            "risk_level": risk_level,
            "description": description,
            "confidence_probability": round(fused_prob, 4),
            "match_breakdown": {
                "exact_match_probability": exact_match_est,
                "paraphrased_overlap_probability": paraphrased_est
            },
            "raw_logits": logits.squeeze(0).tolist()
        }


if __name__ == "__main__":
    scoring_head = PlagiarismScoringHead(temperature=1.0)

    # Mock inputs from Module 18 (Joint Fusion Head) and Module 16 (ANN Search)
    mock_logits = [-1.2, 2.5]  # High plagiarism logit output
    mock_ann_similarity = 0.88  # 88% vector match

    print("Executing Module 19 (Plagiarism Probability Scoring Head)...")
    result = scoring_head.compute_score(
        plagiarism_logits=mock_logits,
        max_cosine_similarity=mock_ann_similarity
    )

    print(f"\n--- Plagiarism Score: {result['plagiarism_score_percentage']}% ---")
    print(f"--- Risk Level: {result['risk_level']} ---")
    print(f"--- Description: {result['description']} ---")
    print(f"--- Match Breakdown: {result['match_breakdown']} ---")