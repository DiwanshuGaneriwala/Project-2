from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

class SemanticReVerificationEngine:
    """
    Module 23: Semantic Fidelity & Interactive Re-Verification Engine
    Verifies that humanized/rewritten text preserves original semantic meaning 
    and confirms that AI/plagiarism scores are successfully reduced below target thresholds.
    """

    def __init__(
        self, 
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2", 
        device: Optional[str] = None
    ):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_name = model_name
        self._embedder = None

    def _load_model(self):
        """Lazy loader for semantic embedding similarity model."""
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.model_name, device=self.device)

    def compute_semantic_similarity(self, original_text: str, rewritten_text: str) -> float:
        """
        Calculates cosine similarity (0.0 to 1.0) between original and humanized text embeddings.
        """
        if not original_text.strip() or not rewritten_text.strip():
            return 1.0

        self._load_model()

        embeddings = self._embedder.encode(
            [original_text, rewritten_text], 
            convert_to_tensor=True, 
            show_progress_bar=False
        )

        emb1 = F.normalize(embeddings[0].unsqueeze(0), p=2, dim=1)
        emb2 = F.normalize(embeddings[1].unsqueeze(0), p=2, dim=1)

        similarity = F.cosine_similarity(emb1, emb2).item()
        return round(float(max(0.0, min(1.0, similarity))), 4)

    def verify_humanized_output(
        self,
        original_text: str,
        humanized_text: str,
        new_ai_score: float,
        new_plagiarism_score: float,
        previous_ai_score: Optional[float] = None,
        previous_plagiarism_score: Optional[float] = None,
        min_semantic_fidelity: float = 0.80,
        max_target_ai_score: float = 25.0,
        max_target_plag_score: float = 20.0
    ) -> Dict[str, Any]:
        """
        Executes complete verification audit on humanized text.

        :param original_text: Pre-rewritten essay/span text.
        :param humanized_text: Post-rewritten output from Module 22.
        :param new_ai_score: Re-evaluated AI score from Module 20 (0-100%).
        :param new_plagiarism_score: Re-evaluated plagiarism score from Module 19 (0-100%).
        :param previous_ai_score: Initial AI score prior to rewriting.
        :param previous_plagiarism_score: Initial plagiarism score prior to rewriting.
        :param min_semantic_fidelity: Minimum acceptable semantic retention (default 0.80 / 80%).
        :param max_target_ai_score: Target threshold for AI safety (default <= 25.0%).
        :param max_target_plag_score: Target threshold for plagiarism safety (default <= 20.0%).
        :return: Comprehensive verification status report for front-end acceptance.
        """
        fidelity_score = self.compute_semantic_similarity(original_text, humanized_text)
        fidelity_percentage = round(fidelity_score * 100.0, 2)

        # Check compliance conditions
        meaning_preserved = fidelity_score >= min_semantic_fidelity
        ai_cleared = new_ai_score <= max_target_ai_score
        plag_cleared = new_plagiarism_score <= max_target_plag_score

        overall_verified = meaning_preserved and ai_cleared and plag_cleared

        # Delta improvements
        ai_delta = round((previous_ai_score - new_ai_score), 2) if previous_ai_score is not None else 0.0
        plag_delta = round((previous_plagiarism_score - new_plagiarism_score), 2) if previous_plagiarism_score is not None else 0.0

        # Construct status summary
        if overall_verified:
            verification_status = "PASSED"
            recommendation = "Rewritten text successfully humanized with full semantic retention."
        elif not meaning_preserved:
            verification_status = "FAILED_SEMANTIC_DRIFT"
            recommendation = "Rewrite altered original meaning significantly. Consider lowering humanization intensity."
        else:
            verification_status = "FAILED_THRESHOLD_REMAINING"
            recommendation = "Text still triggers detection. Perform an additional humanization pass or manual edit."

        return {
            "overall_verified": overall_verified,
            "verification_status": verification_status,
            "recommendation": recommendation,
            "fidelity_metrics": {
                "semantic_fidelity_score": fidelity_score,
                "semantic_fidelity_percentage": fidelity_percentage,
                "meaning_preserved": meaning_preserved,
                "min_fidelity_threshold": min_semantic_fidelity
            },
            "detection_re_evaluation": {
                "new_ai_score": new_ai_score,
                "new_plagiarism_score": new_plagiarism_score,
                "ai_cleared": ai_cleared,
                "plag_cleared": plag_cleared,
                "ai_score_reduction": ai_delta,
                "plagiarism_score_reduction": plag_delta
            }
        }


if __name__ == "__main__":
    verifier = SemanticReVerificationEngine()

    sample_original = (
        "Neural networks rely on multi-head attention mechanisms to capture cross-lingual context dependencies."
    )
    sample_humanized = (
        "Multi-head attention in neural models allows systems to understand complex contextual relationships across languages."
    )

    print("Executing Module 23 (Semantic Fidelity & Interactive Re-Verification Engine)...")
    result = verifier.verify_humanized_output(
        original_text=sample_original,
        humanized_text=sample_humanized,
        new_ai_score=14.2,
        new_plagiarism_score=8.5,
        previous_ai_score=82.0,
        previous_plagiarism_score=68.0
    )

    print(f"\n--- Overall Verification: {result['verification_status']} (Passed: {result['overall_verified']}) ---")
    print(f"--- Semantic Fidelity: {result['fidelity_metrics']['semantic_fidelity_percentage']}% ---")
    print(f"--- AI Score Improvement: -{result['detection_re_evaluation']['ai_score_reduction']}% (Now {result['detection_re_evaluation']['new_ai_score']}%) ---")
    print(f"--- Plagiarism Improvement: -{result['detection_re_evaluation']['plagiarism_score_reduction']}% (Now {result['detection_re_evaluation']['new_plagiarism_score']}%) ---")
    print(f"--- Recommendation: {result['recommendation']} ---")