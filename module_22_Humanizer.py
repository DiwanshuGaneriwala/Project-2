from typing import Dict, Any, List, Optional
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class GenerativeHumanizationEngine:
    """
    Module 22: Generative Paraphrasing & Humanization Engine
    Rewrites flagged AI/plagiarized spans using a fine-tuned sequence-to-sequence LLM.
    Adjusts generation parameters (top_p, temperature, repetition_penalty) to elevate token entropy 
    and burstiness while retaining original semantic intent.
    """

    def __init__(
        self, 
        model_name: str = "Vamsi/T5_Paraphrase_Paws", 
        device: Optional[str] = None
    ):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _load_model(self):
        """Lazy loader for sequence-to-sequence rewriting transformer model."""
        if self._model is None or self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
            self._model.eval()

    def humanize_span(
        self, 
        text_span: str, 
        intensity: str = "medium", 
        num_variants: int = 2
    ) -> Dict[str, Any]:
        """
        Rewrites a single flagged text span to increase stylometric variation.

        :param text_span: The target passage/paragraph to rewrite.
        :param intensity: 'low', 'medium', or 'high' (controls temperature and top_p sampling).
        :param num_variants: Number of alternative paraphrases to generate.
        :return: Dict containing generated humanized rewrites and sampling metadata.
        """
        if not text_span or not text_span.strip():
            return {
                "original_text": text_span,
                "rewrites": [],
                "selected_rewrite": text_span
            }

        self._load_model()

        # Dynamic sampling controls based on humanization intensity
        sampling_configs = {
            "low": {"temperature": 0.7, "top_p": 0.85, "repetition_penalty": 1.1},
            "medium": {"temperature": 0.9, "top_p": 0.92, "repetition_penalty": 1.25},
            "high": {"temperature": 1.15, "top_p": 0.95, "repetition_penalty": 1.4}
        }
        config = sampling_configs.get(intensity, sampling_configs["medium"])

        prompt = f"paraphrase: {text_span} </s>"
        inputs = self._tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(self.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_length=512,
                do_sample=True,
                temperature=config["temperature"],
                top_p=config["top_p"],
                repetition_penalty=config["repetition_penalty"],
                num_return_sequences=num_variants,
                no_repeat_ngram_size=3
            )

        rewrites = []
        for seq in outputs:
            decoded = self._tokenizer.decode(seq, skip_special_tokens=True)
            if decoded.strip() and decoded.strip() not in rewrites:
                rewrites.append(decoded.strip())

        selected_rewrite = rewrites[0] if rewrites else text_span

        return {
            "original_text": text_span,
            "intensity_level": intensity,
            "selected_rewrite": selected_rewrite,
            "alternative_variants": rewrites
        }

    def rewrite_flagged_spans(
        self, 
        full_text: str, 
        flagged_spans: List[Dict[str, Any]], 
        intensity: str = "medium"
    ) -> Dict[str, Any]:
        """
        Selectively rewrites only the flagged offending spans within the document,
        leaving unflagged text untouched to preserve author voice.

        :param full_text: Raw document text.
        :param flagged_spans: Output list from Module 21 ('flagged_spans').
        :param intensity: Humanization rewriting strength ('low', 'medium', 'high').
        :return: Reconstructed full document with humanized span replacements.
        """
        if not flagged_spans:
            return {
                "original_text": full_text,
                "humanized_text": full_text,
                "replaced_spans_count": 0,
                "span_replacements": []
            }

        reconstructed_text = full_text
        replacements = []

        # Process spans in reverse character order so index offsets remain valid
        sorted_spans = sorted(flagged_spans, key=lambda x: x["start_char"], reverse=True)

        for span in sorted_spans:
            original_passage = span["text_content"]
            start = span["start_char"]
            end = span["end_char"]

            rewrite_res = self.humanize_span(original_passage, intensity=intensity)
            humanized_passage = rewrite_res["selected_rewrite"]

            # Replace flagged span in reconstructed document string
            reconstructed_text = reconstructed_text[:start] + humanized_passage + reconstructed_text[end:]

            replacements.append({
                "span_id": span.get("span_id", "span_unk"),
                "span_type": span.get("type", "flagged"),
                "original_span": original_passage,
                "humanized_span": humanized_passage,
                "variants": rewrite_res["alternative_variants"]
            })

        return {
            "original_text": full_text,
            "humanized_text": reconstructed_text,
            "replaced_spans_count": len(replacements),
            "span_replacements": replacements
        }


if __name__ == "__main__":
    humanizer = GenerativeHumanizationEngine()

    # Sample flagged paragraph from Module 21
    sample_flagged_span = (
        "Neural networks rely on multi-head attention mechanisms to capture cross-lingual context dependencies."
    )

    mock_flagged_spans = [
        {
            "span_id": "span_0",
            "type": "synthetic_ai",
            "start_char": 0,
            "end_char": len(sample_flagged_span),
            "text_content": sample_flagged_span
        }
    ]

    print("Executing Module 22 (Generative Paraphrasing & Humanization Engine)...")
    result = humanizer.rewrite_flagged_spans(
        full_text=sample_flagged_span,
        flagged_spans=mock_flagged_spans,
        intensity="medium"
    )

    print(f"\n--- Original Text ---\n{result['original_text']}")
    print(f"\n--- Humanized Rewrite ---\n{result['humanized_text']}")
    print(f"\n--- Replacements Executed ({result['replaced_spans_count']}) ---")
    for rep in result["span_replacements"]:
        print(f"ID: {rep['span_id']} | Type: {rep['span_type']}")
        print(f"Original: \"{rep['original_span']}\"")
        print(f"Humanized: \"{rep['humanized_span']}\"")
        print(f"Variants Available: {len(rep['variants'])}")