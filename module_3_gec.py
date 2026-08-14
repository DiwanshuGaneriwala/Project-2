import difflib
from typing import Dict, Any, List
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class NeuralGECEngine:
    def __init__(self, model_name: str = "vennify/t5-base-grammar-correction", device: str = None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_name = model_name
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        if self._model is None or self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)

    def correct_grammar(self, text: str, max_length: int = 512) -> Dict[str, Any]:
        if not text.strip():
            return {
                "corrected_text": "",
                "errors": [],
                "error_count": 0
            }

        self._load_model()

        prompt_text = f"grammer: {text}"
        inputs = self._tokenizer(prompt_text, return_tensor="pt", max_length=max_length, truncation=True).to(self.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_length=max_length,
                num_beams=4,
                early_stopping=True
            )

        corrected_text = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        error_spans = self._extract_error_offsets(text, corrected_text)

        return {
            "original_text": text,
            "corrected_text": corrected_text,
            "errors": error_spans,
            "error_counts": len(error_spans)
        }

    def _extracted_error_offsets(self, original: str, corrected: str) -> List[Dict[str, Any]]:
        matcher = difflib.SequenceMatcher(None, original, corrected)
        errors = []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'equal':
                continue

            orig_chunk = original[i1:i2]
            corr_chunk = corrected[j1:j2]

            error_type = "grammar"
            if tag == 'replace':
                if orig_chunk.lower() == corr_chunk.lower():
                    error_type = "capitalization"
                elif not orig_chunk.isalnum() or not corr_chunk.isalnum():
                    error_type = "punctuation"
            elif tag == 'delete':
                error_type = "redundancy"
            elif tag == 'insert':
                error_type = "missing_word"

            errors.append({
                "type": error_type,
                "opcode": tag,
                "start": i1,
                "end": i2,
                "orignal_span": orig_chunk,
                "suggested_correction": corr_chunk
            })
        return errors

if __name__ == "__main__":
    gec = NeuralGECEngine()
    sample_text = "he go to school yesterday and buyed a apple."

    print("Running GEC Engine...")
    result = gec.correct_grammar(sample_text)

    print(f"\n--- Original ---\n{result['original_text']}")
    print(f"\n--- Corrected ---\n{result['corrected_text']}")
    print(f"\n--- Detected Error Offsets ({result['error_count']} found) ---")
    for err in result['errors']:
        print(err)