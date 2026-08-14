import math
from typing import Dict, Any, List
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

class PerplexityEntorpyMeter:
    def __init__(self, model_name: str = "distilgpt2", device: str = None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else: 
            self.device = device

        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _load_model(self):
        if self._model is None or self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name).to(self.device)
            self._model.eval()

    def compute_meterics(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            return {
                "perplexity": 0.0,
                "mean_entorpy": 0.0,
                "token_count": 0,
                "token_entorpy_scores": [],
                "sentence_perplexities": []
            }

        self._load_model()

        encodings = self._tokenizer(text, return_tensors="pt")
        input_ids = encodings.input_ids.to(self.device)
        seq_len = input_ids.size(1)

        if seq_len < 2:
            return {
                "perplexity": 1.0,
                "mean_entorpy": 0.0,
                "token_count": seq_len,
                "token_entorpy_scores": [],
                "sentence_perplexities": []
            }

        with torch.no_grad():
            outputs = self._model(input_ids)
            logits = outputs.logits

        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]

        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        token_losses = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        mean_loss = token_losses.mean().item()
        perplexity = float(np.exp(mean_loss))

        probs = F.softmax(shift_logits, dim=-1)
        log_probs = F.log_softmax(shift_logits, dim=-1) / math.log(2)
        token_entropy = -(probs * log_probs).sum(dim=-1).squeeze(0).cpu().numpy()

        tokens = [self._tokenizer.decode([tid]) for tid in shift_labels[0].cpu().tolist()]
        token_entropy_scores = [
            {
                "token": tok,
                "loss": round(float(loss), 4),
                "entropy": round(float(ent), 4)
            }
            for tok, loss, ent in zip(tokens, token_losses.cpu().numpy(), token_entropy)
        ]

        sentence_perplexities = self._compute_sentence_perlexities(text)

        return {
            "perplexity": round(perplexity, 2),
            "mean_entropy": round(float(np.mean(token_entropy)), 4),
            "max_entropy": round(float(np.max(token_entropy)), 4),
            "token_count": seq_len,
            "token_entropy_scores": token_entropy_scores,
            "sentence_perplexities": sentence_perplexities
        }

    def _compute_sentence_perplexities(self, text: str) -> List[Dict[str, Any]]:
        sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 3]
        result = []

        for sent in sentences[:10]:
            inputs = self._tokenizer(sent, return_tensors="pt").input_ids.to(self.device)
            if inputs.size(1) < 2:
                continue
            with torch.no_grad():
                out = self._model(inputs, labels=inputs)
                sent_loss = out.loss.item()
                sent_ppl = float(np.exp(sent_loss))
                result.append({
                    "sentence": sent,
                    "perplexity": round(sent_ppl, 2)
                })

        return result

if __name__ == "__main__":
    meter = PerplexityEntorpyMeter(model_name="distilgpt2")
    sample_text = (
        "Furthermore, language models utilize transformer architectures to process "
        "vast token sequences seamlessly. This paragraph represents synthetic essay structures."
    )

    print("Computing Perplexity & Token Entropy Metrics...")
    results = meter.compute_metrics(sample_text)

    print(f"\n--- Document Perplexity: {results['perplexity']} ---")
    print(f"--- Mean Token Entropy: {results['mean_entropy']} bits ---")
    print("\n--- First 3 Token Entropy Breakdown ---")
    for item in results["token_entropy_scores"][:3]:
        print(item)

    print("\n--- Sentence Perplexities ---")
    for sent in results["sentence_perplexities"]:
        print(f"PPL: {sent['perplexity']} | Sent: \"{sent['sentence']}\"")