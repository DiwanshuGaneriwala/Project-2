import math
from typing import Dict, Any, List
import numpy as np
import spacy

class POSSyntacticVaritionExtractor:
    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self._nlp = None

    def _load_model(self):
        if self._nlp is None:
            try:
                self._nlp = spacy.load(self.model_name)
            except OSError:
                spacy.cli.download(self.model_name)
                self._nlp = spacy.load(self.model_name)

    def extract_syntactic_features(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            return {
                "sentence_count": 0,
                "token_count": 0,
                "avg_sentence_length": 0.0,
                "sentence_length_std": 0.0,
                "avg_word_length": 0.0,
                "pos_distribution": {},
                "clause_metrics": {},
                "syntactic_summary_vector": [0.0] * 12
            }
        self._load_model()
        doc = self._nlp(text)

        tokens = [token for token in doc if not token.is_space]
        words = [token for token in doc if token.is_alpha]
        sentences = list(doc.sents)

        total_tokens = len(tokens)
        total_words = len(words) if words else 1
        total_sent = len(sentences) if sentences else 1

        pos_counts = {
            "NOUN": 0, "VERB": 0, "ADJ": 0, "ADV": 0,
            "PRON": 0, "ADP": 0, "DET": 0, "CCONJ": 0,
            "SCONJ":0, "PUNCT": 0, "AUX": 0
        }

        for token in tokens:
            pos = token.pos
            if pos in pos_counts:
                pos_counts[pos] += 1

        pos_ratios = {
            f"{k.lower()}_ratio": round(v / total_words, 4)
            for k, v in pos_counts.items() if k != "PUNCT"
        }
        pos_ratios["punct_ratio"] = round(pos_counts["PUNCT"] / total_tokens, 4)

        sent_lengths = [len([t for t in sent if not t.is_space]) for sent in sentences]
        avg_sent_len = float(np.mean(sent_lengths)) if sent_lengths else 0.0
        sent_len_std = float(np.std(sent_lengths)) if sent_lengths else 0.0

        avg_word_len = float(np.mean([len(w.text) for w in words])) if words else 0.0

        subordinate_clause_count = 0
        relative_clause_count = 0
        passive_voice_count = 0

        for token in doc:
            if token.dep_ in ("advcl", "mark"):
                subordinate_clause_count += 1
            elif token.dep_ == "relcl":
                relative_clause_count += 1
            elif token.dep_ in ("nsubjpass", "auxpass"):
                passive_voice_count += 1

        clause_metrics = {
            "subordinate_clause_count": subordinate_clause_count,
            "relative_clause_count": relative_clause_count,
            "passive_voice_count": passive_voice_count,
            "subordinate_per_sentence": round(subordinate_clause_count / total_sent, 4),
            "passive_per_sentence": round(passive_voice_count / total_sent, 4)
        }

        summary_vector = [
            round(avg_sent_len, 4),
            round(avg_sent_len, 4),
            round(avg_sent_len, 4),
            pos_ratios.get("noun-ratio", 0.0),
            pos_ratios.get("verb-ratio", 0.0),
            pos_ratios.get("adj-ratio", 0.0),
            pos_ratios.get("adv-ratio", 0.0),
            pos_ratios.get("pron-ratio", 0.0),
            pos_ratios.get("adp-ratio", 0.0),
            clause_metrics["subordinate_per_sentence"],
            clause_metrics["passive_per_sentence"],
            pos_ratios.get("punct_ratio", 0.0)
        ]

        return {
            "sentence_count": total_sent,
            "token_count": total_tokens,
            "avg_sentence_length": round(avg_sent_len, 2),
            "sentence_length_std": round(sent_len_std, 2),
            "avg_word_length": round(avg_word_len, 2),
            "pos_distribution": pos_ratios,
            "clause_metrics": clause_metrics,
            "syntactic_summary_vector": summary_vector
        }

if __name__ == "__main__":
    extractor = POSSyntacticVaritionExtractor()
    sample_text = (
        "Although transformer architectures have gained widespread popularity, human writers "
        "frequently vary their sentence structures. Short sentences create emphasis. However, "
        "when complex ideas are introduced, longer compound-complex sentences with subordinate "
        "clauses are systematically constructed by scholars."
    )

    print("Extracting POS and Syntactic Features...")
    results = extractor.extract_syntactic_features(sample_text)

    print(f"\n--- Sentence Count: {results['sentence_count']} ---")
    print(f"--- Avg Sentence Length: {results['avg_sentence_length']} words ---")
    print(f"--- Sentence Length Std Dev: {results['sentence_length_std']} ---")
    print(results["pos_distribution"])
    print("\n--- Clause & Voice Metrics ---")
    print(results["clause_metrics"])
    print("\n--- 12-Dimensional Syntactic Vector (for Module 10) ---")
    print(results["syntactic_summary_vector"])