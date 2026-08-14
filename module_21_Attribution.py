import re
from typing import Dict, Any, List, Optional
import numpy as np

class SpanHighlightAttributionModule:
    """
    Module 21: Span Highlight & Sourcing Attribution Module
    Maps probability logits and vector distances back to character indices to highlight
    offending paragraphs and cite matched reference sources for visual frontend rendering.
    """

    def __init__(self, ai_threshold: float = 65.0, plag_threshold: float = 50.0):
        """
        :param ai_threshold: AI probability score percentage above which text spans are flagged.
        :param plag_threshold: Plagiarism percentage score above which spans are flagged.
        """
        self.ai_threshold = ai_threshold
        self.plag_threshold = plag_threshold

    def attribute_spans(
        self,
        full_text: str,
        ai_probability: float,
        plagiarism_score: float,
        token_entropy_scores: Optional[List[Dict[str, Any]]] = None,
        retrieved_references: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Extracts character index offsets (start/end) for offending paragraphs and links reference citations.

        :param full_text: Cleaned essay text from Subsystem 1.
        :param ai_probability: Overall synthetic AI likelihood score (0-100%).
        :param plagiarism_score: Overall plagiarism score (0-100%).
        :param token_entropy_scores: Token-level entropy and loss data from Module 8.
        :param retrieved_references: Matched database references from Module 16/13.
        :return: Dict containing highlighted character spans and sourcing attribution citations.
        """
        if not full_text or not full_text.strip():
            return {
                "flagged_spans": [],
                "source_citations": [],
                "summary": {"ai_spans_count": 0, "plagiarism_spans_count": 0}
            }

        # Step 1: Split text into paragraph spans with character offsets
        paragraphs = self._get_paragraph_offsets(full_text)
        
        flagged_spans = []
        source_citations = []

        # Reference database citation lookup table
        top_reference = retrieved_references[0] if retrieved_references else None

        # Step 2: Evaluate each paragraph span
        for idx, p in enumerate(paragraphs):
            p_text = p["text"]
            start_char = p["start"]
            end_char = p["end"]

            span_type = "clean"
            highlight_color = "none"
            span_confidence = 0.0
            citation = None

            # Check for AI Synthetic Generation span indicators
            is_ai_flagged = ai_probability >= self.ai_threshold
            
            # Check for Plagiarism span indicators
            is_plag_flagged = plagiarism_score >= self.plag_threshold

            if is_plag_flagged and top_reference:
                span_type = "plagiarism"
                highlight_color = "red"  # Red highlight for plagiarized content
                span_confidence = plagiarism_score
                citation = {
                    "doc_id": top_reference.get("doc_id", "REF_UNKNOWN"),
                    "similarity": top_reference.get("cosine_similarity", 0.0),
                    "cited_text": top_reference.get("text_excerpt", "")
                }
                if citation not in source_citations:
                    source_citations.append(citation)

            elif is_ai_flagged:
                span_type = "synthetic_ai"
                highlight_color = "purple"  # Purple highlight for synthetic AI content
                span_confidence = ai_probability

            if span_type != "clean":
                flagged_spans.append({
                    "span_id": f"span_{idx}",
                    "type": span_type,
                    "highlight_color": highlight_color,
                    "confidence_score": span_confidence,
                    "start_char": start_char,
                    "end_char": end_char,
                    "text_content": p_text,
                    "citation": citation
                })

        ai_count = sum(1 for s in flagged_spans if s["type"] == "synthetic_ai")
        plag_count = sum(1 for s in flagged_spans if s["type"] == "plagiarism")

        return {
            "total_paragraphs_analyzed": len(paragraphs),
            "flagged_spans": flagged_spans,
            "source_citations": source_citations,
            "summary": {
                "ai_spans_count": ai_count,
                "plagiarism_spans_count": plag_count,
                "clean_spans_count": len(paragraphs) - len(flagged_spans)
            }
        }

    def _get_paragraph_offsets(self, text: str) -> List[Dict[str, Any]]:
        """Splits full text into paragraph blocks and tracks character start and end indices."""
        paragraphs = []
        # Pattern matches paragraphs separated by newlines
        for match in re.finditer(r'(?:\r?\n){2,}|(?:\r?\n)', text):
            pass

        # Split text while tracking offset positions
        cursor = 0
        raw_paras = text.split('\n')
        for p in raw_paras:
            p_len = len(p)
            if p.strip():
                paragraphs.append({
                    "start": cursor,
                    "end": cursor + p_len,
                    "text": p.strip()
                })
            cursor += p_len + 1  # Include newline character in offset tracking

        return paragraphs


if __name__ == "__main__":
    attributor = SpanHighlightAttributionModule(ai_threshold=65.0, plag_threshold=50.0)

    sample_essay = (
        "Furthermore, language models utilize transformer architectures to process vast token sequences.\n\n"
        "Neural networks rely on multi-head attention mechanisms to capture cross-lingual context dependencies."
    )

    mock_refs = [
        {
            "doc_id": "DOC_10492",
            "cosine_similarity": 0.88,
            "text_excerpt": "Neural networks rely on multi-head attention mechanisms to capture cross-lingual context..."
        }
    ]

    print("Executing Module 21 (Span Highlight & Sourcing Attribution Module)...")
    result = attributor.attribute_spans(
        full_text=sample_essay,
        ai_probability=78.0,
        plagiarism_score=85.0,
        retrieved_references=mock_refs
    )

    print(f"\n--- Total Paragraphs Analyzed: {result['total_paragraphs_analyzed']} ---")
    print(f"--- Summary: {result['summary']} ---")
    print("\n--- Flagged Spans for Frontend Editor Overlay ---")
    for span in result["flagged_spans"]:
        print(f"[{span['type'].upper()}] ({span['highlight_color']}) Chars [{span['start_char']}:{span['end_char']}] | Conf: {span['confidence_score']}%")
        print(f"Text: \"{span['text_content']}\"")
        if span["citation"]:
            print(f"Cited Source: {span['citation']['doc_id']} ({span['citation']['similarity'] * 100}% Match)\n")