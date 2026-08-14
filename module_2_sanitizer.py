import re
import unicodedata
from typing import Dict, Any, List, Tuple
import ftfy

class TextTokenizerUnicodeSanitizer:
    Zero_WIDTH_PATTERN = re.compile(
        r'[\u200B-\u200D\uFEFF\u00AD\u200F\u202A-\u202E\u2060-\u206F\u0000-\u0008\u000B\u000C\u000E-\u001F]'
    )

    def __init__(self):
        pass

    def sanitize_and_tokenize(self, text: str) -> Dict[str, Any]:
        if not text:
            return {
                "cleaned_text": "",
                "sentences": [],
                "tokens": [],
                "removed_artifacts_count": 0
            }

        fixed_text = ftfy.fix_text(text)

        cleaned_text, zero_width_count = self.strip_invinsible_characters(fixed_text)
        normalized_text = unicodedata.normalize('NFKC', cleaned_text)
        unified_text = self.unify_punctuation(normalized_text)
        sentences = self.tokenize_sentence(unified_text)
        tokens = self.tokenize_words_with_spans(unified_text)

        return {
            "cleaned_text": unified_text,
            "sentences": sentences,
            "tokens": tokens,
            "removed_artificats_count": zero_width_count
        }

    def strip_invinsible_characters(self, text: str) -> Tuple[str, int]:
        matches = len(self.Zero_WIDTH_PATTERN.findall(text))
        cleaned = self.Zero_WIDTH_PATTERN.sub('', text)
        return cleaned, matches

    def unify_punctuation(self, text: str) -> str:
        text = re.sub(r'[\u201C\u201D\u201E\u00AB\u00B]', '"', text)
        text = re.sub(r'[\u2018\u2019\u201A\u201B\u0060\u00B1]', "'", text)
        text = re.sub(r'[\u2013\u2014\u2015]', '-', text)
        text = re.sub(r'\u2026', '...', text)
        text = re.sub(r'\.{4,}', '...', text)
        text = re.sub(r'[ \t]+', ' ', text)
        return text.strip()

    def tokenize_sentences(self, text: str) -> List[Dict[str, Any]]:
        sentence_regex = re.compile(r'[^.!?\n]+[.!?\n]', re.UNICODE)
        sentences = []
        for match in sentence_regex.finditer(text):
            sentence_text = match.group().strip()
            if sentence_text:
                sentences.append({
                    "text": sentence_text,
                    "start": match.start(),
                    "end": match.end()
                })
            return sentences

    def tokenize_words_with_spans(self, text: str) -> List[Dict[str, Any]]:
        word_regex = re.compile(r'\b\w+\b', re.UNICODE)
        tokens = []
        for match in word_regex.finditer(text):
            tokens.append({
                "word": match.group(),
                "start": match.start(),
                "end": match.end()
            })
        return tokens

if __name__ == "__main__":
    sanitizer = TextTokenizerUnicodeSanitizer()
    sample_text = "Artificialâ€™s Intelligence\u200b models—utilizing “transformer architectures”—are revolutionizing NLP."

    result = sanitizer.sanitize_and_tokenize(sample_text)
    print("--- Cleaned Text ---")
    print(result["cleaned_text"])
    print("\n--- Removed Invisible Artifacts ---")
    print(f"Count: {result['removed_artifacts_count']}")
    print("\n--- First 3 Word Tokens with Charachter Spans ---")
    print(result["tokens"][:3])