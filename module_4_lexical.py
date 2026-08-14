from typing import Dict, Any, List, Optional
import nltk
from nltk.corpus import wordnet as wn
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import textstat

try:
    wn.ensure_loaded()
except Exception:
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('punkt')
    nltk.download('averaged_perceptron_tagger')

class LexicalDicitionaryEngine:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()

    def analyze_lexical(self, text: str) -> Dict[str, Any]:
        if not text.strip():
            return {
                "lemmas": [],
                "readability": {},
                "lexical_diversity": 0.0
            }

        tokens = word_tokenize(text)
        lemmatized_tokens = [
            {
                "original": token,
                "lemma": self.lemmatizer.lemmatize(token.lower())
            }
            for token in tokens if token.isalnum()
        ]

        words_only = [t["lemma"] for t in lemmatized_tokens]
        lex_diversity = len(set(words_only)) / len(words_only) if words_only else 0.0

        readability_scores = self.compute_readability(text)

        return {
            "token_count": len(tokens),
            "lexical_diversity": round(lex_diversity, 4),
            "lemmas": lemmatized_tokens,
            "readability": readability_scores
        }

    def lookup_word(self, word: str, pos: Optional[str] = None) -> Dict[str, Any]:
        clean_word = word.strip().lower()
        synsets = wn.synsets(clean_word)

        if not synsets:
            return {
                "word": clean_word,
                "found": False,
                "definitions": [],
                "synonyms": [],
                "antonyms": []
            }

        definitions = []
        synonyms = set()
        antonyms = set()
        for syn in synsets[:3]:
            definitions.append({
                "part_of_speech": syn.pos(),
                "definition": syn.definition(),
                "examples": syn.examples()
            })
            for lemma in syn.lemmas():
                syn_name = lemma.name().replace('_', ' ')
                if syn_name.lower() != clean_word:
                    synonyms.add(syn_name)
                if lemma.antonyms():
                    for ant in lemma.antonyms():
                        antonyms.add(ant.name().replace('_', ' '))

        return {
            "word": clean_word,
            "found": True,
            "definitions": definitions,
            "synonyms": list(synonyms)[:8],
            "antonyms": list(antonyms)[:5]
        }

    def compute_readability(self, text: str) -> Dict[str, Any]:
        return {
            "flesch_reading_ease": textstat.flesch_reading_ease(text),
            "flesch_kincaid_grade": textstat.flesch_kincaid_grade(text),
            "gunning_fog": textstat.gunning_fog(text),
            "automated_readability_index": textstat.automated_readability_index(text),
            "coleman_liau_index": textstat.coleman_liau_index(text),
            "reading_time_seconds": textstat.reading_time(text)
        }

if __name__ == "__main__":
    lex_engine = LexicalDicitionaryEngine()
    sample_essay = (
        "Artificial Intelligence has rapidly altered the structure of higher education. "
        "Large Language Models can summarize complex essays and evaluate syntatic structures."
    )

    print("--- Lexical Analysis Output ---")
    analysis = lex_engine.analyze_lexical(sample_essay)
    print(f"Lexical Diversity: {analysis['lexical_diversity']}")
    print(f"Readability Scores: {analysis['readability']}")
    print("\n--- Word Lookup Tooltip Demo: 'syntatic' ---")
    lookup = lex_engine.lookup_word("syntatic")
    print(lookup)