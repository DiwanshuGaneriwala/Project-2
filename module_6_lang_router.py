from typing import Dict, Any, List
from langdetect import detect_langs, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 42

class LanguageIdentificationRouter:
    ISO_MAP = {
        "en": "English",
        "hi": "Hindi",
        "fr": "French",
        "ko": "Korean",
        "es": "Spanish",
        "de": "German",
        "zh-cn": "Chinese (Simiplified)",
        "ja": "Japanese",
        "ru": "Russian",
        "ar": "Arabic"
    }

    def __init__(self, fallback_lang: str = "en"):
        self.fallback_lang = fallback_lang

    def detect_languages(self, text: str, threshold: float = 0.15) -> Dict[str, Any]:
        if not text or not text.strip():
            return{
                "primary_language": self.fallback_lang,
                "primary_language_name": self.ISO_MAP.get(self.fallback_lang, "Unknown"),
                "confidence": 1.0,
                "secondary_languages": [],
                "all_detected": [{"code": self.fallback_lang, "probability": 1.0}]
            }

        try:
            predictions = detect_langs(text)

            detected_list = [
                {
                    "code": str(pred.lang),
                    "name": self.ISO_MAP.get(str(pred.lang), str(pred.lang).upper()),
                    "probability": round(float(pred.prob), 4)
                }
                for pred in predictions
            ]

            primary = detected_list[0]

            secondary = [
                lang for lang in detected_list[1:]
                if lang["probability"] >= threshold
            ]

            return {
                "primary_language": primary["code"],
                "primary_language_name": primary["name"],
                "confidence": primary["probability"],
                "secondary_languages": secondary,
                "all_detected": detected_list
            }
        except LangDetectException:
            return {
                "primary_language": self.fallback_lang,
                "primary_language_name": self.ISO_MAP.get(self.fallback_lang, "Unknown"),
                "confidence": 0.0,
                "secondary_languages": [],
                "all_detected": [{"code": self.fallback_lang, "probability": 0.0}]
            }

if __name__ == "__main__":
    router = LanguageIdentificationRouter()
    sample_en = "Artificial Intelligence essay detection models evaluate document features and style."
    res_en = router.detect_language(sample_en)
    print("--- Test 1 (English Output) ---")
    print(f"Primary: {res_en['primary_languge_name']} ({res_en['primary_languge']} | Confidence: {res_en['confidence']})")

    sample_hi = "यह निबंध कृत्रिम बुद्धिमत्ता और मशीन लर्निंग के बारे में है। Artificial Intelligence is evolving."
    res_hi = router.detect_languages(sample_hi)
    print("\n--- Test 2 (Multilingual Output) ---")
    print(f"Primary: {res_hi['primary_language_name']} ({res_hi['primary_language']}) | Confidence: {res_hi['confidence']}")
    print(f"Secondary Languages: {res_hi['secondary_languages']}")