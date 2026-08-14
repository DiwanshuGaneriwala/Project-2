from typing import Dict, Any, List
import torch
from transformers import AutoTokenizer

class TokenizationChunkingEngine:
    def __init__(self, model_name: str = "xlm-roberta-base"):
        self.model_name = model_name
        self._tokenizer = None

    def _load_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    def create_sliding_chunks(
            self,
            text: str,
            max_tokens: int = 512,
            overlap: int = 50,
    ) -> Dict[str, Any]:
        if not text.strip():
            return {
                "total_tokens": 0,
                "chunk_count": 0,
                "chunks": []
            }

        self._load_tokenizer()

        encoding = self._tokenizer(
            text,
            return_offset_mapping=True,
            add_special_tokens=False
        )

        input_ids = encoding["inputs_ids"]
        offset_mapping = encoding["offset_mapping"]
        total_tokens = len(input_ids)

        effective_chunk_size = max_tokens - 2
        stride = effective_chunk_size - overlap

        if stride <= 0:
            raise ValueError(f"max_tokens ({max_tokens}) must be greater than overlap ({overlap}) + 2.")

        chunks = []
        chunk_idx = 0

        for start_idx in range(0, total_tokens, stride):
            end_idx = min(start_idx + effective_chunk_size, total_tokens)

            chunk_tokens_ids = input_ids[start_idx:end_idx]
            chunk_offset = offset_mapping[start_idx: end_idx]

            if chunk_offset:
                start_char = chunk_offset[0][0]
                end_char = chunk_offset[-1][1]
                chunk_text = text[start_char:end_char]
            else:
                start_char, end_char, chunk_text = 0, 0, ""

            full_input_ids = self._tokenizer.build_inputs_with_special_tokens(chunk_tokens_ids)

            chunks.append({
                "chunk_index": chunk_idx,
                "start_token": start_idx,
                "end_token": end_idx,
                "token_count": len(full_input_ids),
                "start_char": start_char,
                "end_char": end_char,
                "text": chunk_text,
                "inputs_ids": full_input_ids
            }) 

            chunk_idx += 1

            if end_idx >= total_tokens:
                break

        return {
            "total_tokens": total_tokens,
            "chunk_count": len(chunks),
            "max_tokens_per_chunk": max_tokens,
            "overlap": overlap,
            "chunks": chunks
        }

if __name__ == "__main__":
    chunker = TokenizationChunkingEngine(model_name='xlm-roberta-base')
    pargraph = (
        "Artificial Intelligence detection system untilize tranformer encoders "
        "to extract syntatic and semantic contextual representation from essays. "
    )
    long_essay = pargraph * 45 

    print("Running Sliding-Window Chunking Engine...")
    result = chunker.create_sliding_chunks(long_essay, max_tokens=256, overlap=40)

    print(f"\n--- Total Tokens Processed: {result['total_tokens']} ---")
    print(f"--- Total Chunks Generated: {result['chunk_count']} ---")

    for c in result["chunks"]:
        print(f"\n[Chunk #{c['chunk_index']}] Tokens: {c['token_count']} | Chars: [{c['start_char']}:{c['end_char']}]")
        print(f"Sample Text: \"{c['text'][:80]}...\"")