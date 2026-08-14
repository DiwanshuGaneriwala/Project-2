import os
import re
import io
import chardet
from typing import Dict, Any, Union
from pypdf import PdfReader
from docx import Document
from striprtf.striprtf import rtf_to_text

class MultiFormatDocumentParser:
    SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.rtf', '.doc'}

    def __init__(self):
        pass

    def parse(self, file_source: Union[str, bytes], filename: str) -> Dict[str, Any]:
        ext = os.path.splitext(filename)[1].lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file extension: '{ext}'. Supported: {self.SUPPORTED_EXTENSIONS}")

        if isinstance(file_source, bytes):
            file_stream = io.BytesIO(file_source)
        else:
            with open(file_source, 'rb') as f:
                file_stream = io.BytesIO(f.read())

        if ext == '.pdf':
            raw_text, page_count = self._parse_pdf(file_stream)
        elif ext == '.docx':
            raw_text, page_count = self._parse_docx(file_stream)
        elif ext == '.txt':
            raw_text, page_count = self._parse_txt(file_stream)
        elif ext == '.rtf':
            raw_text, page_count = self._parse_rtf(file_stream)
        elif ext == '.doc':
            raw_text, page_count = self._parse_doc(file_stream)

        normalized_text = self.normalize_layout(raw_text)

        word_count = len(normalized_text.split())
        char_count = len(normalized_text)

        return {
            "filename": filename,
            "extension": ext,
            "raw_text": raw_text,
            "normalized_text": normalized_text,
            "metadata": {
                "page_count": page_count,
                "word_count": word_count,
                "character_count": char_count
            }
        }

    def _parse_pdf(self, stream: io.BytesIO) -> tuple[str, int]:
        reader = PdfReader(stream)
        text_num = []
        page_count = len(reader.pages)
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text_num.append(extracted)
        return "\n\n".join(text_num), page_count

    def _parse_docx(self, stream: io.BytesIO) -> tuple[str, int]:
        doc = Document(stream)
        full_text = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n\n".join(full_text), 1

    def _parse_txt(self, stream: io.BytesIO) -> tuple[str, int]:
        raw_bytes = stream.read()
        detection = chardet.detect(raw_bytes)
        encoding = detection.get('encoding') or 'utf-8'
        try:
            text = raw_bytes.decode(encoding)
        except (UnicodeDecodeError, TypeError):
            text = raw_bytes.decode('utf-8', errors='ignore')
        return text, 1

    def _parse_rtf(self, stream: io.BytesIO) -> tuple[str, int]:
        raw_bytes = stream.read()
        rtf_content = raw_bytes.decode('utf-8', errors='ignore')
        plain_text = rtf_to_text(rtf_content)
        return plain_text, 1

    
    def _parse_doc(self, stream: io.BytesIO) -> tuple[str, int]:
        raw_bytes = stream.read()
        ascii_text = raw_bytes.decode('latin-1', errors='ignore')
        printable_spans = re.findall(r'[A-Za-z0-9\s.,!?;:\'\"\-]{4,}', ascii_text)
        cleaned_doc_text = " ".join(printable_spans)
        return cleaned_doc_text, 1

    def normalize_layout(self, text: str) -> str:
        if not text:
            return ""
        text = re.sub(r'(\w+)-\s*[\r\n]+\s*(\w+)',r'\1\2', text)

        text = text.replace('\r\n','\n').replace('\r','\n')
        text = re.sub(r'[ \t]+', ' ', text)

        paragraphs = text.split('\n\n')
        normalized_paragraphs = []
        for p in paragraphs:
            flattened = re.sub(r'(?<!\n)\n(?!\n)', ' ', p)
            cleaned = re.sub(r'\s+', ' ', flattened).strip()
            if cleaned:
                normalized_paragraphs.append(cleaned)

        return "\n\n".join(normalized_paragraphs)

if __name__ == "__main__":
    parser = MultiFormatDocumentParser()

    sample_raw = """ Artificial Intelligence models Utilize transform architectures.
    This paragraph two with extra spaces."""

    result = parser.normalize_layout(sample_raw)
    print("--- Normalized Text Output ---")
    print(result)
