import io
import datetime
from typing import Dict, Any, List, Optional
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

class MasterSystemOrchestratorReportEngine:
    """
    Module 24: End-to-End Orchestrator & Multi-Format Report Generator
    Aggregates analytical results from Modules 1–23 into a unified execution payload 
    and generates downloadable PDF/JSON diagnostic reports for end users.
    """

    def __init__(self, system_version: str = "2.4.0"):
        self.system_version = system_version

    def compile_master_payload(
        self,
        subsystem1_data: Dict[str, Any],
        subsystem2_data: Dict[str, Any],
        subsystem3_data: Dict[str, Any],
        subsystem4_data: Dict[str, Any],
        subsystem5_data: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Combines outputs from all system subsystems into a single audit payload.
        """
        timestamp = datetime.datetime.utcnow().isoformat() + "Z"

        plag_eval = subsystem4_data.get("plagiarism_evaluation", {})
        ai_eval = subsystem4_data.get("synthetic_ai_evaluation", {})

        master_payload = {
            "audit_metadata": {
                "system_version": self.system_version,
                "timestamp_utc": timestamp,
                "filename": subsystem1_data.get("filename", "document.txt"),
                "total_tokens_processed": subsystem1_data.get("sliding_window_chunks", {}).get("total_tokens", 0)
            },
            "primary_scores": {
                "plagiarism_score_percentage": plag_eval.get("plagiarism_score_percentage", 0.0),
                "plagiarism_risk_level": plag_eval.get("risk_level", "Unknown"),
                "ai_probability_percentage": ai_eval.get("ai_probability_percentage", 0.0),
                "ai_classification": ai_eval.get("classification", "Unknown"),
                "ai_risk_tier": ai_eval.get("risk_tier", "Unknown")
            },
            "subsystem_details": {
                "ingestion_and_lexical": subsystem1_data,
                "language_and_stylometrics": subsystem2_data,
                "deep_neural_encoders": subsystem3_data,
                "classification_and_indexing": subsystem4_data,
                "rewriting_and_attribution": subsystem5_data or {}
            }
        }

        return master_payload

    def generate_pdf_report(self, master_payload: Dict[str, Any]) -> bytes:
        """
        Generates a styled binary PDF diagnostic report from the compiled master payload.
        """
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()
        
        # Custom Paragraph Styles
        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Heading1"],
            fontSize=22,
            leading=26,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=6
        )
        meta_style = ParagraphStyle(
            "MetaText",
            parent=styles["Normal"],
            fontSize=9,
            textColor=colors.HexColor("#64748B"),
            spaceAfter=12
        )
        section_style = ParagraphStyle(
            "SectionHeader",
            parent=styles["Heading2"],
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=12,
            spaceAfter=6
        )
        body_style = ParagraphStyle(
            "BodyTextCustom",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#334155")
        )

        elements = []

        # 1. Document Header
        metadata = master_payload["audit_metadata"]
        scores = master_payload["primary_scores"]

        elements.append(Paragraph("Document Integrity & AI Detection Audit", title_style))
        elements.append(Paragraph(
            f"Filename: <b>{metadata['filename']}</b> | Generated: {metadata['timestamp_utc']} | Engine v{metadata['system_version']}",
            meta_style
        ))
        elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#E2E8F0"), spaceAfter=12))

        # 2. Executive Score Summary Table
        summary_data = [
            ["Metric", "Score / Classification", "Risk Assessment"],
            ["Synthetic AI Score", f"{scores['ai_probability_percentage']}%", scores["ai_classification"]],
            ["Plagiarism Score", f"{scores['plagiarism_score_percentage']}%", scores["plagiarism_risk_level"]],
        ]

        t = Table(summary_data, colWidths=[180, 180, 180])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 14))

        # 3. Stylometric & Readability Diagnostics
        elements.append(Paragraph("Stylometric & Readability Profile", section_style))
        stylo = master_payload["subsystem_details"].get("language_and_stylometrics", {})
        entropy = stylo.get("perplexity_and_entropy", {})
        syntax = stylo.get("syntactic_summary", {})

        stylo_text = (
            f"<b>Perplexity:</b> {entropy.get('perplexity', 'N/A')} | "
            f"<b>Mean Token Entropy:</b> {entropy.get('mean_entropy', 'N/A')} bits | "
            f"<b>Avg Sentence Length:</b> {syntax.get('avg_sentence_length', 'N/A')} words | "
            f"<b>Length Std (Burstiness):</b> {syntax.get('sentence_length_std', 'N/A')}"
        )
        elements.append(Paragraph(stylo_text, body_style))
        elements.append(Spacer(1, 12))

        # 4. Attributed Sourcing & References
        elements.append(Paragraph("Matched Reference Attribution", section_style))
        ann_summary = master_payload["subsystem_details"].get("classification_and_indexing", {}).get("ann_retrieval_summary", {})
        ref_text = f"Top Vector Database Matches Found: <b>{ann_summary.get('matches_found', 0)}</b> | Max Cosine Similarity: <b>{ann_summary.get('max_similarity', 0.0) * 100:.1f}%</b>"
        elements.append(Paragraph(ref_text, body_style))

        doc.build(elements)
        buffer.seek(0)
        return buffer.getvalue()


if __name__ == "__main__":
    orchestrator = MasterSystemOrchestratorReportEngine()

    # Synthetic payload representing outputs from Subsystems 1-5
    mock_s1 = {"filename": "academic_essay.pdf", "sliding_window_chunks": {"total_tokens": 420}}
    mock_s2 = {
        "perplexity_and_entropy": {"perplexity": 18.4, "mean_entropy": 3.12},
        "syntactic_summary": {"avg_sentence_length": 16.5, "sentence_length_std": 4.2}
    }
    mock_s3 = {"branch_a_target_embedding_dim": 768}
    mock_s4 = {
        "ann_retrieval_summary": {"matches_found": 2, "max_similarity": 0.84},
        "plagiarism_evaluation": {"plagiarism_score_percentage": 68.5, "risk_level": "High Plagiarism Risk"},
        "synthetic_ai_evaluation": {"ai_probability_percentage": 78.2, "classification": "AI Generated (LLM)", "risk_tier": "High"}
    }

    print("Executing Module 24 (End-to-End Orchestrator & Multi-Format Report Generator)...")
    master_payload = orchestrator.compile_master_payload(mock_s1, mock_s2, mock_s3, mock_s4)
    pdf_bytes = orchestrator.generate_pdf_report(master_payload)

    print(f"\n--- Compiled Master JSON Payload Keys ---")
    print(list(master_payload.keys()))
    print(f"\n--- Primary Scores Summary ---")
    print(master_payload["primary_scores"])
    print(f"\n--- Generated Binary PDF Size: {len(pdf_bytes)} bytes ---")