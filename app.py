from fastapi import FastAPI, UploadFile, File, HTTPException, Response
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import uvicorn

# --- Subsystem 1 Imports ---
from module_1_parser import MultiFormatDocumentParser
from module_2_sanitizer import TextTokenizerUnicodeSanitizer
from module_3_gec import NeuralGECEngine
from module_4_lexical import LexicalDictionaryEngine
from module_5_chunker import TokenizationChunkingEngine

# --- Subsystem 2 Imports ---
from module_6_lang_router import LanguageIdentificationRouter
from module_7_lang_embedder import LanguageConditionEmbeddingGenerator
from module_8_entorpy import PerplexityEntropyMeter
from module_9_syntaxt import POSSyntacticVariationExtractor
from module_10_stylometer import StylometricFeatureAggregator

# --- Subsystem 3 Imports ---
from module_11_target_encoder import TargetTransformerEncoder
from module_12_reference_encoder import ReferenceTransformerEncoder
from module_13_siamese_distance import SiameseParagraphDistanceModule
from module_14_bilstm import BiLstmStructureFlowBranch
from module_15_attention import ContextualSelfAttentionMechanism

# --- Subsystem 4 Imports ---
from module_16_ann_retrival import ANNRetrievalEngine
from module_17_concatenation_alignment import ConcatenationLayerAlignmentModule
from module_18_joint_fusion_head import JointFusionHead
from module_19_Plagiarism_head import PlagiarismScoringHead
from module_20_Scoring_head import SyntheticAIScoringHead

# --- Subsystem 5 Imports ---
from module_21_Attribution import SpanHighlightAttributionModule
from module_22_Humanizer import GenerativeHumanizationEngine
from module_23_verifier import SemanticReVerificationEngine

# --- Subsystem 6 Imports ---
from module_24_orchestrator import MasterSystemOrchestratorReportEngine 
from module_25_mlops import ProductionMLOpsMonitoringEngine                        

app = FastAPI(title="Multi-Lingual AI Text & Plagiarism Detection Engine", version="2.5.0")

# Module Initializations
parser = MultiFormatDocumentParser()
sanitizer = TextTokenizerUnicodeSanitizer()
gec_engine = NeuralGECEngine()
lex_engine = LexicalDictionaryEngine()
chunker_engine = TokenizationChunkingEngine()

lang_router = LanguageIdentificationRouter()
lang_embedder = LanguageConditionEmbeddingGenerator(embedding_dim=64)
entropy_meter = PerplexityEntropyMeter(model_name="distilgpt2")
syntax_extractor = POSSyntacticVariationExtractor()
stylometer_aggregator = StylometricFeatureAggregator(target_vector_dim=32)

target_encoder = TargetTransformerEncoder(model_name="xlm-roberta-base")
reference_encoder = ReferenceTransformerEncoder(model_name="xlm-roberta-base", shared_backbone=target_encoder._backbone)
siamese_distance = SiameseParagraphDistanceModule()
bilstm_branch = BiLstmStructureFlowBranch(input_dim=768, hidden_dim=256)
attention_mechanism = ContextualSelfAttentionMechanism(embed_dim=512, num_heads=8)

ann_engine = ANNRetrievalEngine(embedding_dim=768, index_type="HNSW")
alignment_module = ConcatenationLayerAlignmentModule(lang_dim=64, stylo_dim=32, attn_dim=512, siamese_dim=3072, aligned_projection_dim=256)
fusion_head = JointFusionHead(input_dim=1024, hidden_dim1=512, hidden_dim2=256)
plag_scoring_head = PlagiarismScoringHead(temperature=1.0)
ai_head = SyntheticAIScoringHead(temperature=1.0)

attributor_module = SpanHighlightAttributionModule(ai_threshold=65.0, plag_threshold=50.0)
humanizer_engine = GenerativeHumanizationEngine()
verifier_engine = SemanticReVerificationEngine()
orchestrator = MasterSystemOrchestratorReportEngine()
mlops_engine = ProductionMLOpsMonitoringEngine()

# =====================================================================
# REQUEST SCHEMAS
# =====================================================================


class TextPayload(BaseModel):
    text: str

class Subsystem2Payload(BaseModel):
    text: str
    lexical_data: dict = {}

class ReferenceDocItem(BaseModel):
    doc_id: str
    text: str

class ReferenceBatchPayload(BaseModel):
    documents: List[ReferenceDocItem]

class BiLstmPayload(BaseModel):
    hidden_states: List[List[float]]

class Subsystem3Payload(BaseModel):
    target_essay_text: str
    reference_documents: Optional[List[ReferenceDocItem]] = []

class IndexDocumentPayload(BaseModel):
    documents: List[Dict[str, Any]]

class QueryPayload(BaseModel):
    target_vector: List[float]
    top_k: int = 5

class LayerFusionPayload(BaseModel):
    language_vector: List[float]
    stylometric_vector: List[float]
    attended_attention_vector: List[float]
    siamese_distance_vector: Optional[List[float]] = None

class JointFusionPayload(BaseModel):
    fused_multi_modal_vector: List[float]

class PlagiarismScorePayload(BaseModel):
    plagiarism_logits: List[float]
    max_cosine_similarity: Optional[float] = None

class Subsystem4Payload(BaseModel):
    target_vector: List[float]
    language_vector: List[float]
    stylometric_vector: List[float]
    attended_attention_vector: List[float]
    siamese_distance_vector: Optional[List[float]] = None
    perplexity: Optional[float] = None
    mean_entropy: Optional[float] = None

class AttributionPayload(BaseModel):
    full_text: str
    ai_probability: float
    plagiarism_score: float
    retrieved_references: Optional[List[Dict[str, Any]]] = []

class HumanizeRequestPayload(BaseModel):
    full_text: str
    flagged_spans: List[Dict[str, Any]]
    intensity: Optional[str] = "medium"

class VerificationPayload(BaseModel):
    original_text: str
    humanized_text: str
    new_ai_score: float
    new_plagiarism_score: float
    previous_ai_score: Optional[float] = None
    previous_plagiarism_score: Optional[float] = None

class FeedbackPayload(BaseModel):
    document_id: str
    predicted_ai_score: float
    user_flagged_false_positive: bool
    user_notes: Optional[str] = None

class DriftCheckPayload(BaseModel):
    target_vector: List[float]

# =====================================================================
# SUBSYSTEM 1 ENDPOINTS
# =====================================================================

@app.post("/api/v1/parse-document")
async def parser_document_endpoint(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()
        parsed_doc = parser.parse(file_source=file_bytes, filename=file.filename)
        sanitized_data = sanitizer.sanitize_and_tokenize(parsed_doc["normalized_text"])
        return {
            "status": "success",
            "filename": parsed_doc["filename"],
            "metadata": parsed_doc["metadata"],
            "sanitizer_output": sanitized_data
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
async def analyze_grammar_endpoint(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()
        parsed_doc = parser.parse(file_source=file_bytes, filename=file.filename)
        sanitized_data = sanitizer.sanitize_and_tokenize(parsed_doc["normalized_text"])
        gec_data = gec_engine.correct_grammar(sanitized_data["cleaned_text"])

        return {
            "status": "success",
            "filename": parsed_doc["filename"],
            "cleaned_text": sanitized_data["cleaned_text"],
            "gec_output": gec_data
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/analyze-lexical")
async def analyze_lexical_endpoint(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()
        parsed_doc = parser.parse(file_source=file_bytes, filename=file.filename)
        sanitized_data = sanitizer.sanitize_and_tokenize(parsed_doc["normalized_text"])
        lexical_data = lex_engine.analyze_lexical(sanitized_data["cleaned_text"])

        return {
            "status": "success",
            "filename": parsed_doc["filename"],
            "lexical_analysis": lexical_data
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/v1/word-lookup/{word}")
async def word_lookup_endpoint(word: str):
    return lex_engine.lookup_word(word)

@app.post("/api/v1/subsystem1/full-ingest")
async def subsystem1_full_pipeline(file: UploadFile = File(...)):
    try: 
        file_bytes = await file.read()
        parsed_doc = parser.parse(file_source=file_bytes, filename=file.filename)
        sanitized = sanitizer.sanitize_and_tokenize(parsed_doc["normalized_text"])
        gec_output = gec_engine.correct_grammar(sanitized["cleaned_text"])
        lexical_output = lex_engine.analyze_lexical(gec_output["corrected_text"])

        chunk_output = chunker_engine.create_sliding_chunks(
            text=gec_output["corrected_text"],
            max_tokens=512,
            overlap=50
        )

        return {
            "status": "success",
            "filename": parsed_doc["filename"],
            "metadata": parsed_doc["metadata"],
            "cleaned_text": gec_output["corrected_text"],
            "gec_errors": gec_output["errors"],
            "lexical_analysis": lexical_output,
            "sliding_window_chunks": chunk_output
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# =====================================================================
# SUBSYSTEM 2 ENDPOINTS
# =====================================================================

@app.post("/api/v1/subsystem2/detect-language")
async def detect_language_endpoint(payload: TextPayload):
    try:
        result = lang_router.detect_language(payload.text)
        return {"status": "success", "language_routing": result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem2/language-embedding")
async def language_embedding_endpoint(payload: TextPayload):
    try:
        detection = lang_router.detect_language(payload.text)
        condition_vector = lang_embedder.generate_weighted_multilingual_embedding(
            detection["all_detected"]
        )
        return {
            "status": "success",
            "detection": detection,
            "condition_embedding": condition_vector
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem2/compute-entropy")
async def compute_entropy_endpoint(payload: TextPayload):
    try:
        metrics = entropy_meter.compute_metrics(payload.text)
        return {"status": "success", "metrics": metrics}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem2/extract-syntax")
async def extract_syntax_endpoint(payload: TextPayload):
    try:
        syntax_data = syntax_extractor.extract_syntactic_features(payload.text)
        return {"status": "success", "syntactic_analysis": syntax_data}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem2/full-extraction")
async def subsystem2_full_pipeline(payload: Subsystem2Payload):
    try:
        text = payload.text
        lang_detection = lang_router.detect_language(text)
        lang_condition_vec = lang_embedder.generate_weighted_multilingual_embedding(
            lang_detection["all_detected"]
        )
        entropy_metrics = entropy_meter.compute_metrics(text)
        syntax_metrics = syntax_extractor.extract_syntactic_features(text)
        unified_stylometric_vec = stylometer_aggregator.aggregate_features(
            entropy_data=entropy_metrics,
            syntactic_data=syntax_metrics,
            lexical_data=payload.lexical_data
        )

        return {
            "status": "success",
            "language_routing": lang_detection,
            "language_condition_vector": lang_condition_vec,
            "perplexity_and_entropy": {
                "perplexity": entropy_metrics["perplexity"],
                "mean_entropy": entropy_metrics["mean_entropy"],
            },
            "syntactic_summary": {
                "sentence_count": syntax_metrics["sentence_count"],
                "avg_sentence_length": syntax_metrics["avg_sentence_length"],
                "sentence_length_std": syntax_metrics["sentence_length_std"],
            },
            "aggregated_stylometric_vector": unified_stylometric_vec
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# =====================================================================
# SUBSYSTEM 3 ENDPOINTS
# =====================================================================

@app.post("/api/v1/subsystem3/encode-target")
async def encode_target_endpoint(payload: TextPayload):
    try:
        encoding_result = target_encoder.encode_text(payload.text)
        return {
            "status": "success",
            "branch": "Branch A (Target Transformer Encoder)",
            "encoding": {
                "embedding_dim": encoding_result["embedding_dim"],
                "token_count": encoding_result["token_count"],
                "target_vector": encoding_result["target_vector"]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem3/encode-references")
async def encode_references_endpoint(payload: ReferenceBatchPayload):
    try:
        docs = [item.dict() for item in payload.documents]
        encoded_refs = reference_encoder.encode_reference_batch(docs)
        return {
            "status": "success",
            "branch": "Branch B (Reference Transformer Encoder)",
            "count": len(encoded_refs),
            "encoded_references": encoded_refs
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem3/bilstm-flow")
async def bilstm_flow_endpoint(payload: BiLstmPayload):
    try:
        result = bilstm_branch.forward(payload.hidden_states)
        return {
            "status": "success",
            "module": "Module 14: BiLSTM Structure Flow Branch",
            "bilstm_analysis": result
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem3/full-encoder-branches")
async def subsystem3_full_pipeline(payload: Subsystem3Payload):
    try:
        target_res = target_encoder.encode_text(payload.target_essay_text)

        distance_res = {}
        if payload.reference_documents:
            ref_docs_dict = [doc.dict() for doc in payload.reference_documents]
            encoded_refs = reference_encoder.encode_reference_batch(ref_docs_dict)
            distance_res = siamese_distance.compute_batch_distances(
                target_vec=target_res["target_vector"],
                reference_docs=encoded_refs
            )
        
        # BiLSTM requires the 2D sequence hidden states from Branch A
        bilstm_res = bilstm_branch.forward(target_res.get("sequence_hidden_states", []))
        attention_res = attention_mechanism.forward(bilstm_res.get("hidden_states", []))
        
        return {
            "status": "success",
            "branch_a_target_embedding_dim": target_res.get("embedding_dim", 0),
            "branch_b_siamese_distances": distance_res,
            "bilstm_sequence_flow_dim": bilstm_res.get("bilstm_output_dim", 0),
            "contextual_self_attention": {
                "attended_vector_dim": attention_res.get("attended_vector_dim", 0),
                "flagged_anomalies": attention_res.get("flagged_anomaly_indices", []),
                "attended_feature_vector": attention_res.get("attended_feature_vector", [])
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# =====================================================================
# SUBSYSTEM 4 ENDPOINTS
# =====================================================================

@app.post("/api/v1/subsystem4/index-documents")
async def index_documents_endpoint(payload: IndexDocumentPayload):
    try:
        res = ann_engine.add_documents(payload.documents)
        return {
            "status": "success",
            "module": "Module 16: ANN Retrieval Engine",
            "index_summary": res
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem4/query-ann")
async def query_ann_endpoint(payload: QueryPayload):
    try:
        results = ann_engine.query_index(target_vector=payload.target_vector, top_k=payload.top_k)
        return {"status": "success", "retrieved_matches": results}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem4/fuse-layers")
async def fuse_layers_endpoint(payload: LayerFusionPayload):
    try:
        fusion_result = alignment_module.forward(
            lang_vector=payload.language_vector,
            stylo_vector=payload.stylometric_vector,
            attn_vector=payload.attended_attention_vector,
            siamese_vector=payload.siamese_distance_vector
        )
        return {
            "status": "success",
            "module": "Module 17: Concatenation & Layer Alignment Module",
            "fused_output": fusion_result
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem4/evaluate-joint-fusion")
async def evaluate_joint_fusion_endpoint(payload: JointFusionPayload):
    try:
        results = fusion_head.forward(payload.fused_multi_modal_vector)
        return {
            "status": "success",
            "module": "Module 18: Joint Fusion Head (MLP Meta-Classifier)",
            "meta_classifier_outputs": results
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem4/score-plagiarism")
async def score_plagiarism_endpoint(payload: PlagiarismScorePayload):
    try:
        results = plag_scoring_head.compute_score(
            plagiarism_logits=payload.plagiarism_logits,
            max_cosine_similarity=payload.max_cosine_similarity
        )
        return {
            "status": "success",
            "module": "Module 19: Plagiarism Probability Scoring Head",
            "plagiarism_evaluation": results
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem4/full-classification")
async def subsystem4_full_pipeline(payload: Subsystem4Payload):
    try:    
        ann_matches = ann_engine.query_index(payload.target_vector, top_k=3)
        highest_sim = ann_matches["highest_similarity"]

        fusion_input = alignment_module.forward(
            lang_vector=payload.language_vector,
            stylo_vector=payload.stylometric_vector,
            attn_vector=payload.attended_attention_vector,
            siamese_vector=payload.siamese_distance_vector
        )

        meta_outputs = fusion_head.forward(fusion_input["multi_modal_fused_vector"])
        plag_results = plag_scoring_head.compute_score(
            plagiarism_logits=meta_outputs["plagiarism_logits"],
            max_cosine_similarity=highest_sim
        )
        ai_results = ai_head.compute_score(
            ai_logits=meta_outputs["ai_logits"],
            perplexity=payload.perplexity,
            mean_entropy=payload.mean_entropy
        )

        return {
            "status": "success",
            "ann_retrieval_summary": {"matches_found": ann_matches["match_count"], "max_similarity": highest_sim},
            "plagiarism_evaluation": plag_results,
            "synthetic_ai_evaluation": ai_results
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# =====================================================================
# SUBSYSTEM 5 ENDPOINTS
# =====================================================================

@app.post("/api/v1/subsystem5/attribute-spans")
async def attribute_spans_endpoint(payload: AttributionPayload):
    try:
        attribution_results = attributor_module.attribute_spans(
            full_text=payload.full_text,
            ai_probability=payload.ai_probability,
            plagiarism_score=payload.plagiarism_score,
            retrieved_references=payload.retrieved_references
        )
        return {
            "status": "success",
            "module": "Module 21: Span Highlight & Sourcing Attribution Module",
            "attribution_data": attribution_results
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem5/humanize-text")
async def humanize_text_endpoint(payload: HumanizeRequestPayload):
    try:
        results = humanizer_engine.rewrite_flagged_spans(
            full_text=payload.full_text,
            flagged_spans=payload.flagged_spans,
            intensity=payload.intensity
        )
        return {
            "status": "success",
            "module": "Module 22: Generative Paraphrasing & Humanization Engine",
            "humanization_data": results
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/subsystem5/verify-humanization")
async def verify_humanization_endpoint(payload: VerificationPayload):
    try:
        verification_data = verifier_engine.verify_humanized_output(
            original_text=payload.original_text,
            humanized_text=payload.humanized_text,
            new_ai_score=payload.new_ai_score,
            new_plagiarism_score=payload.new_plagiarism_score,
            previous_ai_score=payload.previous_ai_score,
            previous_plagiarism_score=payload.previous_plagiarism_score
        )
        return {
            "status": "success",
            "module": "Module 23: Semantic Fidelity & Interactive Re-Verification Engine",
            "verification_results": verification_data
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# =====================================================================
# SUBSYSTEM 6 ENDPOINTS (ORCHESTRATION & MLOPS)
# =====================================================================

@app.post("/api/v24/analyze-full-document")
async def analyze_full_document_endpoint(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()

        # 1. Parsing & Lexical
        parsed_doc = parser.parse(file_source=file_bytes, filename=file.filename)
        sanitized = sanitizer.sanitize_and_tokenize(parsed_doc["normalized_text"])
        gec_out = gec_engine.correct_grammar(sanitized["cleaned_text"])
        clean_text = gec_out["corrected_text"]
        lex_out = lex_engine.analyze_lexical(clean_text)
        chunk_out = chunker_engine.create_sliding_chunks(clean_text, max_tokens=512, overlap=50)

        subsystem1_data = {
            "filename": parsed_doc["filename"],
            "cleaned_text": clean_text,
            "lexical_analysis": lex_out,
            "sliding_window_chunks": chunk_out
        }

        # 2. Language & Stylometrics
        lang_detection = lang_router.detect_language(clean_text)
        lang_vector = lang_embedder.generate_weighted_multilingual_embedding(lang_detection["all_detected"])
        entropy_metrics = entropy_meter.compute_metrics(clean_text)
        syntax_metrics = syntax_extractor.extract_syntactic_features(clean_text)
        stylometric_vector = stylometer_aggregator.aggregate_features(entropy_metrics, syntax_metrics, lex_out)

        subsystem2_data = {
            "language_routing": lang_detection,
            "language_condition_vector": lang_vector,
            "perplexity_and_entropy": entropy_metrics,
            "syntactic_summary": syntax_metrics,
            "aggregated_stylometric_vector": stylometric_vector
        }

        # 3. Target Encoding & Sequence Branches
        target_encoding = target_encoder.encode_text(clean_text)
        target_vec = target_encoding["target_vector"]
        
        ann_matches = ann_engine.query_index(target_vec, top_k=3)
        highest_sim = ann_matches["highest_similarity"]

        bilstm_out = bilstm_branch.forward(target_encoding["sequence_hidden_states"])
        attn_out = attention_mechanism.forward(bilstm_out["hidden_states"])

        subsystem3_data = {
            "target_encoding_dim": target_encoding["embedding_dim"],
            "bilstm_sequence_flow_dim": bilstm_out["bilstm_output_dim"],
            "contextual_self_attention": attn_out
        }

        # 4. Multi-Modal Alignment & Joint Meta-Classifier
        fusion_input = alignment_module.forward(
            lang_vector=lang_vector.get("fused_embedding_vector", []),
            stylo_vector=stylometric_vector.get("unified_dense_vector", []),
            attn_vector=attn_out.get("attended_feature_vector", []),
            siamese_vector=[0.0] * 3072
        )
        meta_outputs = fusion_head.forward(fusion_input.get("multi_modal_fused_vector", []))
        plag_eval = plag_scoring_head.compute_score(meta_outputs.get("plagiarism_logits", []), max_cosine_similarity=highest_sim)
        ai_eval = ai_head.compute_score(
            meta_outputs.get("ai_logits", []),
            perplexity=entropy_metrics.get("perplexity", 0),
            mean_entropy=entropy_metrics.get("mean_entropy", 0)
        )

        subsystem4_data = {
            "ann_retrieval_summary": {"matches_found": ann_matches["match_count"], "max_similarity": highest_sim},
            "plagiarism_evaluation": plag_eval,
            "synthetic_ai_evaluation": ai_eval
        }

        # 5. Span Highlight Attribution
        attribution_out = attributor_module.attribute_spans(
            full_text=clean_text,
            ai_probability=ai_eval["ai_probability_percentage"],
            plagiarism_score=plag_eval["plagiarism_score_percentage"]
        )

        subsystem5_data = {
            "span_attribution": attribution_out
        }

        # 6. Master Compilation
        master_payload = orchestrator.compile_master_payload(
            subsystem1_data, subsystem2_data, subsystem3_data, subsystem4_data, subsystem5_data
        )

        return {
            "status": "success",
            "audit_results": master_payload
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v24/export-pdf-report")
async def export_pdf_report_endpoint(master_payload: Dict[str, Any]):
    try:
        pdf_bytes = orchestrator.generate_pdf_report(master_payload)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=Document_Integrity_Report.pdf"}
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v24/telemetry/user-feedback")
async def user_feedback_endpoint(payload: FeedbackPayload):
    try:
        res = mlops_engine.record_user_feedback(
            document_id=payload.document_id,
            predicted_ai_score=payload.predicted_ai_score,
            user_flagged_false_positive=payload.user_flagged_false_positive,
            user_notes=payload.user_notes
        )
        return {
            "status": "success",
            "module": "Module 25: MLOps Monitoring Engine",
            "feedback_data": res
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v24/telemetry/check-drift")
async def check_drift_endpoint(payload: DriftCheckPayload):
    try:
        drift_res = mlops_engine.track_feature_drift(payload.target_vector)
        return {
            "status": "success",
            "drift_analysis": drift_res
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)