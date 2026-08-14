from typing import Dict, Any, List, Optional, Tuple
import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

class ANNRetrievalEngine:
    def __init__(self, embedding_dim: int = 768, index_type: str = "HNSW"):
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.doc_id_map: Dict[int, Dict[str, Any]] = {}
        self.vectors_db: List[np.ndarray] = []
        
        if FAISS_AVAILABLE:
            if index_type == "HNSW":
                self.index = faiss.IndexHNSWFlat(embedding_dim, 32, faiss.METRIC_INNER_PRODUCT)
            else:
                self.index = faiss.IndexFlatIP(embedding_dim)
        else:
            self.index = None

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec, axis=-1, keepdims=True)
        norm = np.where(norm == 0, 1e-9, norm)
        return vec / norm

    def add_documents(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:

        if not documents:
            return {"added_count": 0, "total_indexed": len(self.doc_id_map)}

        vectors = []
        start_idx = len(self.doc_id_map)

        for i, doc in enumerate(documents):
            idx = start_idx + i
            vec = np.array(doc["embedding_vector"], dtype=np.float32)
            vectors.append(vec)
            
            self.doc_id_map[idx] = {
                "doc_id": doc.get("doc_id", f"doc_{idx}"),
                "text": doc.get("text", "")[:300],  # Cache text excerpt
                "metadata": doc.get("metadata", {})
            }

        vec_matrix = np.vstack(vectors)
        vec_matrix_norm = self._normalize(vec_matrix)

        if FAISS_AVAILABLE and self.index is not None:
            self.index.add(vec_matrix_norm)
        else:
            for v in vec_matrix_norm:
                self.vectors_db.append(v)

        return {
            "added_count": len(documents),
            "total_indexed": len(self.doc_id_map),
            "engine": "FAISS-HNSW" if FAISS_AVAILABLE else "NumPy-Fallback"
        }

    def query_index(self, target_vector: List[float], top_k: int = 5) -> Dict[str, Any]:
        if not self.doc_id_map:
            return {"top_k": top_k, "match_count": 0, "matches": []}

        query_vec = np.array([target_vector], dtype=np.float32)
        query_vec_norm = self._normalize(query_vec)

        matches = []

        if FAISS_AVAILABLE and self.index is not None:
            scores, indices = self.index.search(query_vec_norm, min(top_k, len(self.doc_id_map)))
            
            for score, idx in zip(scores[0], indices[0]):
                if idx in self.doc_id_map and idx != -1:
                    doc_data = self.doc_id_map[idx]
                    matches.append({
                        "doc_id": doc_data["doc_id"],
                        "cosine_similarity": round(float(score), 4),
                        "text_excerpt": doc_data["text"],
                        "metadata": doc_data["metadata"]
                    })
        else:
            db_matrix = np.vstack(self.vectors_db)
            similarities = np.dot(db_matrix, query_vec_norm.T).squeeze(-1)
            top_indices = np.argsort(similarities)[::-1][:top_k]

            for idx in top_indices:
                doc_data = self.doc_id_map[idx]
                matches.append({
                    "doc_id": doc_data["doc_id"],
                    "cosine_similarity": round(float(similarities[idx]), 4),
                    "text_excerpt": doc_data["text"],
                    "metadata": doc_data["metadata"]
                })

        return {
            "top_k": top_k,
            "match_count": len(matches),
            "highest_similarity": matches[0]["cosine_similarity"] if matches else 0.0,
            "matches": matches
        }


if __name__ == "__main__":
    ann_engine = ANNRetrievalEngine(embedding_dim=768, index_type="HNSW")

    # Generate synthetic database of 1,000 reference document embeddings
    np.random.seed(42)
    mock_db_docs = []
    for i in range(1000):
        mock_vec = np.random.randn(768).astype(np.float32)
        mock_db_docs.append({
            "doc_id": f"REF_PAPER_{1000 + i}",
            "text": f"This reference paper covers transformer neural architectures and sequence detection #{i}.",
            "embedding_vector": mock_vec.tolist()
        })

    print("Populating ANN Vector Index with 1,000 Reference Documents...")
    indexing_res = ann_engine.add_documents(mock_db_docs)
    print(f"Index Built: {indexing_res}")

    target_sample_vec = (np.array(mock_db_docs[42]["embedding_vector"]) + np.random.randn(768) * 0.1).tolist()

    print("\nExecuting Rapid ANN Similarity Query...")
    query_res = ann_engine.query_index(target_sample_vec, top_k=3)

    print(f"\n--- Highest Similarity Score: {query_res['highest_similarity']} ---")
    print("--- Top 3 Retrieved Matches ---")
    for match in query_res["matches"]:
        print(f"Doc ID: {match['doc_id']} | Cosine Similarity: {match['cosine_similarity']}")
        print(f"Excerpt: \"{match['text_excerpt']}\"\n")