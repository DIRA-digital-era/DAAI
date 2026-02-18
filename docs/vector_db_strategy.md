# Vector Database Strategy: Agrichain AI

## Overview
To handle the 57k+ image dataset (`PlantVillage`) and support real-time retrieval of similar disease cases, we need a high-performance vector search engine. 

Given the constraints (CPU friendly, production-grade but cost-effective), we will use **FAISS (Facebook AI Similarity Search)** in "Flat" or "IVF" mode, wrapped in a Python service.

## 1. Embedding Model
*   **Model**: `EfficientNet-B1` (headless).
*   **Dimension**: `1280` floats.
*   **Normalization**: L2 Normalization (Required for Cosine Similarity via Inner Product).

## 2. Vector Database Choice: FAISS
We choose FAISS over ChromaDB/Pinecone for this iteration because:
*   **Speed**: Extemely fast CPU search.
*   **Memory**: 57k vectors * 1280 dims * 4 bytes ≈ 291 MB. This fits easily in RAM.
*   **Simplicity**: No external service dependency required for the MVP/Edge deployment.

## 3. Indexing Strategy
*   **Index Type**: `IndexFlatIP` (Exact search via Inner Product) for maximum accuracy.
    *   Since N=57k is relatively small, exact search is feasible (<10ms).
    *   If N scales > 1M, we switch to `IndexIVFFlat` (Inverted File Index).
*   **ID Mapping**:
    *   FAISS uses integer IDs (`0` to `N-1`).
    *   We maintain a mapping: `FAISS_ID <-> UUID` in MySQL (`vector_embeddings` table) or a local SQLite/Pickle map for speed.

## 4. Storage & Persistence
*   **File**: `agrichain_index.faiss`
*   **Metadata**: stored in MySQL (`inspections` table) or `metadata.json` sidecar.

## 5. Ingestion Workflow (Batch)
1.  **Scan** `PlantVillage` directories.
2.  **Load** images in batches (e.g., 32).
3.  **Infer** embeddings using `EfficientNet-B1`.
4.  **Normalize** vectors.
5.  **Add** to FAISS index.
6.  **Save** index to disk.
7.  **Log** metadata (filename -> vector_id) to DB.

## 6. Query Workflow (Real-time)
1.  **Receive** new image.
2.  **Generate** embedding.
3.  **Search** FAISS index for Top-K (`K=10`).
4.  **Retrieve** metadata for result indices.
5.  **Return** candidates to RAG pipeline.

## 7. Scaling Path
*   **Phase 1 (Current)**: Local FAISS `IndexFlatIP`.
*   **Phase 2 (>1M Images)**: `IndexIVFPQ` (Product Quantization) to reduce memory.
*   **Phase 3 (Cloud Native)**: Migrate to `pgvector` (PostgreSQL) for integrated relation+vector search.

## Python Implementation Snippet
```python
import faiss
import numpy as np

dimension = 1280
index = faiss.IndexFlatIP(dimension)

# Add vectors
# vectors = np.array([...], dtype='float32') # Shape (N, 1280)
# faiss.normalize_L2(vectors)
# index.add(vectors)

# Search
# D, I = index.search(query_vector, k=5)
```
