# Agrichain AI System - Full Documentation

This file contains the complete documentation for the Agrichain AI System.

---

# 1. Project Overview (README)

## Agrichain AI System 🌾🤖

**Advanced Crop Inspection & Sensor Fusion Platform**

![Agrichain AI Banner](https://via.placeholder.com/1200x300?text=Agrichain+AI+System)

Agrichain AI is a production-grade Agricultural Intelligence system designed to help farmers detect crop diseases early through **Computer Vision**, **IoT Sensor Fusion**, and **Generative AI** reasoning.

### 🚀 Key Features

*   **Multimodal AI**: Combines image analysis (`EfficientNet-B1`) with environmental sensor data (Temp, Humidity, Soil pH).
*   **RAG Pipeline**: Retrieves similar historical disease cases from a vector database of 57k+ images (PlantVillage).
*   **Real-time Reasoning**: Uses `Flan-T5-Small` to generate explainable diagnoses and actionable advice.
*   **IoT Simulation**: Includes a full sensor data generator for realistic testing.
*   **Edge Optimized**: Designed to run on CPU with models < 400MB.
*   **Progressive Streaming**: WebSocket API provides real-time feedback on the analysis process.

### 🏗️ System Architecture

The system follows a microservices-ready architecture:

1.  **Mobile App**: Captures images & views alerts.
2.  **API Gateway**: FastAPI backend handling Uploads, Auth, and WebSockets.
3.  **AI Engine**:
    *   **Embedder**: EfficientNet-B1 (1280 dim).
    *   **Vector DB**: FAISS (for fast similarity search).
    *   **LLM**: Google Flan-T5-Small (Instruction tuned).
4.  **Data Layer**: PostgreSQL (Metadata), Redis (Cache), TimescaleDB (Sensor Logs).

### 🛠️ Installation & Setup

#### Prerequisites
*   Python 3.10+
*   PostgreSQL (Optional for MVP, defaults to SQLite)
*   Redis (Optional)

#### 1. Clone the Repository
```bash
git clone https://github.com/DIRA-digital-era/DAAI.git
cd DAAI
```

#### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 3. Initialize Database & Vector Index
To ingest the PlantVillage dataset and build the FAISS index:
```bash
python scripts/ingest_data.py
```

#### 4. Run the API Server
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

---

# 2. System Architecture

## Agrichain AI System Architecture

This document outlines the high-level architecture of the Agrichain AI system, detailing how IoT sensors, mobile applications, and the AI backend interact to provide disease detection and crop management insights.

### System Overview

The Agrichain AI system is designed as a distributed IoT-AI ecosystem. It collects data from field sensors and mobile devices, processes it in the cloud using advanced ML models, and delivers actionable insights back to farmers.

### High-Level Architecture Diagram

```mermaid
graph TD
    subgraph Field_Level ["Field Level (Edge)"]
        IoT[IoT Sensors] -->|MQTT/CoAP| EdgeGW[Edge Gateway]
        MobileWithCam[Mobile App (Camera)] -->|HTTP/REST| CloudAPI
        Human[Farmer Input] -->|App Interface| MobileWithCam
    end

    subgraph Cloud_Backend ["Cloud Backend (Processing)"]
        EdgeGW -->|Stream| Ingestion[Data Ingestion Service]
        Ingestion -->|Writes| TSDB[(Time-Series DB)]
        
        CloudAPI[API Gateway (FastAPI)] -->|Auth & Routing| Services
        
        subgraph Services ["Core Services"]
            Auth[Auth Service]
            Upload[Image Upload]
            Inspect[Inspection Engine]
            Streamserv[Stream Processor]
        end
        
        Inspect -->|Queries| VectorDB[(Vector DB / RAG)]
        Inspect -->|Queries| TSDB
        Inspect -->|Inference| AI_Models[AI Models]
    end

    subgraph AI_Core ["AI Intelligence"]
        AI_Models -->|Image Feats| EffNet[EfficientNet-B1]
        AI_Models -->|Reasoning| FlanT5[Flan-T5 (LLM)]
        AI_Models -->|Ranking| Reranker[Cross-Encoder]
    end

    subgraph Mobile_App ["Mobile Application"]
        MobileWithCam -->|View Results| CloudAPI
        MobileWithCam -->|Receive Alerts| PushNotif[Push Notifications]
    end
```

### Data Flow

1.  **Data Collection**:
    *   **IoT Sensors**: Continuously monitor environmental conditions (Temperature, Humidity, Soil Moisture, pH, Light, Gas).
    *   **Mobile App**: Captures crop images and collects farmer observations (symptoms, crop type).

2.  **Data Ingestion**:
    *   Sensor data is streamed to the backend and stored in a time-series database.
    *   Images are uploaded via REST API, processed, and stored in object storage (or local file system for MVP), with metadata in a relational DB.

3.  **Processing & Inference**:
    *   **Image Analysis**: The uploaded image is passed through `EfficientNet-B1` to generate a vector embedding.
    *   **RAG Lookup**: This embedding queries the Vector DB to find similar past disease cases.
    *   **Context Retrieval**: The system fetches recent sensor readings for the specific crop/location from the Time-Series DB.
    *   **Reasoning**: A Large Language Model (`Flan-T5`) receives a prompt containing:
        *   The new observation (metadata).
        *   Retrieved similar cases (for few-shot learning/context).
        *   **Recent Sensor Data** (Contextual clues like "High Humidity").
    *   **Output**: The LLM generates a JSON response with health status, diagnosis, and recommended actions.

4.  **Insight Delivery**:
    *   The analyzed result is sent back to the mobile app.
    *   If critical thresholds (e.g., high probability of blight + high humidity) are met, alerts are pushed to the user.

---

# 3. AI Pipeline Design

## Agrichain AI Pipeline

This document details the Machine Learning pipeline used in the Agrichain AI system, from data ingestion to final inference.

### Pipeline Architecture

The pipeline follows a **Retrieval-Augmented Generation (RAG)** approach, enhanced with multi-modal data fusion (Image + Sensor Data).

### 1. Data Ingestion & Preprocessing

#### A. Image Data
*   **Input**: Raw image bytes (JPEG/PNG) from mobile app.
*   **Preprocessing (`services/embedding_image.py`)**:
    *   Resize to `240x240`.
    *   Normalize using ImageNet means/stds: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
    *   Convert to Tensor.

#### B. Sensor Data
*   **Input**: JSON stream from IoT devices.
*   **Data Points**: Temperature, Humidity, Soil Moisture, pH, Light, Gas.
*   **Preprocessing (`services/sensor_processing.py`)**:
    *   **Windowing**: Fetch last `N` readings (e.g., last 24 hours).
    *   **Aggregation**: Compute `avg`, `min`, `max` for the window to detect trends (e.g., "rising humidity").
    *   **Normalization**: (Optional) Scale values to 0-1 range for specific model heads, though raw values are often used for LLM context prompts.

### 2. Embedding & Retrieval

*   **Model**: `EfficientNet-B1` (Pretrained on ImageNet).
*   **Process**:
    1.  Forward pass image through EfficientNet.
    2.  Extract output from the penultimate layer (before classifier).
    3.  L2-Normalize the vector to create a 1280-dimensional embedding.
*   **Storage**: Vector Database (using `pgvector` or in-memory FAISS-like store for MVP).
*   **Retrieval**:
    *   Query the database with the new image embedding.
    *   Retrieve top `K=10` visually similar past cases (healthy and diseased).

### 3. Reranking

*   **Objective**: Filter retrieved cases to find the most *semantically* relevant ones, effectively removing visual false positives.
*   **Method**: A Cross-Encoder model (or specific heuristic scorer) compares the query image metadata (symptoms, crop type) with candidate metadata.
*   **Output**: Top `3` high-confidence candidates.

### 4. Data Fusion & Prompt Engineering

This is the core "Intelligence" step where multimodal data is combined.

*   **Inputs**:
    *   `New Observation`: Metadata (Crop, Location, Symptoms).
    *   `Visual Context`: Top 3 retrieved similar cases (names, diagnosis).
    *   `Environmental Context`: Aggregated sensor data (e.g., "Avg Temp: 28°C, Humidity: 85%").
*   **Prompt Construction**:
    A structured textual prompt is built for the LLM:
    ```text
    Analyze the crop health based on:
    1. Observation: Tomato plant, yellowing leaves.
    2. Environment: High humidity (85%), moderate temp (28C).
    3. Similar Cases: 2 previous cases of "Early Blight" found with similar visual patterns.

    Reason step-by-step and provide a diagnosis.
    ```

### 5. Inference (Generative AI)

*   **Model**: `Flan-T5-Base` (Text-to-Text).
*   **Task**: Conditional Generation.
*   **Input**: The fused prompt.
*   **Output**: A structured JSON string containing:
    *   `health_status`: (healthy/suspect/unhealthy)
    *   `likely_issue`: (Disease name or null)
    *   `confidence`: (0.0 - 1.0)
    *   `recommended_actions`: (List of strings)
    *   `reasoning`: (Explanation of the decision)

### 6. Post-Processing

*   **Validation**: Ensure output is valid JSON.
*   **Fallback**: If LLM generation fails or confidence is low, fall back to a weighted vote based solely on the retrieved candidates.

---

# 4. Vector Database Strategy

## Vector Database Strategy: Agrichain AI

### Overview
To handle the 57k+ image dataset (`PlantVillage`) and support real-time retrieval of similar disease cases, we need a high-performance vector search engine. 

Given the constraints (CPU friendly, production-grade but cost-effective), we will use **FAISS (Facebook AI Similarity Search)** in "Flat" or "IVF" mode, wrapped in a Python service.

### 1. Embedding Model
*   **Model**: `EfficientNet-B1` (headless).
*   **Dimension**: `1280` floats.
*   **Normalization**: L2 Normalization (Required for Cosine Similarity via Inner Product).

### 2. Vector Database Choice: FAISS
We choose FAISS over ChromaDB/Pinecone for this iteration because:
*   **Speed**: Extemely fast CPU search.
*   **Memory**: 57k vectors * 1280 dims * 4 bytes ≈ 291 MB. This fits easily in RAM.
*   **Simplicity**: No external service dependency required for the MVP/Edge deployment.

### 3. Indexing Strategy
*   **Index Type**: `IndexFlatIP` (Exact search via Inner Product) for maximum accuracy.
    *   Since N=57k is relatively small, exact search is feasible (<10ms).
    *   If N scales > 1M, we switch to `IndexIVFFlat` (Inverted File Index).
*   **ID Mapping**:
    *   FAISS uses integer IDs (`0` to `N-1`).
    *   We maintain a mapping: `FAISS_ID <-> UUID` in MySQL (`vector_embeddings` table) or a local SQLite/Pickle map for speed.

### 4. Storage & Persistence
*   **File**: `agrichain_index.faiss`
*   **Metadata**: stored in MySQL (`inspections` table) or `metadata.json` sidecar.

### 5. Ingestion Workflow (Batch)
1.  **Scan** `PlantVillage` directories.
2.  **Load** images in batches (e.g., 32).
3.  **Infer** embeddings using `EfficientNet-B1`.
4.  **Normalize** vectors.
5.  **Add** to FAISS index.
6.  **Save** index to disk.
7.  **Log** metadata (filename -> vector_id) to DB.

### 6. Query Workflow (Real-time)
1.  **Receive** new image.
2.  **Generate** embedding.
3.  **Search** FAISS index for Top-K (`K=10`).
4.  **Retrieve** metadata for result indices.
5.  **Return** candidates to RAG pipeline.

### 7. Scaling Path
*   **Phase 1 (Current)**: Local FAISS `IndexFlatIP`.
*   **Phase 2 (>1M Images)**: `IndexIVFPQ` (Product Quantization) to reduce memory.
*   **Phase 3 (Cloud Native)**: Migrate to `pgvector` (PostgreSQL) for integrated relation+vector search.

---

# 5. Database Schema

```sql
-- Agrichain AI Database Schema
-- Database: agrichain_db
-- Version: 1.0.0

SET FOREIGN_KEY_CHECKS = 0;

-- -----------------------------------------------------
-- Table: users
-- -----------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id CHAR(36) PRIMARY KEY, -- UUID
    email VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    full_name VARCHAR(255),
    role ENUM('farmer', 'agronomist', 'admin') DEFAULT 'farmer',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_email (email)
);

-- -----------------------------------------------------
-- Table: farms
-- -----------------------------------------------------
CREATE TABLE IF NOT EXISTS farms (
    id CHAR(36) PRIMARY KEY,
    user_id CHAR(36) NOT NULL,
    name VARCHAR(255),
    location_lat DECIMAL(10, 8),
    location_lon DECIMAL(11, 8),
    region VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- -----------------------------------------------------
-- Table: crops
-- -----------------------------------------------------
CREATE TABLE IF NOT EXISTS crops (
    id CHAR(36) PRIMARY KEY,
    farm_id CHAR(36) NOT NULL,
    crop_type VARCHAR(100) NOT NULL, -- e.g., 'Tomato', 'Corn'
    variety VARCHAR(100),
    planting_date DATE,
    expected_harvest_date DATE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (farm_id) REFERENCES farms(id) ON DELETE CASCADE
);

-- -----------------------------------------------------
-- Table: diseases (Knowledge Base)
-- -----------------------------------------------------
CREATE TABLE IF NOT EXISTS known_diseases (
    id CHAR(36) PRIMARY KEY,
    common_name VARCHAR(255) NOT NULL,
    scientific_name VARCHAR(255),
    symptoms TEXT,
    treatment_plan TEXT,
    prevention_plan TEXT,
    severity_level ENUM('low', 'medium', 'high', 'critical'),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- -----------------------------------------------------
-- Table: inspections
-- -----------------------------------------------------
CREATE TABLE IF NOT EXISTS inspections (
    id CHAR(36) PRIMARY KEY,
    user_id CHAR(36) NOT NULL,
    crop_id CHAR(36),
    image_url VARCHAR(512) NOT NULL,
    image_hash VARCHAR(64), -- SHA256 for duplicate detection
    
    -- AI Analysis Results
    detected_disease_id CHAR(36),
    confidence_score FLOAT,
    health_status ENUM('healthy', 'suspect', 'unhealthy'),
    
    -- Diagnosis Details (JSON for flexibility)
    ai_raw_response JSON,
    
    -- Review Status
    admin_review_status ENUM('pending', 'verified', 'corrected', 'rejected') DEFAULT 'pending',
    corrected_disease_id CHAR(36),
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    FOREIGN KEY (user_id) REFERENCES users(id),
    FOREIGN KEY (crop_id) REFERENCES crops(id) ON DELETE SET NULL,
    FOREIGN KEY (detected_disease_id) REFERENCES known_diseases(id),
    FOREIGN KEY (corrected_disease_id) REFERENCES known_diseases(id)
);

-- -----------------------------------------------------
-- Table: sensor_logs (Time-Series Data)
-- Ideally suited for TimescaleDB, but modeled here for MySQL
-- -----------------------------------------------------
CREATE TABLE IF NOT EXISTS sensor_logs (
    id CHAR(36) PRIMARY KEY,
    device_id VARCHAR(100) NOT NULL,
    farm_id CHAR(36),
    recorded_at TIMESTAMP NOT NULL,
    
    -- Sensor Readings
    temperature FLOAT,
    humidity FLOAT,
    soil_moisture FLOAT,
    soil_ph FLOAT,
    light_intensity FLOAT,
    co2_level FLOAT,
    
    FOREIGN KEY (farm_id) REFERENCES farms(id) ON DELETE SET NULL,
    INDEX idx_device_time (device_id, recorded_at)
);

-- -----------------------------------------------------
-- Table: vector_store_metadata (Reference to FAISS/Vector DB)
-- -----------------------------------------------------
CREATE TABLE IF NOT EXISTS vector_embeddings (
    inspection_id CHAR(36) PRIMARY KEY,
    vector_id BIGINT NOT NULL, -- Index in FAISS
    model_version VARCHAR(50), 
    FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE
);

SET FOREIGN_KEY_CHECKS = 1;
```

---

# 6. API Blueprint

## Agrichain AI API Blueprint

### Base URL
`https://api.agrichain.com/v1`

### Authentication (`/auth`)
*   **POST** `/auth/register`
    *   Input: `{ "email": "...", "password": "...", "role": "farmer" }`
    *   Output: `{ "token": "jwt...", "user_id": "uuid" }`
*   **POST** `/auth/login`
    *   Input: `{ "email": "...", "password": "..." }`
    *   Output: `{ "token": "jwt..." }`

### Inspections (`/inspections`)
*   **POST** `/inspections/upload`
    *   **Multipart/Form-Data**: `file` (Image), `metadata` (JSON String)
    *   Output: `{ "image_id": "uuid", "upload_url": "s3://..." }`
*   **GET** `/inspections`
    *   Query: `page=1`, `limit=20`
    *   Output: List of past inspections.
*   **GET** `/inspections/{id}`
    *   Output: Full details of a specific inspection (including sensor logs at that time).

### Sensor Data (`/sensors`)
*   **POST** `/sensors/ingest`
    *   Input: `{ "device_id": "...", "readings": { "temp": 25.5, ... } }`
    *   Output: `{ "status": "ok" }`
*   **GET** `/sensors/stream?device_id=...`
    *   **SSE (Server-Sent Events)** endpoint for live graph updates on the mobile dashboard.

### Real-time Inference (`/stream`)
#### WebSocket `/stream/ws/inspect`

**Protocol Flow:**

1.  **Client Connects**: `ws://api.agrichain.com/v1/stream/ws/inspect?token=jwt...`
2.  **Client Sends**:
    ```json
    {
      "action": "inspect",
      "image_id": "uuid-of-uploaded-image" 
      // OR
      "image_base64": "raw-bytes..." 
    }
    ```
3.  **Server Streams Events**:
    *   `{"status": "processing", "step": "preprocessing", "message": "Resizing and normalizing image..."}`
    *   `{"status": "processing", "step": "embedding", "message": "Generating vector embedding..."}`
    *   `{"status": "processing", "step": "retrieving", "message": "Searching 57k database for matches..."}`
    *   `{"status": "processing", "step": "analyzing", "message": "Fusing sensor data and reasoning..."}`
    *   `{"status": "streaming", "chunk": "The plant appears to be suffering from..."}` (Token-by-token LLM output)
    *   `{"status": "complete", "result": { ... final json ... }}`

### Mobile Implementation Guide
*   **Language**: Flutter / React Native
*   **State Management**: Use a state machine (Idle -> Uploading -> Connecting WS -> Receiving Stream -> Done).
*   **Offline Mode**: Queue sensor data locally (SQLite) and sync when online using `/sensors/ingest/batch`.

---

# 7. Optimization Strategy

## Agrichain AI Optimization Strategy

### Constraints
*   **Model Size**: < 400MB
*   **Hardware**: CPU Inference (Edge/Cloud)
*   **Requirement**: Real-time Streaming

### 1. Model Selection

#### Vision Encoder: `EfficientNet-B1`
*   **Size**: ~30 MB (Weights)
*   **Performance**: State-of-the-art accuracy/compuataion ratio.
*   **Embedding Dim**: 1280
*   **Why**: Fits easily in memory, fast on CPU (approx 30-50ms per image).

#### Language Model: `google/flan-t5-small`
*   **Size**: ~300 MB (FP32)
*   **Type**: Sequence-to-Sequence (Encoder-Decoder)
*   **Why**: 
    *   Strictly meets the <400MB limit.
    *   "Instruction Tuned" (Flan) means it follows the JSON formatting prompts much better than raw T5 or GPT-2 of similar size.
    *   Inference speed on CPU is acceptable (<200ms per token).

### 2. Quantization & Acceleration

#### Dynamic Quantization (PyTorch)
For `Flan-T5-Small`, we apply dynamic quantization to reduce memory and increase speed on CPU.

```python
import torch
from transformers import AutoModelForSeq2SeqLM

model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
# Size reduction: ~300MB -> ~100MB
# Speedup: ~1.5x - 2x on compatible CPUs
```

#### ONNX Runtime
To further optimize, we can export both models to ONNX.
*   **Graph Optimizations**: Fusion of layers (Conv+BN+Relu).
*   **Execution**: Multi-threaded execution via ONNX Runtime.

### 3. Caching & Vector Search
*   **FAISS Index**: `IndexFlatIP` is O(N) but for N=57k, it takes < 5ms.
*   **Response Caching**:
    *   Compute SHA256 of image.
    *   Check Redis/InMemory Cache.
    *   If hit, return previous diagnosis immediately (0ms latency).

### 4. Latency Budget (Target)
| Step | Time (CPU) |
| :--- | :--- |
| Preprocessing | 10ms |
| Image Embedding | 50ms |
| Retrieval (FAISS) | 5ms |
| Reranking | 20ms |
| LLM Generation | 50ms (First Token) + 30ms/token |
| **Total to First Token** | **~135ms** |

This meets the "Real-time" requirement for a responsive UI.
