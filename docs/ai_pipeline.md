# Agrichain AI Pipeline

This document details the Machine Learning pipeline used in the Agrichain AI system, from data ingestion to final inference.

## Pipeline Architecture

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
