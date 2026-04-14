
import os
import sys
import time
import json
import sqlite3
import numpy as np
import faiss
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import services.embedding_image as ei
from services.embedding_image import _ensure_model_loaded, _preprocess, embed_image_from_bytes

# Configuration
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATASET_PATH = os.path.join(BASE_DIR, "PlantVillage-Dataset", "raw", "color")
INDEX_PATH = os.path.join(BASE_DIR, "agrichain.index")
DB_PATH = os.path.join(BASE_DIR, "agrichain.db")
BATCH_SIZE = 32
EMBEDDING_DIM = 1280

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS metadata (
                 id INTEGER PRIMARY KEY,
                 filename TEXT,
                 label TEXT,
                 vector_id INTEGER
                 )''')
    conn.commit()
    return conn

def build_index():
    print(f"Scanning dataset at {DATASET_PATH}...")
    if not os.path.exists(DATASET_PATH):
        print("Error: Dataset path not found.")
        return

    # Use ImageFolder for easy loading
    dataset = datasets.ImageFolder(root=DATASET_PATH, transform=_preprocess)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Found {len(dataset)} images belonging to {len(dataset.classes)} classes.")
    
    # Initialize FAISS
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    
    # Initialize DB
    conn = init_db()
    c = conn.cursor()
    
    # Load Model
    ei._ensure_model_loaded()
    model = ei._model.to("cpu") # Ensure CPU
    model.eval()

    vector_id_counter = 0
    buffer_vectors = []
    buffer_meta = []
    
    print("Starting batch ingestion...")
    start_time = time.time()
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(tqdm(dataloader)):
            # Generate Embeddings
            outputs = model(images)
            
            # Normalize for Cosine Similarity
            embeddings = outputs.numpy().astype('float32')
            faiss.normalize_L2(embeddings)
            
            # Store in Buffer
            index.add(embeddings)
            
            # Metadata
            batch_filenames = [dataset.samples[vector_id_counter + j][0] for j in range(len(images))]
            batch_labels = [dataset.classes[labels[j]] for j in range(len(images))]
            
            for j in range(len(images)):
                c.execute("INSERT INTO metadata (filename, label, vector_id) VALUES (?, ?, ?)",
                          (batch_filenames[j], batch_labels[j], vector_id_counter + j))
            
            vector_id_counter += len(images)
            
            if i % 100 == 0:
                conn.commit()

    conn.commit()
    conn.close()
    
    # Save Index
    faiss.write_index(index, INDEX_PATH)
    
    duration = time.time() - start_time
    print(f"\nIngestion Complete!")
    print(f"Processed {vector_id_counter} images in {duration:.2f} seconds.")
    print(f"Index saved to {INDEX_PATH}")
    print(f"Metadata saved to {DB_PATH}")

if __name__ == "__main__":
    # Check dependencies
    try:
        import faiss
    except ImportError:
        print("Please install faiss-cpu: pip install faiss-cpu")
        sys.exit(1)
        
    build_index()
