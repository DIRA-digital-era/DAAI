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
