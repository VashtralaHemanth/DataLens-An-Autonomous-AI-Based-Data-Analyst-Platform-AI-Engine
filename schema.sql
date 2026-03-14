-- ============================================================
--  Autonomous Data Analyst Platform — MySQL Schema
--  Run this script to bootstrap the database.
-- ============================================================

CREATE DATABASE IF NOT EXISTS data_analyst_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE data_analyst_db;

-- ── users ─────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    id            BIGINT       NOT NULL AUTO_INCREMENT,
    name          VARCHAR(120) NOT NULL,
    email         VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role          ENUM('USER','ADMIN') NOT NULL DEFAULT 'USER',
    created_at    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (id),
    INDEX idx_users_email (email)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── datasets ──────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS datasets (
    id                BIGINT        NOT NULL AUTO_INCREMENT,
    user_id           BIGINT        NOT NULL,
    filename          VARCHAR(255)  NOT NULL,
    original_filename VARCHAR(255),
    file_path         TEXT,
    file_size         BIGINT,
    content_type      VARCHAR(100),
    row_count         BIGINT,
    column_count      INT,
    status            ENUM('PENDING','ANALYZING','COMPLETED','FAILED') NOT NULL DEFAULT 'PENDING',
    upload_date       DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (id),
    INDEX idx_datasets_user  (user_id),
    INDEX idx_datasets_status (status),
    CONSTRAINT fk_datasets_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── analysis_results ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS analysis_results (
    id                   BIGINT NOT NULL AUTO_INCREMENT,
    dataset_id           BIGINT NOT NULL UNIQUE,
    summary_json         LONGTEXT,
    charts_json          LONGTEXT,
    insights_text        LONGTEXT,
    status               ENUM('PENDING','RUNNING','COMPLETED','FAILED') NOT NULL DEFAULT 'PENDING',
    analysis_duration_ms BIGINT,
    error_message        TEXT,
    created_at           DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (id),
    INDEX idx_analysis_dataset (dataset_id),
    CONSTRAINT fk_analysis_dataset FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── seed: default admin user (password: admin123) ─────────────────────────────
-- BCrypt hash of "admin123"
INSERT IGNORE INTO users (name, email, password_hash, role)
VALUES (
    'Admin',
    'admin@datalens.io',
    '$2a$10$92IXUNpkjO0rOQ5byMi.Ye4oKoEa3Ro9llC/.og/at2.uheWG/igi',
    'ADMIN'
);
