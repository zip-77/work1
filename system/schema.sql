-- 基于频域感知的 AI 生成图像检测与溯源系统
-- MySQL 8.0 / utf8mb4

CREATE DATABASE IF NOT EXISTS ai_image_forensics
  DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE ai_image_forensics;

CREATE TABLE sys_user (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  username VARCHAR(64) NOT NULL UNIQUE,
  password_hash VARCHAR(255) NOT NULL,
  nickname VARCHAR(64),
  email VARCHAR(128),
  status TINYINT NOT NULL DEFAULT 1,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE sys_role (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  role_code VARCHAR(32) NOT NULL UNIQUE,
  role_name VARCHAR(64) NOT NULL
) ENGINE=InnoDB;

CREATE TABLE sys_menu (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  parent_id BIGINT NOT NULL DEFAULT 0,
  menu_name VARCHAR(64) NOT NULL,
  path VARCHAR(128),
  perm_code VARCHAR(64),
  sort_order INT NOT NULL DEFAULT 0
) ENGINE=InnoDB;

CREATE TABLE sys_user_role (
  user_id BIGINT NOT NULL,
  role_id BIGINT NOT NULL,
  PRIMARY KEY (user_id, role_id)
) ENGINE=InnoDB;

CREATE TABLE sys_role_menu (
  role_id BIGINT NOT NULL,
  menu_id BIGINT NOT NULL,
  PRIMARY KEY (role_id, menu_id)
) ENGINE=InnoDB;

CREATE TABLE generator_dict (
  code VARCHAR(32) PRIMARY KEY,
  name VARCHAR(64) NOT NULL,
  family VARCHAR(32),
  is_known TINYINT NOT NULL DEFAULT 1,
  sort_order INT NOT NULL DEFAULT 0
) ENGINE=InnoDB;

CREATE TABLE detection_record (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  user_id BIGINT NOT NULL,
  image_name VARCHAR(255) NOT NULL,
  image_path VARCHAR(512) NOT NULL,
  gradcam_path VARCHAR(512),
  spectrum_path VARCHAR(512),
  is_fake TINYINT NOT NULL,
  predicted VARCHAR(32) NOT NULL,
  confidence DECIMAL(6,5) NOT NULL,
  real_probability DECIMAL(6,5) NOT NULL,
  prob_json JSON NOT NULL,
  explanation_target VARCHAR(16) DEFAULT 'freq',
  branch_weights JSON,
  model_version VARCHAR(64) NOT NULL,
  infer_ms INT,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_user_time (user_id, created_at),
  KEY idx_predicted (predicted),
  KEY idx_is_fake (is_fake)
) ENGINE=InnoDB;

CREATE TABLE detection_task (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  user_id BIGINT NOT NULL,
  status VARCHAR(16) NOT NULL DEFAULT 'PENDING',
  total INT NOT NULL DEFAULT 0,
  finished INT NOT NULL DEFAULT 0,
  error_msg VARCHAR(500),
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  finished_at DATETIME,
  KEY idx_user_status (user_id, status)
) ENGINE=InnoDB;

CREATE TABLE detection_task_item (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  task_id BIGINT NOT NULL,
  image_name VARCHAR(255) NOT NULL,
  image_path VARCHAR(512) NOT NULL,
  status VARCHAR(16) NOT NULL DEFAULT 'PENDING',
  record_id BIGINT,
  error_msg VARCHAR(500),
  KEY idx_task (task_id)
) ENGINE=InnoDB;

CREATE TABLE model_metric (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  model_version VARCHAR(64) NOT NULL,
  accuracy DECIMAL(6,5),
  macro_f1 DECIMAL(6,5),
  auc DECIMAL(6,5),
  robust_mean_acc DECIMAL(6,5),
  oscr DECIMAL(6,5),
  note VARCHAR(500),
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  UNIQUE KEY uk_model_version (model_version)
) ENGINE=InnoDB;

INSERT INTO sys_role(role_code, role_name) VALUES ('ADMIN', '管理员'), ('USER', '普通用户');
INSERT INTO generator_dict(code, name, family, is_known, sort_order) VALUES
  ('real', '真实图像', 'real', 1, 0),
  ('dalle', 'DALL-E', 'diffusion', 1, 1),
  ('sd21', 'Stable Diffusion 2.1', 'diffusion', 1, 2),
  ('sd3', 'Stable Diffusion 3', 'diffusion', 1, 3),
  ('sd35', 'Stable Diffusion 3.5', 'diffusion', 1, 4),
  ('sdxl', 'Stable Diffusion XL', 'diffusion', 1, 5),
  ('unknown', '未知生成器', 'unknown', 0, 9);
