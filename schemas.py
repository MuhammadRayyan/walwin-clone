"""
Configuration management using environment variables.
Loads settings from .env file.
"""

import os
from dotenv import load_dotenv

# Load .env file from project root
load_dotenv()


class Settings:
    """Application settings loaded from environment variables."""
    
    # Application
    APP_NAME: str = os.getenv("APP_NAME", "WALWIN")
    APP_VERSION: str = os.getenv("APP_VERSION", "1.0.0")
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
    
    # Model
    MODEL_ALPHA: float = float(os.getenv("MODEL_ALPHA", "0.3"))
    MODEL_MAX_FEATURES: int = int(os.getenv("MODEL_MAX_FEATURES", "1000"))
    DEFAULT_K: int = int(os.getenv("DEFAULT_K", "5"))
    
    # Dataset
    DATASET_PATH: str = os.getenv("DATASET_PATH", "dataset/daad_scholarships_extracted_test.csv")
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


# Single instance to import everywhere
settings = Settings()