"""
FastAPI application entry point.
Initializes the app, loads the model, and includes routes.
"""

import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from src.api.config import settings
from src.api.logger import logger
from src.api.routes import router, set_recommender
from src.models.tfidf_recommender_v2 import TFIDFRecommender
from src.scripts.scholarship_tagger_v2 import ScholarshipTagger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup/shutdown events.
    - Startup: Load data and initialize recommender
    - Shutdown: Cleanup resources
    """
    # ==================== STARTUP ====================
    logger.info("=" * 50)
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info("=" * 50)
    
    try:
        # Load dataset
        logger.info(f"Loading dataset from {settings.DATASET_PATH}")
        df = pd.read_csv(settings.DATASET_PATH)
        logger.info(f"Loaded {len(df)} scholarships")
        
        # Tag scholarships
        logger.info("Running NLP tagging...")
        tagger = ScholarshipTagger()
        df_tagged = tagger.tag_all_scholarships(df)
        logger.info("Tagging complete")
        
        # Initialize recommender
        logger.info("Initializing TF-IDF + BERT recommender...")
        recommender = TFIDFRecommender(
            max_features=settings.MODEL_MAX_FEATURES,
            alpha=settings.MODEL_ALPHA
        )
        recommender.fit(df_tagged)
        
        # Make recommender available to routes
        set_recommender(recommender, len(df_tagged))
        
        logger.info("=" * 50)
        logger.info("API ready to serve requests!")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"Startup failed: {str(e)}")
        raise
    
    yield  # Application runs here
    
    # ==================== SHUTDOWN ====================
    logger.info("Shutting down API...")


# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
## Scholarship Recommender API

This API provides intelligent scholarship recommendations based on user profiles.

### Features:
- **Hybrid Model**: Combines TF-IDF (keyword matching) with BERT (semantic understanding)
- **Smart Filtering**: Filter by education level (undergraduate, masters, phd)
- **Explainable Results**: See why each scholarship was recommended

### Quick Start:
1. Check API health: `GET /health`
2. Get recommendations: `POST /recommend` with your profile text
    """,
    lifespan=lifespan,
    docs_url="/docs",      # Swagger UI
    redoc_url="/redoc",    # ReDoc alternative
)

# ============================================================
# Exception Handlers for Better Error Responses
# ============================================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Handle Pydantic validation errors with user-friendly messages.
    Returns structured error response instead of default FastAPI format.
    """
    errors = []
    for error in exc.errors():
        # Extract field name from location
        field = ".".join(str(loc) for loc in error["loc"] if loc != "body")
        
        # Get user-friendly message
        msg = error["msg"]
        
        errors.append({
            "field": field if field else None,
            "message": msg
        })
    
    logger.warning(f"Validation error: {errors}")
    
    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "error": "Validation Error",
            "detail": "One or more fields failed validation",
            "errors": errors
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """
    Handle unexpected exceptions gracefully.
    """
    logger.error(f"Unexpected error: {str(exc)}")
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal Server Error",
            "detail": str(exc) if settings.DEBUG else "An unexpected error occurred"
        }
    )


# Include routes
app.include_router(router)


# Root endpoint (optional convenience)
@app.get("/", include_in_schema=False)
async def root():
    """Redirect root to docs."""
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "docs": "/docs",
        "health": "/health"
    }