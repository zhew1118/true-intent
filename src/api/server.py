"""
FastAPI server for True Intent verification API
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional, Any
import time
import uuid
import asyncio
from datetime import datetime

from ..models.classifier import Detector
from ..detectors.base import VerificationResult


app = FastAPI(
    title="True Intent API",
    description="AI agent verification for digital advertising",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the detector
detector = Detector()

# In-memory storage for demo purposes (use Redis/database in production)
verification_cache = {}


class Message(BaseModel):
    """Individual message in a conversation"""
    role: str = Field(..., description="Role of the message sender (user/assistant/system)")
    content: str = Field(..., description="Content of the message")
    timestamp: Optional[str] = Field(None, description="ISO timestamp of the message")
    
    @validator('role')
    def validate_role(cls, v):
        if v not in ['user', 'assistant', 'system']:
            raise ValueError('Role must be user, assistant, or system')
        return v


class ConversationRequest(BaseModel):
    """Request for conversation verification"""
    messages: List[Message] = Field(..., description="List of messages in the conversation")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")
    session_id: Optional[str] = Field(None, description="Session identifier")
    detailed_analysis: Optional[bool] = Field(False, description="Include detailed analysis in response")
    
    @validator('messages')
    def validate_messages(cls, v):
        if not v:
            raise ValueError('At least one message is required')
        return v


class VerificationResponse(BaseModel):
    """Response from verification API"""
    verification_id: str = Field(..., description="Unique identifier for this verification")
    human_score: float = Field(..., description="Probability of human interaction (0-100)")
    ai_detected: bool = Field(..., description="Whether AI was detected")
    ai_model: Optional[str] = Field(None, description="Detected AI model if any")
    confidence: float = Field(..., description="Confidence in the detection (0-1)")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    features: Optional[Dict[str, Any]] = Field(None, description="Features used for detection")
    detailed_analysis: Optional[Dict[str, Any]] = Field(None, description="Detailed analysis if requested")


class BatchRequest(BaseModel):
    """Request for batch verification"""
    conversations: List[ConversationRequest] = Field(..., description="List of conversations to verify")
    
    @validator('conversations')
    def validate_conversations(cls, v):
        if len(v) > 100:  # Limit batch size
            raise ValueError('Batch size cannot exceed 100 conversations')
        return v


class BatchResponse(BaseModel):
    """Response from batch verification"""
    batch_id: str = Field(..., description="Unique identifier for this batch")
    results: List[VerificationResponse] = Field(..., description="Verification results")
    total_processing_time_ms: float = Field(..., description="Total processing time")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    timestamp: float = Field(..., description="Current timestamp")
    version: str = Field(..., description="API version")
    uptime_seconds: float = Field(..., description="Uptime in seconds")


# Global variables for health monitoring
start_time = time.time()


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "name": "True Intent API",
        "version": "0.1.0",
        "status": "operational",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    current_time = time.time()
    return HealthResponse(
        status="healthy",
        timestamp=current_time,
        version="0.1.0",
        uptime_seconds=current_time - start_time
    )


@app.post("/verify", response_model=VerificationResponse)
async def verify_conversation(request: ConversationRequest):
    """
    Verify if a conversation is with a human or AI agent
    
    This endpoint analyzes a conversation and returns a probability score
    indicating whether the interaction is with a human or an AI agent.
    """
    try:
        verification_id = str(uuid.uuid4())
        api_start_time = time.time()
        
        # Convert request to format expected by detector
        conversation = {
            "messages": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp
                }
                for msg in request.messages
            ],
            "metadata": request.metadata or {},
            "session_id": request.session_id or verification_id
        }
        
        # Run detection
        if request.detailed_analysis:
            detailed_result = detector.get_detailed_analysis(conversation)
            result = detailed_result['ensemble_result']
            detailed_analysis = {
                k: v for k, v in detailed_result.items() 
                if k != 'ensemble_result'
            }
        else:
            result = detector.detect(conversation)
            detailed_analysis = None
        
        api_processing_time = (time.time() - api_start_time) * 1000
        
        # Cache result for potential retrieval
        verification_cache[verification_id] = {
            'result': result,
            'timestamp': datetime.now().isoformat(),
            'conversation_hash': hash(str(conversation))
        }
        
        # Clean old cache entries (keep only last 1000)
        if len(verification_cache) > 1000:
            oldest_keys = list(verification_cache.keys())[:-1000]
            for key in oldest_keys:
                del verification_cache[key]
        
        return VerificationResponse(
            verification_id=verification_id,
            human_score=result.human_score,
            ai_detected=result.ai_detected,
            ai_model=result.ai_model,
            confidence=result.confidence,
            processing_time_ms=api_processing_time,
            features=result.features if request.detailed_analysis else None,
            detailed_analysis=detailed_analysis
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Verification failed: {str(e)}"
        )


@app.post("/batch", response_model=BatchResponse)
async def verify_batch(request: BatchRequest):
    """
    Verify multiple conversations in a batch
    
    This endpoint allows you to verify multiple conversations at once
    for better throughput when processing large volumes.
    """
    try:
        batch_id = str(uuid.uuid4())
        batch_start_time = time.time()
        
        results = []
        
        # Process each conversation
        for conv_request in request.conversations:
            try:
                # Create individual verification request
                individual_result = await verify_conversation(conv_request)
                results.append(individual_result)
            except Exception as e:
                # Handle individual failures gracefully
                error_result = VerificationResponse(
                    verification_id=str(uuid.uuid4()),
                    human_score=50.0,  # Neutral score for errors
                    ai_detected=False,
                    ai_model=None,
                    confidence=0.0,
                    processing_time_ms=0.0,
                    features={"error": str(e)}
                )
                results.append(error_result)
        
        total_processing_time = (time.time() - batch_start_time) * 1000
        
        return BatchResponse(
            batch_id=batch_id,
            results=results,
            total_processing_time_ms=total_processing_time
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch verification failed: {str(e)}"
        )


@app.get("/verify/{verification_id}")
async def get_verification(verification_id: str):
    """
    Retrieve a previous verification result
    
    This endpoint allows you to retrieve the results of a previous verification
    using the verification ID returned from the /verify endpoint.
    """
    if verification_id not in verification_cache:
        raise HTTPException(
            status_code=404,
            detail="Verification not found or expired"
        )
    
    cached_result = verification_cache[verification_id]
    return {
        "verification_id": verification_id,
        "result": cached_result['result'],
        "timestamp": cached_result['timestamp']
    }


@app.get("/stats")
async def get_stats():
    """
    Get API statistics
    
    Returns basic statistics about API usage and performance.
    """
    current_time = time.time()
    uptime = current_time - start_time
    
    # Calculate basic stats from cache
    total_verifications = len(verification_cache)
    
    # Simple stats - in production, use proper metrics collection
    stats = {
        "uptime_seconds": uptime,
        "total_verifications": total_verifications,
        "cache_size": len(verification_cache),
        "api_version": "0.1.0",
        "status": "operational"
    }
    
    return stats


@app.exception_handler(ValueError)
async def validation_exception_handler(request, exc):
    """Handle validation errors"""
    return JSONResponse(
        status_code=422,
        content={"detail": str(exc), "type": "validation_error"}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": "server_error"}
    )


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the API on startup"""
    print("True Intent API starting up...")
    print(f"Detector initialized with {len(detector.ensemble.detectors)} detection methods")
    print("API ready to serve requests")


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Clean up on shutdown"""
    print("True Intent API shutting down...")
    verification_cache.clear()
    print("Cleanup complete")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )