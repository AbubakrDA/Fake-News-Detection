#!/usr/bin/env python3
"""
Fake News Detection - FastAPI Application

This module provides a REST API for fake news detection using FastAPI.
The API allows users to submit news articles and get predictions.

Author: Fake News Detection Team
Version: 1.0.0
"""

import os
import re
import joblib
import pandas as pd
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager

# Try to load pre-trained model, otherwise set flag
MODEL_LOADED = False
model = None
vectorizer = None

def preprocess_text(text: str) -> str:
    """
    Clean and preprocess text data.
    
    Parameters:
    -----------
    text : str
        Raw text to preprocess
        
    Returns:
    --------
    str
        Cleaned and preprocessed text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove user mentions and hashtags
    text = re.sub(r'\@\w+|\#', '', text)
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text


def load_model_and_train():
    """
    Load or train the model using True.csv and Fake.csv files.
    """
    global MODEL_LOADED, model, vectorizer
    
    model_path = 'fake_news_model.joblib'
    vectorizer_path = 'tfidf_vectorizer.joblib'
    
    # Check if model files exist and load them
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        try:
            model = joblib.load(model_path)
            vectorizer = joblib.load(vectorizer_path)
            MODEL_LOADED = True
            print("Model loaded successfully from files!")
            return
        except Exception as e:
            print(f"Error loading model files: {e}")
    
    # Train new model using True.csv and Fake.csv
    print("Training new model from True.csv and Fake.csv...")
    
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import PassiveAggressiveClassifier
        from sklearn.model_selection import train_test_split
        
        # Load True.csv (label = 0 for real news)
        true_df = pd.read_csv('True.csv')
        true_df['label'] = 0
        
        # Load Fake.csv (label = 1 for fake news)
        fake_df = pd.read_csv('Fake.csv')
        fake_df['label'] = 1
        
        # Combine both datasets
        df = pd.concat([true_df, fake_df], ignore_index=True)
        
        # Handle missing values
        df['title'] = df['title'].fillna('')
        df['text'] = df['text'].fillna('')
        
        # Combine title and text
        df['combined'] = df['title'] + ' ' + df['text']
        
        # Preprocess text
        df['combined_cleaned'] = df['combined'].apply(preprocess_text)
        
        # Prepare data
        X = df['combined_cleaned']
        y = df['label']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Initialize TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        # Fit and transform training data
        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)
        
        # Train model
        model = PassiveAggressiveClassifier(max_iter=1000, random_state=42)
        model.fit(X_train_tfidf, y_train)
        
        # Save model
        joblib.dump(model, model_path)
        joblib.dump(vectorizer, vectorizer_path)
        
        MODEL_LOADED = True
        print(f"Model trained and saved successfully!")
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
    except Exception as e:
        print(f"Error training model: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup: Load or train model
    load_model_and_train()
    yield
    # Shutdown: Cleanup if needed
    pass


# Initialize FastAPI app
app = FastAPI(
    title="Fake News Detection API",
    description="A machine learning API for detecting fake news articles using True.csv and Fake.csv datasets",
    version="1.0.0",
    lifespan=lifespan
)


# Pydantic models for request/response
class NewsRequest(BaseModel):
    """Request model for fake news prediction."""
    title: str
    text: str


class PredictionResponse(BaseModel):
    """Response model for fake news prediction."""
    prediction: str
    confidence: float
    label: int
    title: str
    text: str


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    model_loaded: bool


class ModelsResponse(BaseModel):
    """Response model for available models."""
    available_models: list
    model_type: str


class TrainResponse(BaseModel):
    """Response model for training endpoint."""
    status: str
    message: str
    training_samples: int
    testing_samples: int


# API Endpoints

@app.get("/", response_model=dict)
async def root():
    """
    Root endpoint - API information.
    """
    return {
        "name": "Fake News Detection API",
        "version": "1.0.0",
        "description": "A machine learning API for detecting fake news articles",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "train": "/train",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
    --------
    HealthResponse
        Status of the API and model loading state
    """
    return {
        "status": "healthy" if MODEL_LOADED else "model_not_loaded",
        "model_loaded": MODEL_LOADED
    }


@app.post("/train", response_model=TrainResponse)
async def train_model():
    """
    Train or retrain the model using True.csv and Fake.csv files.
    
    Returns:
    --------
    TrainResponse
        Training status and information
    """
    global MODEL_LOADED, model, vectorizer
    
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import PassiveAggressiveClassifier
        from sklearn.model_selection import train_test_split
        
        # Load True.csv (label = 0 for real news)
        true_df = pd.read_csv('True.csv')
        true_df['label'] = 0
        
        # Load Fake.csv (label = 1 for fake news)
        fake_df = pd.read_csv('Fake.csv')
        fake_df['label'] = 1
        
        # Combine both datasets
        df = pd.concat([true_df, fake_df], ignore_index=True)
        
        # Handle missing values
        df['title'] = df['title'].fillna('')
        df['text'] = df['text'].fillna('')
        
        # Combine title and text
        df['combined'] = df['title'] + ' ' + df['text']
        
        # Preprocess text
        df['combined_cleaned'] = df['combined'].apply(preprocess_text)
        
        # Prepare data
        X = df['combined_cleaned']
        y = df['label']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Initialize TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        # Fit and transform training data
        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)
        
        # Train model
        model = PassiveAggressiveClassifier(max_iter=1000, random_state=42)
        model.fit(X_train_tfidf, y_train)
        
        # Save model
        joblib.dump(model, 'fake_news_model.joblib')
        joblib.dump(vectorizer, 'tfidf_vectorizer.joblib')
        
        MODEL_LOADED = True
        
        return {
            "status": "success",
            "message": "Model trained successfully!",
            "training_samples": len(X_train),
            "testing_samples": len(X_test)
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error training model: {str(e)}"
        )


@app.post("/predict", response_model=PredictionResponse)
async def predict_fake_news(request: NewsRequest):
    """
    Predict whether a news article is fake or real.
    
    Parameters:
    -----------
    request : NewsRequest
        Request body containing the news title and text
        
    Returns:
    --------
    PredictionResponse
        Prediction result with confidence score
        
    Raises:
    -------
    HTTPException
        If model is not loaded or request is invalid
    """
    if not MODEL_LOADED:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first using /train endpoint"
        )
    
    if not request.title or not request.text:
        raise HTTPException(
            status_code=400,
            detail="Both title and text are required"
        )
    
    # Preprocess input
    title_cleaned = preprocess_text(request.title)
    text_cleaned = preprocess_text(request.text)
    combined = title_cleaned + ' ' + text_cleaned
    
    # Transform using TF-IDF vectorizer
    combined_tfidf = vectorizer.transform([combined])
    
    # Make prediction
    prediction = model.predict(combined_tfidf)[0]
    
    # Get prediction probabilities
    try:
        probabilities = model.predict_proba(combined_tfidf)[0]
        confidence = float(max(probabilities))
    except AttributeError:
        confidence = 0.5
    
    # Return result
    return {
        "prediction": "FAKE NEWS" if prediction == 1 else "REAL NEWS",
        "confidence": confidence,
        "label": int(prediction),
        "title": request.title,
        "text": request.text
    }


@app.get("/models", response_model=ModelsResponse)
async def get_available_models():
    """
    Get information about available models.
    
    Returns:
    --------
    ModelsResponse
        Information about available model types
    """
    return {
        "available_models": [
            "passive_aggressive",
            "naive_bayes",
            "logistic_regression",
            "random_forest"
        ],
        "model_type": "TF-IDF + Machine Learning Classifier"
    }


# Run with: uvicorn fastapiapp:app --reload
if __name__ == "__main__":
    import uvicorn
    
    print("Starting Fake News Detection API...")
    print("API documentation available at: http://localhost:8000/docs")
    
    uvicorn.run(
        "fastapiapp:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
