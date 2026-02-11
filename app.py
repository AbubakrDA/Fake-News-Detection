#!/usr/bin/env python3
"""
Fake News Detection - Main Application

This module provides the core functionality for fake news detection
using machine learning with TF-IDF vectorization and multiple classifiers.

Author: Fake News Detection Team
Version: 1.0.0
"""

import re
import string
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier, LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


class FakeNewsDetector:
    """
    A machine learning-based fake news detection system.
    
    This class implements text preprocessing, feature extraction using TF-IDF,
    and multiple classification algorithms for detecting fake news.
    """
    
    def __init__(self):
        """Initialize the Fake News Detector."""
        self.tfidf_vectorizer = None
        self.model = None
        self.model_name = None
        self.is_trained = False
        
    def preprocess_text(self, text: str) -> str:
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
    
    def prepare_data(self, titles: list, texts: list) -> np.ndarray:
        """
        Prepare text data by combining title and text.
        
        Parameters:
        -----------
        titles : list
            List of news article titles
        texts : list
            List of news article texts
            
        Returns:
        --------
        np.ndarray
            Combined and preprocessed text data
        """
        combined_texts = []
        for title, text in zip(titles, texts):
            title_cleaned = self.preprocess_text(title)
            text_cleaned = self.preprocess_text(text)
            combined = title_cleaned + ' ' + text_cleaned
            combined_texts.append(combined)
        
        return np.array(combined_texts)
    
    def train(self, titles: list, texts: list, labels: list, 
              model_type: str = 'passive_aggressive', 
              test_size: float = 0.2, 
              random_state: int = 42) -> Dict[str, Any]:
        """
        Train the fake news detection model.
        
        Parameters:
        -----------
        titles : list
            List of news article titles
        texts : list
            List of news article texts
        labels : list
            List of labels (0 = Real, 1 = Fake)
        model_type : str
            Type of model to train ('passive_aggressive', 'naive_bayes', 
                                   'logistic_regression', 'random_forest')
        test_size : float
            Proportion of data to use for testing
        random_state : int
            Random seed for reproducibility
            
        Returns:
        --------
        dict
            Training results including accuracy and model performance
        """
        # Prepare data
        X = self.prepare_data(titles, texts)
        y = np.array(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Initialize TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        # Fit and transform training data
        X_train_tfidf = self.tfidf_vectorizer.fit_transform(X_train)
        X_test_tfidf = self.tfidf_vectorizer.transform(X_test)
        
        # Initialize model based on type
        models = {
            'passive_aggressive': PassiveAggressiveClassifier(
                max_iter=1000, random_state=random_state
            ),
            'naive_bayes': MultinomialNB(),
            'logistic_regression': LogisticRegression(
                max_iter=1000, random_state=random_state
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100, random_state=random_state
            )
        }
        
        if model_type not in models:
            raise ValueError(f"Unknown model type: {model_type}. "
                           f"Choose from: {list(models.keys())}")
        
        self.model = models[model_type]
        self.model_name = model_type
        
        # Train the model
        self.model.fit(X_train_tfidf, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_tfidf)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        self.is_trained = True
        
        return {
            'model_type': model_type,
            'accuracy': accuracy,
            'classification_report': classification_report(
                y_test, y_pred, target_names=['Real', 'Fake']
            ),
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
    
    def predict(self, title: str, text: str) -> Tuple[str, float]:
        """
        Predict whether news is fake or real.
        
        Parameters:
        -----------
        title : str
            News article title
        text : str
            News article text
            
        Returns:
        --------
        tuple
            (prediction_label, confidence_score)
            prediction_label: str - "REAL NEWS" or "FAKE NEWS"
            confidence_score: float - confidence level of prediction
        """
        if not self.is_trained:
            raise ValueError("Model is not trained. Call train() first.")
        
        # Preprocess input
        combined = self.prepare_data([title], [text])[0]
        
        # Transform using TF-IDF vectorizer
        combined_tfidf = self.tfidf_vectorizer.transform([combined])
        
        # Make prediction
        prediction = self.model.predict(combined_tfidf)[0]
        
        # Get prediction probabilities (if available)
        try:
            probabilities = self.model.predict_proba(combined_tfidf)[0]
            confidence = max(probabilities)
        except AttributeError:
            # For models that don't support predict_proba
            confidence = 0.5
        
        # Return result
        label = "FAKE NEWS" if prediction == 1 else "REAL NEWS"
        return label, confidence
    
    def save_model(self, model_path: str = 'fake_news_model.joblib',
                   vectorizer_path: str = 'tfidf_vectorizer.joblib') -> None:
        """
        Save the trained model and vectorizer to disk.
        
        Parameters:
        -----------
        model_path : str
            Path to save the model
        vectorizer_path : str
            Path to save the TF-IDF vectorizer
        """
        if not self.is_trained:
            raise ValueError("Model is not trained. Call train() first.")
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.tfidf_vectorizer, vectorizer_path)
        
        print(f"Model saved to: {model_path}")
        print(f"Vectorizer saved to: {vectorizer_path}")
    
    def load_model(self, model_path: str = 'fake_news_model.joblib',
                   vectorizer_path: str = 'tfidf_vectorizer.joblib') -> None:
        """
        Load a trained model and vectorizer from disk.
        
        Parameters:
        -----------
        model_path : str
            Path to load the model from
        vectorizer_path : str
            Path to load the TF-IDF vectorizer from
        """
        self.model = joblib.load(model_path)
        self.tfidf_vectorizer = joblib.load(vectorizer_path)
        self.is_trained = True
        
        print(f"Model loaded from: {model_path}")
        print(f"Vectorizer loaded from: {vectorizer_path}")


def create_sample_data() -> Tuple[list, list, list]:
    """
    Load data from True.csv and Fake.csv files.
    
    Returns:
    --------
    tuple
        (titles, texts, labels)
    """
    import pandas as pd
    
    # Load True.csv (label = 0 for real news)
    true_df = pd.read_csv('True.csv')
    true_df['label'] = 0
    
    # Load Fake.csv (label = 1 for fake news)
    fake_df = pd.read_csv('Fake.csv')
    fake_df['label'] = 1
    
    # Combine both datasets
    df = pd.concat([true_df, fake_df], ignore_index=True)
    
    print(f"Total samples: {len(df)}")
    print(f"Real news samples: {len(true_df)}")
    print(f"Fake news samples: {len(fake_df)}")
    
    # Handle missing values
    df['title'] = df['title'].fillna('')
    df['text'] = df['text'].fillna('')
    
    return df['title'].tolist(), df['text'].tolist(), df['label'].tolist()


def main():
    """Main function to demonstrate fake news detection."""
    print("=" * 60)
    print("FAKE NEWS DETECTION SYSTEM")
    print("=" * 60)
    
    # Initialize detector
    detector = FakeNewsDetector()
    
    # Create sample data
    titles, texts, labels = create_sample_data()
    
    # Train model
    print("\nTraining model...")
    results = detector.train(titles, texts, labels, model_type='passive_aggressive')
    
    print(f"\nModel Type: {results['model_type']}")
    print(f"Training Samples: {results['train_size']}")
    print(f"Testing Samples: {results['test_size']}")
    print(f"Accuracy: {results['accuracy']:.2%}")
    
    print("\nClassification Report:")
    print(results['classification_report'])
    
    # Test predictions
    print("\n" + "=" * 60)
    print("TEST PREDICTIONS")
    print("=" * 60)
    
    test_cases = [
        ("Scientists discover new renewable energy source",
         "Researchers at Stanford University have developed a new solar cell technology that achieves record efficiency rates."),
        
        ("Government hiding aliens in Area 51",
         "Top secret documents reveal that the government has been hiding extraterrestrial beings for decades.")
    ]
    
    for title, text in test_cases:
        label, confidence = detector.predict(title, text)
        print(f"\nTitle: {title}")
        print(f"Prediction: {label} (Confidence: {confidence:.2%})")
    
    # Save model
    detector.save_model()
    
    print("\n" + "=" * 60)
    print("DONE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
