#!/usr/bin/env python3
"""
Fake News Detection - Streamlit GUI Application

This module provides a web interface for testing the fake news detection model.

Author: Fake News Detection Team
Version: 1.0.0
"""

import streamlit as st
import pandas as pd
import joblib
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)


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


@st.cache_resource
def load_or_train_model():
    """
    Load or train the model.
    
    Returns:
    --------
    tuple
        (model, vectorizer, is_trained)
    """
    model_path = 'fake_news_model.joblib'
    vectorizer_path = 'tfidf_vectorizer.joblib'
    
    # Check if model files exist
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        try:
            model = joblib.load(model_path)
            vectorizer = joblib.load(vectorizer_path)
            return model, vectorizer, True
        except Exception as e:
            st.error(f"Error loading model: {e}")
    
    # Train new model if not found
    with st.spinner('Training model... This may take a minute...'):
        try:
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
            
            st.success(f"Model trained successfully! Training samples: {len(X_train)}")
            
            return model, vectorizer, True
            
        except Exception as e:
            st.error(f"Error training model: {e}")
            return None, None, False


def predict_news(model, vectorizer, title: str, text: str):
    """
    Predict whether news is fake or real.
    
    Parameters:
    -----------
    model : sklearn model
        Trained classification model
    vectorizer : TfidfVectorizer
        TF-IDF vectorizer
    title : str
        News article title
    text : str
        News article text
        
    Returns:
    --------
    tuple
        (prediction_label, confidence)
    """
    # Preprocess input
    title_cleaned = preprocess_text(title)
    text_cleaned = preprocess_text(text)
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
    
    return "FAKE NEWS ❌" if prediction == 1 else "REAL NEWS ✅", confidence, prediction


def main():
    """Main Streamlit application."""
    # Title and description
    st.title("📰 Fake News Detection")
    st.markdown("""
    This application uses machine learning to detect whether a news article is **real** or **fake**.
    Enter a news article title and text below to get a prediction.
    """)
    
    # Load model
    model, vectorizer, is_trained = load_or_train_model()
    
    if not is_trained:
        st.error("Failed to load or train the model. Please check your data files.")
        return
    
    # Sidebar with information
    st.sidebar.header("About")
    st.sidebar.info("""
    **Model**: TF-IDF + Passive Aggressive Classifier
    
    **Data Sources**:
    - True.csv (Real news)
    - Fake.csv (Fake news)
    
    **Features**:
    - Text preprocessing
    - TF-IDF vectorization
    - Binary classification
    """)
    
    st.sidebar.header("Model Info")
    st.sidebar.text("Model is ready for predictions!")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Enter News Article")
        
        title = st.text_input("Title", placeholder="Enter article title...")
        text = st.text_area("Text", placeholder="Enter article text...", height=200)
        
        predict_button = st.button("🔍 Detect Fake News", type="primary", disabled=not (title and text))
        
        if predict_button and title and text:
            with st.spinner('Analyzing...'):  # Add spinner for prediction
                prediction, confidence, label = predict_news(model, vectorizer, title, text)
            
            st.markdown("---")
            st.subheader("Result")
            
            # Display result with appropriate styling
            if label == 1:
                st.error(f"### {prediction}")
                st.write(f"**Confidence**: {confidence:.2%}")
            else:
                st.success(f"### {prediction}")
                st.write(f"**Confidence**: {confidence:.2%}")
            
            # Confidence bar
            st.progress(confidence)
    
    with col2:
        st.subheader("📊 Sample Predictions")
        
        # Sample news for testing
        st.markdown("### Try these examples:")
        
        examples = [
            {
                "title": "U.S. budget fight looms, Republicans flip tables",
                "text": "WASHINGTON (Reuters) - The U.S. Congress will need to pass a funding bill to keep the government running beyond Dec. 8, Senate Majority Leader Mitch McConnell said on Tuesday.",
                "expected": "Real"
            },
            {
                "title": "BREAKING: Hillary Clinton sold weapons to ISIS",
                "text": "SHOCKING REPORT: Secret documents reveal that Hillary Clinton personally authorized the sale of weapons to ISIS terrorists. This is the biggest scandal in American history!",
                "expected": "Fake"
            }
        ]
        
        for i, example in enumerate(examples):
            with st.expander(f"Example {i+1}: {example['expected']} News"):
                st.write(f"**Title**: {example['title']}")
                st.write(f"**Text**: {example['text']}")
                if st.button(f"Test Example {i+1}", key=f"example_{i}"):
                    with st.spinner('Analyzing...'):  # Add spinner for prediction
                        prediction, confidence, label = predict_news(
                            model, vectorizer, example['title'], example['text']
                        )
                    
                    st.markdown("---")
                    st.write(f"**Prediction**: {prediction}")
                    st.write(f"**Confidence**: {confidence:.2%}")
                    st.progress(confidence)
    
    # Data statistics
    st.markdown("---")
    st.subheader("📈 Dataset Statistics")
    
    try:
        true_df = pd.read_csv('True.csv')
        fake_df = pd.read_csv('Fake.csv')
        
        col_stat1, col_stat2, col_stat3 = st.columns(3)
        
        col_stat1.metric("Total Articles", len(true_df) + len(fake_df))
        col_stat2.metric("Real News Articles", len(true_df))
        col_stat3.metric("Fake News Articles", len(fake_df))
        
        # Show sample data
        with st.expander("View Sample Data"):
            st.write("**Real News Sample:**")
            st.dataframe(true_df[['title', 'text']].head(3))
            st.write("**Fake News Sample:**")
            st.dataframe(fake_df[['title', 'text']].head(3))
            
    except Exception as e:
        st.error(f"Error loading dataset statistics: {e}")
    
    # Footer
    st.markdown("---")
    st.caption("Fake News Detection System | Built with Streamlit & Scikit-Learn")


if __name__ == "__main__":
    main()
