"""
Feature Engineering Module
Extracts features from user, item, and interaction data
Includes text embeddings (TF-IDF) and visual embeddings (ResNet-50)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
import pickle
from typing import Dict, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineering:
    """Feature extraction and engineering for recommendation system"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize feature engineering with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.feature_config = self.config['features']
        self.data_config = self.config['data']
        
        self.tfidf_vectorizer = None
        self.visual_model = None
        
    def load_processed_data(self) -> Dict:
        """Load preprocessed data"""
        logger.info("Loading processed data...")
        
        processed_dir = Path(self.data_config['processed_dir'])
        intermediate_dir = Path(self.data_config['intermediate_dir'])
        
        train_df = pd.read_csv(processed_dir / 'train.csv')
        test_df = pd.read_csv(processed_dir / 'test.csv')
        
        # Load metadata if exists
        metadata_path = processed_dir / 'metadata.csv'
        metadata_df = pd.read_csv(metadata_path) if metadata_path.exists() else None
        
        # Load mappings
        with open(intermediate_dir / 'mappings.pkl', 'rb') as f:
            mappings = pickle.load(f)
        
        return {
            'train': train_df,
            'test': test_df,
            'metadata': metadata_df,
            'mappings': mappings
        }
    
    def extract_text_features(self, metadata: pd.DataFrame) -> np.ndarray:
        """Extract TF-IDF features from product descriptions and titles"""
        logger.info("Extracting text features...")
        
        if metadata is None:
            logger.warning("No metadata available for text features")
            return None
        
        # Check what text columns are available
        text_columns = []
        for col in ['title', 'description', 'name', 'brand', 'categories']:
            if col in metadata.columns:
                text_columns.append(col)
        
        if not text_columns:
            logger.warning("No text columns found in metadata. Skipping text features.")
            return None
        
        logger.info(f"Using text columns: {text_columns}")
        
        # Combine available text columns
        metadata['text'] = metadata[text_columns].apply(
            lambda row: ' '.join([str(val) for val in row if pd.notna(val)]),
            axis=1
        )
        
        # Fill missing values
        metadata['text'] = metadata['text'].fillna('')
        
        # Filter out empty documents
        non_empty = metadata['text'].str.len() > 0
        if non_empty.sum() == 0:
            logger.warning("All documents are empty. Cannot extract text features.")
            return None
        
        logger.info(f"Processing {non_empty.sum()} non-empty documents out of {len(metadata)}")
        
        # TF-IDF vectorization
        try:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.feature_config['text_max_features'],
                ngram_range=tuple(self.feature_config['text_ngram_range']),
                stop_words='english',
                lowercase=True,
                strip_accents='unicode',
                min_df=1  # Allow low frequency terms for small datasets
            )
            
            text_features = self.tfidf_vectorizer.fit_transform(metadata['text'])
            
            logger.info(f"Text features shape: {text_features.shape}")
            
            return text_features
            
        except ValueError as e:
            logger.warning(f"Could not extract text features: {e}")
            logger.info("Continuing without text features. System will use collaborative filtering only.")
            return None
    
    def extract_category_features(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """Extract and encode category features"""
        logger.info("Extracting category features...")
        
        if metadata is None:
            return None
        
        # One-hot encode categories
        category_dummies = pd.get_dummies(metadata['category'], prefix='cat')
        
        # Combine with item_id
        category_features = pd.concat([metadata[['item_id']], category_dummies], axis=1)
        
        logger.info(f"Category features: {category_dummies.shape[1]} categories")
        
        return category_features
    
    def extract_user_features(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Extract user behavior features"""
        logger.info("Extracting user features...")
        
        user_features = train_df.groupby('user_id').agg({
            'rating': ['mean', 'std', 'count'],
            'item_id': 'nunique'
        }).reset_index()
        
        user_features.columns = ['user_id', 'avg_rating', 'rating_std', 'num_ratings', 'num_items']
        
        # Fill missing std with 0
        user_features['rating_std'] = user_features['rating_std'].fillna(0)
        
        # User activity level - handle small datasets
        try:
            user_features['activity_level'] = pd.qcut(
                user_features['num_ratings'], 
                q=5, 
                labels=['very_low', 'low', 'medium', 'high', 'very_high'],
                duplicates='drop'
            )
        except ValueError:
            # For small datasets, use simpler binning
            logger.info("Using simple binning for activity levels (dataset too small for quintiles)")
            bins = [0, 2, 5, 10, float('inf')]
            labels = ['low', 'medium', 'high', 'very_high']
            user_features['activity_level'] = pd.cut(
                user_features['num_ratings'],
                bins=bins,
                labels=labels
            )
        
        logger.info(f"User features created for {len(user_features)} users")
        
        return user_features
    
    def extract_item_features(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Extract item popularity features"""
        logger.info("Extracting item features...")
        
        item_features = train_df.groupby('item_id').agg({
            'rating': ['mean', 'std', 'count'],
            'user_id': 'nunique'
        }).reset_index()
        
        item_features.columns = ['item_id', 'avg_rating', 'rating_std', 'num_ratings', 'num_users']
        
        # Fill missing std with 0
        item_features['rating_std'] = item_features['rating_std'].fillna(0)
        
        # Popularity score (Bayesian average)
        C = item_features['avg_rating'].mean()
        m = item_features['num_ratings'].quantile(0.5)
        
        item_features['popularity_score'] = (
            (item_features['num_ratings'] * item_features['avg_rating'] + m * C) /
            (item_features['num_ratings'] + m)
        )
        
        logger.info(f"Item features created for {len(item_features)} items")
        
        return item_features
    
    def initialize_visual_model(self):
        """Initialize ResNet-50 model for visual embeddings"""
        logger.info("Initializing ResNet-50 model...")
        
        # Load pretrained ResNet-50
        resnet = models.resnet50(pretrained=self.feature_config['use_pretrained'])
        
        # Remove final classification layer
        self.visual_model = torch.nn.Sequential(*list(resnet.children())[:-1])
        self.visual_model.eval()
        
        # Define image transformations
        self.image_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        logger.info("ResNet-50 model initialized")
    
    def extract_visual_features(self, image_path: str) -> np.ndarray:
        """Extract visual features from a single image"""
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.image_transform(image).unsqueeze(0)
            
            # Extract features
            with torch.no_grad():
                features = self.visual_model(image_tensor)
            
            # Flatten
            features = features.squeeze().numpy()
            
            return features
        except Exception as e:
            logger.warning(f"Could not extract features from {image_path}: {e}")
            return None
    
    def extract_all_visual_features(self, metadata: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Extract visual features for all products with images"""
        logger.info("Extracting visual features from product images...")
        
        if metadata is None:
            logger.warning("No metadata available for visual features")
            return {}
        
        images_dir = Path(self.data_config['images_dir'])
        
        if not images_dir.exists():
            logger.warning(f"Images directory not found: {images_dir}")
            return {}
        
        # Initialize model
        if self.visual_model is None:
            self.initialize_visual_model()
        
        visual_features = {}
        
        for _, row in metadata.iterrows():
            item_id = row['item_id']
            
            # Try to find image
            image_path = images_dir / f"{item_id}.jpg"
            
            if not image_path.exists():
                # Try alternative formats
                for ext in ['.png', '.jpeg']:
                    alt_path = images_dir / f"{item_id}{ext}"
                    if alt_path.exists():
                        image_path = alt_path
                        break
            
            if image_path.exists():
                features = self.extract_visual_features(str(image_path))
                if features is not None:
                    visual_features[item_id] = features
        
        logger.info(f"Extracted visual features for {len(visual_features)} items")
        
        return visual_features
    
    def create_interaction_features(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction-level features"""
        logger.info("Creating interaction features...")
        
        interaction_features = train_df.copy()
        
        # User-item interaction count
        interaction_counts = train_df.groupby(['user_id', 'item_id']).size().reset_index(name='interaction_count')
        interaction_features = interaction_features.merge(interaction_counts, on=['user_id', 'item_id'], how='left')
        
        # Time-based features (if timestamp available)
        if 'timestamp' in interaction_features.columns:
            interaction_features['timestamp'] = pd.to_datetime(interaction_features['timestamp'], unit='s', errors='coerce')
            interaction_features['day_of_week'] = interaction_features['timestamp'].dt.dayofweek
            interaction_features['hour'] = interaction_features['timestamp'].dt.hour
            interaction_features['month'] = interaction_features['timestamp'].dt.month
        
        return interaction_features
    
    def save_features(self, features: Dict):
        """Save extracted features"""
        logger.info("Saving features...")
        
        intermediate_dir = Path(self.data_config['intermediate_dir'])
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        
        # Save text features
        if features.get('text_features') is not None:
            from scipy.sparse import save_npz
            save_npz(intermediate_dir / 'text_features.npz', features['text_features'])
        
        # Save TF-IDF vectorizer
        if self.tfidf_vectorizer is not None:
            with open(intermediate_dir / 'tfidf_vectorizer.pkl', 'wb') as f:
                pickle.dump(self.tfidf_vectorizer, f)
        
        # Save visual features
        if features.get('visual_features'):
            with open(intermediate_dir / 'visual_features.pkl', 'wb') as f:
                pickle.dump(features['visual_features'], f)
        
        # Save dataframe features
        for name in ['user_features', 'item_features', 'category_features']:
            if features.get(name) is not None:
                features[name].to_csv(intermediate_dir / f'{name}.csv', index=False)
        
        logger.info("Features saved successfully")
    
    def engineer_features(self) -> Dict:
        """Main feature engineering pipeline"""
        logger.info("="*50)
        logger.info("Starting Feature Engineering Pipeline")
        logger.info("="*50)
        
        # Load processed data
        data = self.load_processed_data()
        
        # Extract features
        text_features = self.extract_text_features(data['metadata'])
        category_features = self.extract_category_features(data['metadata'])
        user_features = self.extract_user_features(data['train'])
        item_features = self.extract_item_features(data['train'])
        visual_features = self.extract_all_visual_features(data['metadata'])
        
        features = {
            'text_features': text_features,
            'category_features': category_features,
            'user_features': user_features,
            'item_features': item_features,
            'visual_features': visual_features
        }
        
        # Save features
        self.save_features(features)
        
        logger.info("="*50)
        logger.info("Feature Engineering Complete!")
        logger.info("="*50)
        
        return features


if __name__ == "__main__":
    feature_eng = FeatureEngineering()
    feature_eng.engineer_features()
