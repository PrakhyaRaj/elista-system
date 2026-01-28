"""
Advanced Data Preprocessing Module
Handles loading, cleaning, and advanced preprocessing with temporal features
Optimized for 1M+ interactions and 99.92% sparsity
"""

import pandas as pd
import numpy as np
import json
import gzip
from pathlib import Path
from typing import Tuple, Dict, Optional
from datetime import datetime, timedelta
import yaml
import logging
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AdvancedDataPreprocessor:
    """Advanced preprocessor with temporal features and quality filtering"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize preprocessor with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_config = self.config['data']
        self.prep_config = self.config['preprocessing']
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        
    def load_reviews(self) -> pd.DataFrame:
        """Load reviews dataset with intelligent sampling"""
        logger.info("Loading reviews data with advanced preprocessing...")
        
        reviews_path = Path(self.data_config['raw_dir']) / self.data_config['reviews_file']
        
        if not reviews_path.exists():
            raise FileNotFoundError(f"Reviews file not found: {reviews_path}")
        
        sample_size = self.prep_config.get('sample_size', None)
        
        # Load data
        if sample_size:
            logger.info(f"Loading sample of {sample_size:,} reviews...")
            df = pd.read_csv(reviews_path, header=None, 
                           names=['item_id', 'user_id', 'rating', 'timestamp'],
                           nrows=sample_size)
        else:
            logger.info("Loading FULL dataset (20M+ reviews - this will take time)...")
            df = pd.read_csv(reviews_path, header=None,
                           names=['item_id', 'user_id', 'rating', 'timestamp'])
        
        logger.info(f"✓ Loaded {len(df):,} reviews")
        logger.info(f"  - Users: {df['user_id'].nunique():,}")
        logger.info(f"  - Items: {df['item_id'].nunique():,}")
        
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate data"""
        logger.info("Cleaning data...")
        
        initial_size = len(df)
        
        # Remove duplicates
        if self.prep_config.get('remove_duplicates', True):
            df = df.drop_duplicates(subset=['user_id', 'item_id'], keep='last')
            logger.info(f"  - Removed {initial_size - len(df):,} duplicates")
        
        # Remove invalid ratings
        df = df[df['rating'].between(1, 5)]
        logger.info(f"  - Retained {len(df):,} valid ratings (1-5)")
        
        # Remove null values
        df = df.dropna(subset=['user_id', 'item_id', 'rating'])
        logger.info(f"  - Removed {initial_size - len(df):,} null values")
        
        return df
    
    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-aware features"""
        if 'timestamp' not in df.columns or not self.prep_config.get('time_aware', False):
            return df
        
        logger.info("Adding temporal features...")
        
        # Convert timestamp
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
        
        # Extract temporal features
        df['year'] = df['datetime'].dt.year
        df['month'] = df['datetime'].dt.month
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['quarter'] = df['datetime'].dt.quarter
        
        # Calculate review age (days from most recent review)
        max_date = df['datetime'].max()
        df['review_age_days'] = (max_date - df['datetime']).dt.days
        
        # Temporal decay weight (exponential decay)
        df['time_weight'] = np.exp(-df['review_age_days'] / 365.0)
        
        logger.info(f"  - Date range: {df['datetime'].min()} to {df['datetime'].max()}")
        logger.info(f"  - Added 6 temporal features")
        
        return df
    
    def filter_quality_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter data using Strategy 4 parameters:
        - Min 15 interactions per user
        - Min 10 interactions per item
        """
        logger.info("Applying quality filters (Strategy 4)...")
        
        min_user = self.prep_config.get('min_user_interactions', 15)
        min_item = self.prep_config.get('min_item_interactions', 10)
        
        initial_size = len(df)
        initial_users = df['user_id'].nunique()
        initial_items = df['item_id'].nunique()
        
        # Iterative filtering (converge to stable set)
        iteration = 0
        max_iterations = 10
        
        while iteration < max_iterations:
            prev_size = len(df)
            
            # Filter users
            user_counts = df['user_id'].value_counts()
            valid_users = user_counts[user_counts >= min_user].index
            df = df[df['user_id'].isin(valid_users)]
            
            # Filter items
            item_counts = df['item_id'].value_counts()
            valid_items = item_counts[item_counts >= min_item].index
            df = df[df['item_id'].isin(valid_items)]
            
            # Check convergence
            if len(df) == prev_size:
                logger.info(f"  - Converged after {iteration + 1} iterations")
                break
            
            iteration += 1
        
        final_users = df['user_id'].nunique()
        final_items = df['item_id'].nunique()
        
        logger.info(f"  - Filtered: {initial_size:,} → {len(df):,} interactions ({len(df)/initial_size*100:.1f}%)")
        logger.info(f"  - Users: {initial_users:,} → {final_users:,} ({final_users/initial_users*100:.1f}%)")
        logger.info(f"  - Items: {initial_items:,} → {final_items:,} ({final_items/initial_items*100:.1f}%)")
        
        # Calculate sparsity
        sparsity = 1 - (len(df) / (final_users * final_items))
        logger.info(f"  - Sparsity: {sparsity*100:.4f}%")
        logger.info(f"  - Density: {(1-sparsity)*100:.4f}%")
        
        return df
    
    def compute_user_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute user-level statistics"""
        logger.info("Computing user statistics...")
        
        user_stats = df.groupby('user_id').agg({
            'rating': ['count', 'mean', 'std'],
            'item_id': 'nunique'
        }).reset_index()
        
        user_stats.columns = ['user_id', 'n_ratings', 'avg_rating', 'rating_std', 'n_unique_items']
        user_stats['rating_std'] = user_stats['rating_std'].fillna(0)
        
        # User engagement level
        user_stats['engagement_level'] = pd.cut(
            user_stats['n_ratings'],
            bins=[0, 10, 30, 100, float('inf')],
            labels=['low', 'medium', 'high', 'very_high']
        )
        
        df = df.merge(user_stats, on='user_id', how='left')
        
        logger.info(f"  - User engagement distribution:")
        logger.info(f"    {user_stats['engagement_level'].value_counts().to_dict()}")
        
        return df
    
    def compute_item_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute item-level statistics"""
        logger.info("Computing item statistics...")
        
        item_stats = df.groupby('item_id').agg({
            'rating': ['count', 'mean', 'std'],
            'user_id': 'nunique'
        }).reset_index()
        
        item_stats.columns = ['item_id', 'n_ratings', 'avg_rating', 'rating_std', 'n_unique_users']
        item_stats['rating_std'] = item_stats['rating_std'].fillna(0)
        
        # Item popularity level
        item_stats['popularity_level'] = pd.cut(
            item_stats['n_ratings'],
            bins=[0, 15, 50, 200, float('inf')],
            labels=['niche', 'moderate', 'popular', 'blockbuster']
        )
        
        # Item quality score (weighted average)
        item_stats['quality_score'] = (
            item_stats['avg_rating'] * 0.7 + 
            (1 - item_stats['rating_std'] / 5) * 0.3
        )
        
        df = df.merge(item_stats, on='item_id', how='left')
        
        logger.info(f"  - Item popularity distribution:")
        logger.info(f"    {item_stats['popularity_level'].value_counts().to_dict()}")
        
        return df
    
    def encode_ids(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode user and item IDs to integers"""
        logger.info("Encoding IDs...")
        
        df['user_id_encoded'] = self.user_encoder.fit_transform(df['user_id'])
        df['item_id_encoded'] = self.item_encoder.fit_transform(df['item_id'])
        
        logger.info(f"  - Encoded {len(self.user_encoder.classes_):,} users")
        logger.info(f"  - Encoded {len(self.item_encoder.classes_):,} items")
        
        return df
    
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets
        Time-aware split for temporal validation
        """
        logger.info("Splitting data...")
        
        train_ratio = self.prep_config.get('train_test_split', 0.8)
        val_ratio = self.prep_config.get('validation_split', 0.1)
        
        if 'datetime' in df.columns and self.prep_config.get('time_aware', False):
            # Temporal split
            logger.info("  - Using time-aware split")
            df = df.sort_values('datetime')
            
            n_train = int(len(df) * train_ratio)
            n_val = int(len(df) * val_ratio)
            
            train_df = df.iloc[:n_train].copy()
            val_df = df.iloc[n_train:n_train+n_val].copy()
            test_df = df.iloc[n_train+n_val:].copy()
        else:
            # Random split
            logger.info("  - Using random split")
            df = df.sample(frac=1, random_state=self.prep_config['random_seed']).reset_index(drop=True)
            
            n_train = int(len(df) * train_ratio)
            n_val = int(len(df) * val_ratio)
            
            train_df = df.iloc[:n_train].copy()
            val_df = df.iloc[n_train:n_train+n_val].copy()
            test_df = df.iloc[n_train+n_val:].copy()
        
        logger.info(f"  - Train: {len(train_df):,} ({len(train_df)/len(df)*100:.1f}%)")
        logger.info(f"  - Validation: {len(val_df):,} ({len(val_df)/len(df)*100:.1f}%)")
        logger.info(f"  - Test: {len(test_df):,} ({len(test_df)/len(df)*100:.1f}%)")
        
        return train_df, val_df, test_df
    
    def save_processed_data(
        self, 
        train_df: pd.DataFrame, 
        val_df: pd.DataFrame, 
        test_df: pd.DataFrame
    ):
        """Save processed data"""
        logger.info("Saving processed data...")
        
        processed_dir = Path(self.data_config['processed_dir'])
        processed_dir.mkdir(parents=True, exist_ok=True)
        
        train_df.to_csv(processed_dir / 'train.csv', index=False)
        val_df.to_csv(processed_dir / 'validation.csv', index=False)
        test_df.to_csv(processed_dir / 'test.csv', index=False)
        
        # Save encoders
        encoder_info = {
            'n_users': len(self.user_encoder.classes_),
            'n_items': len(self.item_encoder.classes_),
            'user_classes': self.user_encoder.classes_.tolist()[:100],  # Sample
            'item_classes': self.item_encoder.classes_.tolist()[:100]   # Sample
        }
        
        import pickle
        with open(processed_dir / 'encoders.pkl', 'wb') as f:
            pickle.dump({
                'user_encoder': self.user_encoder,
                'item_encoder': self.item_encoder,
                'info': encoder_info
            }, f)
        
        logger.info(f"✓ Saved to {processed_dir}")
        logger.info(f"  - train.csv: {len(train_df):,} rows")
        logger.info(f"  - validation.csv: {len(val_df):,} rows")
        logger.info(f"  - test.csv: {len(test_df):,} rows")
        logger.info(f"  - encoders.pkl: User and item encoders")
    
    def preprocess(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Complete preprocessing pipeline
        Returns: train_df, val_df, test_df
        """
        logger.info("="*70)
        logger.info("ADVANCED DATA PREPROCESSING PIPELINE")
        logger.info("="*70)
        
        # Load data
        df = self.load_reviews()
        
        # Clean data
        df = self.clean_data(df)
        
        # Add temporal features
        df = self.add_temporal_features(df)
        
        # Quality filtering (Strategy 4)
        df = self.filter_quality_data(df)
        
        # Compute statistics
        df = self.compute_user_statistics(df)
        df = self.compute_item_statistics(df)
        
        # Encode IDs
        df = self.encode_ids(df)
        
        # Split data
        train_df, val_df, test_df = self.split_data(df)
        
        # Save
        self.save_processed_data(train_df, val_df, test_df)
        
        logger.info("="*70)
        logger.info("✓ PREPROCESSING COMPLETE")
        logger.info("="*70)
        
        return train_df, val_df, test_df


if __name__ == "__main__":
    preprocessor = AdvancedDataPreprocessor()
    train_df, val_df, test_df = preprocessor.preprocess()
    
    print("\n📊 Final Dataset Statistics:")
    print(f"Train: {len(train_df):,} interactions")
    print(f"Validation: {len(val_df):,} interactions")
    print(f"Test: {len(test_df):,} interactions")
    print(f"Total: {len(train_df) + len(val_df) + len(test_df):,} interactions")
