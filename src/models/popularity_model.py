"""
Popularity + Demographics Model
Uses item popularity and user demographic patterns for recommendations
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
import pickle
from typing import List, Tuple, Dict
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PopularityModel:
    """Popularity-based recommendations with demographic filtering"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize popularity model"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_config = self.config['data']
        self.model_config = self.config['models']
        
        self.item_popularity = {}
        self.user_segments = {}
        self.segment_preferences = {}
        self.item_metadata = None
        self.train_data = None
        
    def load_data(self):
        """Load training data and metadata"""
        logger.info("Loading data for popularity model...")
        
        processed_dir = Path(self.data_config['processed_dir'])
        train_path = processed_dir / 'train.csv'
        metadata_path = processed_dir / 'metadata.csv'
        
        if not train_path.exists():
            logger.error(f"Training data not found: {train_path}")
            return False
        
        self.train_data = pd.read_csv(train_path)
        logger.info(f"Loaded {len(self.train_data)} training interactions")
        
        if metadata_path.exists():
            self.item_metadata = pd.read_csv(metadata_path)
            logger.info(f"Loaded metadata for {len(self.item_metadata)} items")
        
        return True
    
    def compute_popularity(self):
        """Compute item popularity scores"""
        logger.info("Computing item popularity...")
        
        # Basic popularity: interaction count
        item_counts = self.train_data['item_id'].value_counts()
        
        # Rating-weighted popularity if ratings available
        if 'rating' in self.train_data.columns:
            # Bayesian average rating with confidence
            C = self.train_data['rating'].mean()  # Global average
            m = 10  # Minimum interactions for confidence
            
            for item_id in item_counts.index:
                item_data = self.train_data[self.train_data['item_id'] == item_id]
                R = item_data['rating'].mean()
                v = len(item_data)
                
                # Bayesian average
                weighted_rating = (v * R + m * C) / (v + m)
                
                # Combined score: popularity + quality
                self.item_popularity[item_id] = {
                    'count': v,
                    'avg_rating': R,
                    'weighted_score': weighted_rating,
                    'popularity_score': (v / item_counts.max()) * weighted_rating / 5.0
                }
        else:
            # Simple count-based popularity
            max_count = item_counts.max()
            for item_id, count in item_counts.items():
                self.item_popularity[item_id] = {
                    'count': count,
                    'popularity_score': count / max_count
                }
        
        logger.info(f"Computed popularity for {len(self.item_popularity)} items")
    
    def segment_users(self):
        """Segment users based on interaction patterns"""
        logger.info("Segmenting users...")
        
        user_stats = self.train_data.groupby('user_id').agg({
            'item_id': 'count',
            'rating': 'mean' if 'rating' in self.train_data.columns else 'count'
        }).rename(columns={'item_id': 'interaction_count', 'rating': 'avg_rating'})
        
        # Simple segmentation based on activity level
        quantiles = user_stats['interaction_count'].quantile([0.33, 0.67])
        
        for user_id, stats in user_stats.iterrows():
            if stats['interaction_count'] <= quantiles[0.33]:
                segment = 'light'
            elif stats['interaction_count'] <= quantiles[0.67]:
                segment = 'medium'
            else:
                segment = 'heavy'
            
            self.user_segments[user_id] = {
                'segment': segment,
                'interaction_count': int(stats['interaction_count']),
                'avg_rating': float(stats['avg_rating'])
            }
        
        logger.info(f"Segmented {len(self.user_segments)} users")
        
        # Compute segment preferences
        self._compute_segment_preferences()
    
    def _compute_segment_preferences(self):
        """Compute item preferences for each user segment"""
        logger.info("Computing segment preferences...")
        
        # Add segments to training data
        train_with_segments = self.train_data.copy()
        train_with_segments['segment'] = train_with_segments['user_id'].map(
            lambda x: self.user_segments.get(x, {}).get('segment', 'medium')
        )
        
        # Compute item popularity within each segment
        for segment in ['light', 'medium', 'heavy']:
            segment_data = train_with_segments[train_with_segments['segment'] == segment]
            
            if len(segment_data) == 0:
                continue
            
            item_counts = segment_data['item_id'].value_counts()
            max_count = item_counts.max() if len(item_counts) > 0 else 1
            
            self.segment_preferences[segment] = {
                item_id: count / max_count
                for item_id, count in item_counts.items()
            }
        
        logger.info(f"Computed preferences for {len(self.segment_preferences)} segments")
    
    def train(self):
        """Train the popularity model"""
        logger.info("Training popularity model...")
        
        if not self.load_data():
            logger.error("Failed to load data")
            return False
        
        self.compute_popularity()
        self.segment_users()
        
        logger.info("✓ Popularity model trained successfully")
        return True
    
    def recommend(self, user_id: str, n: int = 10, 
                 exclude_items: set = None) -> List[Tuple[str, float]]:
        """Generate recommendations for a user"""
        
        if exclude_items is None:
            exclude_items = set()
        
        # Get user segment
        user_info = self.user_segments.get(user_id, {'segment': 'medium'})
        segment = user_info['segment']
        
        # Get segment preferences
        segment_prefs = self.segment_preferences.get(segment, {})
        
        # Score items
        item_scores = []
        for item_id, pop_data in self.item_popularity.items():
            if item_id in exclude_items:
                continue
            
            # Base popularity score
            base_score = pop_data['popularity_score']
            
            # Adjust by segment preference
            segment_boost = segment_prefs.get(item_id, 0.5)
            
            # Combined score (70% overall popularity, 30% segment preference)
            combined_score = 0.7 * base_score + 0.3 * segment_boost
            
            item_scores.append((item_id, combined_score))
        
        # Sort by score and return top N
        item_scores.sort(key=lambda x: x[1], reverse=True)
        
        return item_scores[:n]
    
    def recommend_for_new_user(self, n: int = 10) -> List[Tuple[str, float]]:
        """Recommend popular items for a completely new user"""
        
        # Return overall most popular items
        item_scores = [
            (item_id, data['popularity_score'])
            for item_id, data in self.item_popularity.items()
        ]
        
        item_scores.sort(key=lambda x: x[1], reverse=True)
        return item_scores[:n]
    
    def get_similar_items(self, item_id: str, n: int = 5) -> List[Tuple[str, float]]:
        """Find similar items based on co-popularity patterns"""
        
        if item_id not in self.item_popularity:
            return []
        
        # Find items purchased by similar users
        item_users = set(self.train_data[self.train_data['item_id'] == item_id]['user_id'])
        
        # Score other items by user overlap
        item_scores = defaultdict(float)
        
        for user_id in item_users:
            user_items = self.train_data[self.train_data['user_id'] == user_id]['item_id'].values
            for other_item in user_items:
                if other_item != item_id:
                    item_scores[other_item] += 1
        
        # Normalize by popularity
        normalized_scores = []
        for other_item, count in item_scores.items():
            overlap_score = count / len(item_users)
            pop_score = self.item_popularity[other_item]['popularity_score']
            combined = 0.5 * overlap_score + 0.5 * pop_score
            normalized_scores.append((other_item, combined))
        
        normalized_scores.sort(key=lambda x: x[1], reverse=True)
        return normalized_scores[:n]
    
    def save_model(self, path: str = None):
        """Save model to disk"""
        if path is None:
            path = self.model_config.get('popularity_model', 'models/saved_models/popularity_model.pkl')
        
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'item_popularity': self.item_popularity,
            'user_segments': self.user_segments,
            'segment_preferences': self.segment_preferences
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"✓ Popularity model saved to {model_path}")
    
    def load_model(self, path: str = None):
        """Load model from disk"""
        if path is None:
            path = self.model_config.get('popularity_model', 'models/saved_models/popularity_model.pkl')
        
        model_path = Path(path)
        
        if not model_path.exists():
            logger.warning(f"Model not found: {model_path}")
            return False
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.item_popularity = model_data['item_popularity']
        self.user_segments = model_data['user_segments']
        self.segment_preferences = model_data['segment_preferences']
        
        logger.info(f"✓ Popularity model loaded from {model_path}")
        return True
