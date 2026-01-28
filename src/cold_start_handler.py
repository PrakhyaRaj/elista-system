"""
Cold-Start Handler
Handles recommendations for new users and new items
Uses multiple strategies: popularity, content-based, category-based, demographic
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
from typing import List, Dict, Tuple
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ColdStartHandler:
    """Handles cold-start problems for new users and items"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize cold-start handler"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.cs_config = self.config['cold_start']
        self.data_config = self.config['data']
        
        self.item_features = None
        self.metadata = None
        self.train_df = None
        
        self.load_data()
    
    def load_data(self):
        """Load necessary data"""
        logger.info("Loading data for cold-start handler...")
        
        processed_dir = Path(self.data_config['processed_dir'])
        intermediate_dir = Path(self.data_config['intermediate_dir'])
        
        # Load training data
        train_path = processed_dir / 'train.csv'
        if train_path.exists():
            self.train_df = pd.read_csv(train_path)
            logger.info(f"Loaded {len(self.train_df)} training samples")
        
        # Load item features
        item_feat_path = intermediate_dir / 'item_features.csv'
        if item_feat_path.exists():
            self.item_features = pd.read_csv(item_feat_path)
            logger.info(f"Loaded item features for {len(self.item_features)} items")
        
        # SKIP metadata - 2GB file, not needed for cold-start
        # GUI loads it separately for display
        self.metadata = None
        logger.info("Skipped metadata (loaded separately by GUI)")
    
    def is_new_user(self, user_id: str) -> bool:
        """Check if user is new (has fewer than threshold interactions)"""
        if self.train_df is None:
            return True
        
        user_interactions = len(self.train_df[self.train_df['user_id'] == user_id])
        threshold = self.cs_config['min_interactions_threshold']
        
        return user_interactions < threshold
    
    def is_new_item(self, item_id: str) -> bool:
        """Check if item is new (has fewer than threshold interactions)"""
        if self.train_df is None:
            return True
        
        item_interactions = len(self.train_df[self.train_df['item_id'] == item_id])
        threshold = self.cs_config['min_interactions_threshold']
        
        return item_interactions < threshold
    
    def get_popular_items(self, n: int = 10, category: str = None, 
                         time_window_days: int = None) -> List[Tuple[str, float]]:
        """Get popular items based on interaction count and ratings"""
        if self.train_df is None or self.item_features is None:
            return []
        
        # Filter by time window if specified
        df = self.train_df.copy()
        if time_window_days is not None and 'timestamp' in df.columns:
            cutoff_date = datetime.now() - timedelta(days=time_window_days)
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
            df = df[df['timestamp'] >= cutoff_date]
        
        # Filter by category if specified (skip if metadata not loaded)
        if category is not None and self.metadata is not None:
            category_items = self.metadata[
                self.metadata['category'] == category
            ]['item_id'].tolist()
            df = df[df['item_id'].isin(category_items)]
        elif category is not None:
            logger.warning(f"Category filter '{category}' requested but metadata not loaded")
        
        # Merge with item features to get popularity scores
        popular_items = self.item_features.copy()
        
        if 'popularity_score' in popular_items.columns:
            # Sort by popularity score
            popular_items = popular_items.sort_values(
                'popularity_score', ascending=False
            )
            
            results = [
                (row['item_id'], row['popularity_score'])
                for _, row in popular_items.head(n).iterrows()
            ]
        else:
            # Fallback: use rating count
            popular_items = popular_items.sort_values(
                'num_ratings', ascending=False
            )
            
            results = [
                (row['item_id'], row['num_ratings'])
                for _, row in popular_items.head(n).iterrows()
            ]
        
        return results
    
    def get_trending_items(self, n: int = 10) -> List[Tuple[str, float]]:
        """Get trending items based on recent popularity"""
        window_days = self.cs_config.get('popularity_window_days', 30)
        return self.get_popular_items(n=n, time_window_days=window_days)
    
    def get_category_based_recommendations(self, category: str, 
                                          n: int = 10) -> List[Tuple[str, float]]:
        """Get recommendations based on category"""
        return self.get_popular_items(n=n, category=category)
    
    def recommend_for_new_user(self, user_profile: Dict = None, 
                              n: int = 10) -> List[Dict]:
        """Generate recommendations for a new user"""
        logger.info("Generating recommendations for new user...")
        
        strategy = self.cs_config['new_user_strategy']
        
        recommendations = []
        
        if strategy == 'popularity':
            # Popularity-based recommendations
            popular_items = self.get_popular_items(n=n)
            
            for item_id, score in popular_items:
                recommendations.append({
                    'item_id': item_id,
                    'score': score,
                    'strategy': 'popularity',
                    'explanation': 'Popular item in the catalog',
                    'item_info': self.get_item_info(item_id)
                })
        
        elif strategy == 'trending':
            # Trending items
            trending_items = self.get_trending_items(n=n)
            
            for item_id, score in trending_items:
                recommendations.append({
                    'item_id': item_id,
                    'score': score,
                    'strategy': 'trending',
                    'explanation': 'Trending item recently',
                    'item_info': self.get_item_info(item_id)
                })
        
        elif strategy == 'category' and user_profile and 'preferred_category' in user_profile:
            # Category-based
            category = user_profile['preferred_category']
            category_items = self.get_category_based_recommendations(category, n=n)
            
            for item_id, score in category_items:
                recommendations.append({
                    'item_id': item_id,
                    'score': score,
                    'strategy': 'category',
                    'explanation': f'Popular in {category} category',
                    'item_info': self.get_item_info(item_id)
                })
        
        elif strategy == 'demographic' and user_profile:
            # Demographic-based (simplified version)
            # In practice, this would use demographic data to find similar users
            recommendations = self._demographic_recommendations(user_profile, n)
        
        else:
            # Default to popularity
            popular_items = self.get_popular_items(n=n)
            
            for item_id, score in popular_items:
                recommendations.append({
                    'item_id': item_id,
                    'score': score,
                    'strategy': 'default_popularity',
                    'explanation': 'Popular item recommended for you',
                    'item_info': self.get_item_info(item_id)
                })
        
        return recommendations
    
    def recommend_for_new_item(self, item_id: str, n: int = 10) -> List[str]:
        """Find users to recommend a new item to"""
        logger.info(f"Finding users for new item {item_id}...")
        
        strategy = self.cs_config['new_item_strategy']
        
        if strategy == 'content':
            # Use content-based similarity to find users who liked similar items
            return self._content_based_user_targeting(item_id, n)
        
        elif strategy == 'category':
            # Target users who interact with this category
            return self._category_based_user_targeting(item_id, n)
        
        else:
            # Target most active users
            return self._active_user_targeting(n)
    
    def _content_based_user_targeting(self, item_id: str, n: int) -> List[str]:
        """Target users who liked similar items"""
        # This would use content-based model to find similar items
        # Then target users who interacted with those items
        
        if self.train_df is None:
            return []
        
        # If no metadata, fall back to active users
        if self.metadata is None:
            logger.warning("Metadata not loaded, using active user targeting")
            return self._active_user_targeting(n)
        
        # Get item category
        item_cat = self.metadata[
            self.metadata['item_id'] == item_id
        ]['category'].values
        
        if len(item_cat) == 0:
            return self._active_user_targeting(n)
        
        category = item_cat[0]
        
        # Find users who liked items in same category
        category_items = self.metadata[
            self.metadata['category'] == category
        ]['item_id'].tolist()
        
        users = self.train_df[
            self.train_df['item_id'].isin(category_items)
        ]['user_id'].value_counts().head(n).index.tolist()
        
        return users
    
    def _category_based_user_targeting(self, item_id: str, n: int) -> List[str]:
        """Target users based on category preference"""
        return self._content_based_user_targeting(item_id, n)
    
    def _active_user_targeting(self, n: int) -> List[str]:
        """Target most active users"""
        if self.train_df is None:
            return []
        
        active_users = self.train_df['user_id'].value_counts().head(n).index.tolist()
        return active_users
    
    def _demographic_recommendations(self, user_profile: Dict, n: int) -> List[Dict]:
        """Demographic-based recommendations (simplified)"""
        # In a real system, this would use demographic data
        # For now, we'll use a hybrid of popular and category-based
        
        recommendations = []
        
        # Get popular items
        popular_items = self.get_popular_items(n=n)
        
        for item_id, score in popular_items:
            recommendations.append({
                'item_id': item_id,
                'score': score,
                'strategy': 'demographic',
                'explanation': 'Recommended based on user profile',
                'item_info': self.get_item_info(item_id)
            })
        
        return recommendations
    
    def get_item_info(self, item_id: str) -> Dict:
        """Get item information (basic - full metadata loaded by GUI)"""
        # Return minimal info - GUI has full metadata for display
        if self.item_features is not None:
            item_feat = self.item_features[self.item_features['item_id'] == item_id]
            if len(item_feat) > 0:
                return item_feat.iloc[0].to_dict()
        
        return {'item_id': item_id}
    
    def hybrid_cold_start_recommendation(self, user_id: str = None, 
                                        item_id: str = None,
                                        user_profile: Dict = None,
                                        n: int = 10) -> List[Dict]:
        """Hybrid approach for cold-start"""
        if user_id and self.is_new_user(user_id):
            logger.info(f"User {user_id} is new - using cold-start strategy")
            return self.recommend_for_new_user(user_profile, n)
        
        elif item_id and self.is_new_item(item_id):
            logger.info(f"Item {item_id} is new - using cold-start strategy")
            # For new items, we return popular items along with the new item
            popular = self.get_popular_items(n=n-1)
            
            recommendations = [{
                'item_id': item_id,
                'score': 1.0,
                'strategy': 'new_item',
                'explanation': 'New item in catalog',
                'item_info': self.get_item_info(item_id)
            }]
            
            for item, score in popular:
                recommendations.append({
                    'item_id': item,
                    'score': score * 0.8,
                    'strategy': 'popular',
                    'explanation': 'Popular item',
                    'item_info': self.get_item_info(item)
                })
            
            return recommendations
        
        else:
            # Not a cold-start case
            return []


if __name__ == "__main__":
    handler = ColdStartHandler()
    
    # Example: Recommendations for new user
    new_user_recs = handler.recommend_for_new_user(n=5)
    
    print("\nRecommendations for new user:")
    for rec in new_user_recs:
        print(f"- {rec['item_info'].get('title', rec['item_id'])}")
        print(f"  Strategy: {rec['strategy']}, Score: {rec['score']:.3f}")
