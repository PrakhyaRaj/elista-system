"""
Content-Based Filtering Model
Uses TF-IDF and cosine similarity for item recommendations
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
import pickle
from typing import List, Tuple, Dict
from scipy.sparse import load_npz, csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContentBasedModel:
    """Content-based filtering using TF-IDF and cosine similarity"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize content-based model"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.cb_config = self.config['content_based']
        self.data_config = self.config['data']
        self.model_config = self.config['models']
        
        self.text_features = None
        self.category_features = None
        self.item_features = None
        self.metadata = None
        self.similarity_matrix = None
        self.item_to_idx = {}
        self.idx_to_item = {}
        
    def load_features(self):
        """Load extracted features"""
        logger.info("Loading features for content-based model...")
        
        intermediate_dir = Path(self.data_config['intermediate_dir'])
        
        # Load item features first (this defines our item set)
        item_path = intermediate_dir / 'item_features.csv'
        if item_path.exists():
            self.item_features = pd.read_csv(item_path)
            logger.info(f"Loaded item features for {len(self.item_features)} items")
            # Build item mappings from item_features
            self._build_item_mappings_from_features()
            valid_items = set(self.item_features['item_id'].unique())
            logger.info(f"Valid item set: {len(valid_items)} unique items")
        else:
            valid_items = None
        
        # Load text features
        text_path = intermediate_dir / 'text_features.npz'
        if text_path.exists():
            self.text_features = load_npz(text_path)
            logger.info(f"Loaded text features: {self.text_features.shape}")
        
        # Load category features (filter to valid items only)
        category_path = intermediate_dir / 'category_features.csv'
        if category_path.exists():
            category_df = pd.read_csv(category_path)
            logger.info(f"Read {len(category_df)} category features from file")
            if valid_items is not None:
                # Filter to only items in training data
                before_count = len(category_df)
                category_df = category_df[category_df['item_id'].isin(valid_items)]
                logger.info(f"Filtered category features from {before_count} to {len(category_df)} items")
            self.category_features = category_df
            logger.info(f"Final category features: {len(self.category_features)} items")
        
        # Load metadata (optional)
        processed_dir = Path(self.data_config['processed_dir'])
        metadata_path = processed_dir / 'metadata.csv'
        if metadata_path.exists():
            self.metadata = pd.read_csv(metadata_path, low_memory=False)
            if valid_items is not None:
                self.metadata = self.metadata[self.metadata['item_id'].isin(valid_items)]
            if not hasattr(self, 'item_to_idx') or len(self.item_to_idx) == 0:
                self._build_item_mappings()
    
    def _build_item_mappings_from_features(self):
        """Build item ID to index mappings from item features"""
        if self.item_features is not None:
            items = self.item_features['item_id'].unique()
            self.item_to_idx = {item: idx for idx, item in enumerate(items)}
            self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
            logger.info(f"Built mappings for {len(self.item_to_idx)} items")
        
    def _build_item_mappings(self):
        """Build item ID to index mappings"""
        items = self.metadata['item_id'].unique()
        self.item_to_idx = {item: idx for idx, item in enumerate(items)}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
    
    def compute_item_similarity(self):
        """Compute item-item similarity matrix with TRULY memory-efficient top-K extraction"""
        logger.info("Computing item similarity matrix (memory-efficient mode - NO full matrix creation)...")
        
        # Check what features are available
        has_text = self.text_features is not None
        has_category = self.category_features is not None
        has_item_stats = self.item_features is not None
        
        if not has_text and not has_category and not has_item_stats:
            raise ValueError("No features available for content-based filtering")
        
        n_items = len(self.item_features)
        logger.info(f"Computing similarity for {n_items} items")
        
        # Configuration
        top_k = min(100, n_items - 1)  # Top 100 similar items per item
        batch_size = 1000
        
        # Initialize top-K storage (NEVER create full 27k x 27k matrix)
        self.top_similar_items = {}
        self.top_similar_scores = {}
        
        # Prepare feature matrices
        feature_matrices = []
        weights = []
        
        # Text-based features
        if has_text:
            logger.info("Text features available")
            feature_matrices.append(self.text_features)
            weights.append(self.cb_config['text_weight'])
        else:
            logger.info("Text features not available, using item statistics")
        
        # Category-based features
        if has_category:
            logger.info("Preparing category features...")
            cat_unique = self.category_features.drop_duplicates(subset=['item_id'])
            logger.info(f"Using {len(cat_unique)} unique items for category similarity")
            
            category_cols = [col for col in cat_unique.columns if col != 'item_id']
            if category_cols:
                if has_item_stats:
                    aligned_cats = self.item_features[['item_id']].merge(
                        cat_unique[['item_id'] + category_cols],
                        on='item_id',
                        how='left'
                    )
                    aligned_cats[category_cols] = aligned_cats[category_cols].fillna(False)
                    category_matrix = aligned_cats[category_cols].values
                else:
                    category_matrix = cat_unique[category_cols].values
                
                feature_matrices.append(category_matrix)
                weights.append(self.cb_config.get('category_weight', 0.3))
                logger.info(f"Category matrix prepared: {category_matrix.shape}")
        
        # Item statistics features (if no text)
        if has_item_stats and not has_text:
            logger.info("Preparing item statistics features...")
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            numeric_cols = ['avg_rating', 'rating_std', 'num_ratings', 'num_users']
            available_cols = [col for col in numeric_cols if col in self.item_features.columns]
            
            if available_cols:
                item_matrix = scaler.fit_transform(self.item_features[available_cols].fillna(0))
                feature_matrices.append(item_matrix)
                weights.append(0.7)
                logger.info(f"Item stats matrix prepared: {item_matrix.shape}")
        
        if len(feature_matrices) == 0:
            raise ValueError("Could not prepare any feature matrices")
        
        # Normalize weights
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        logger.info(f"Using {len(feature_matrices)} feature matrices with weights: {weights}")
        
        # Process in batches - compute top-K for each batch WITHOUT storing full matrices
        n_batches = (n_items + batch_size - 1) // batch_size
        logger.info(f"Processing {n_items} items in {n_batches} batches (batch size: {batch_size})")
        logger.info(f"Extracting top-{top_k} similar items per item")
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, n_items)
            
            # Compute weighted similarities for this batch
            combined_batch_sim = None
            
            for weight, feature_matrix in zip(weights, feature_matrices):
                # Compute similarity for this batch against ALL items
                batch_sim = cosine_similarity(
                    feature_matrix[start_idx:end_idx],
                    feature_matrix
                ).astype(np.float32)  # Use float32 to save memory
                
                # Weighted combination
                if combined_batch_sim is None:
                    combined_batch_sim = weight * batch_sim
                else:
                    combined_batch_sim += weight * batch_sim
                
                # Free memory immediately
                del batch_sim
            
            # Extract top-K for each item in this batch
            for local_idx in range(end_idx - start_idx):
                global_idx = start_idx + local_idx
                item_sim = combined_batch_sim[local_idx]
                
                # Exclude self-similarity
                item_sim[global_idx] = -1
                
                # Get top-K indices
                top_indices = np.argpartition(item_sim, -top_k)[-top_k:]
                top_indices = top_indices[np.argsort(-item_sim[top_indices])]
                
                self.top_similar_items[global_idx] = top_indices
                self.top_similar_scores[global_idx] = item_sim[top_indices]
            
            # Free batch memory
            del combined_batch_sim
            
            if (batch_idx + 1) % 5 == 0 or batch_idx == n_batches - 1:
                logger.info(f"Processed {batch_idx + 1}/{n_batches} batches ({end_idx}/{n_items} items)")
        
        logger.info(f"✓ Stored top-{top_k} similar items for {n_items} items")
        logger.info(f"✓ Memory usage: ~{(n_items * top_k * 12) / 1024 / 1024:.1f} MB (vs {n_items * n_items * 8 / 1024 / 1024 / 1024:.1f} GB for full matrix)")
        self.similarity_matrix = None  # No full matrix
        
    
    def get_similar_items(self, item_id: str, n: int = 10) -> List[Tuple[str, float]]:
        """Find most similar items to a given item"""
        if not hasattr(self, 'top_similar_items'):
            raise ValueError("Similarity data not computed")
        
        if item_id not in self.item_to_idx:
            logger.warning(f"Item {item_id} not found")
            return []
        
        # Get item index
        item_idx = self.item_to_idx[item_id]
        
        # Get pre-computed top similar items
        if item_idx not in self.top_similar_items:
            logger.warning(f"No similar items found for item {item_id}")
            return []
        
        top_indices = self.top_similar_items[item_idx]
        top_scores = self.top_similar_scores[item_idx]
        
        # Return top n items with scores
        n = min(n, len(top_indices))
        similar_items = [
            (self.idx_to_item[idx], float(top_scores[i])) 
            for i, idx in enumerate(top_indices[:n])
        ]
        
        return similar_items
    
    def recommend_items(self, user_id: str, user_history: List[str], 
                       n: int = 10) -> List[Tuple[str, float]]:
        """Recommend items based on user's history using top-K similarity data"""
        if not hasattr(self, 'top_similar_items') or not self.top_similar_items:
            raise ValueError("Similarity data not computed")
        
        # Get valid items from history
        valid_history = [item for item in user_history if item in self.item_to_idx]
        
        if not valid_history:
            logger.warning(f"No valid history for user {user_id}")
            return []
        
        # Aggregate similarity scores from user's history using top-K data
        scores = {}
        
        for item in valid_history:
            item_idx = self.item_to_idx[item]
            
            # Get top similar items for this history item
            if item_idx in self.top_similar_items:
                similar_indices = self.top_similar_items[item_idx]
                similar_scores = self.top_similar_scores[item_idx]
                
                # Add scores to aggregate
                for idx, score in zip(similar_indices, similar_scores):
                    if idx not in scores:
                        scores[idx] = 0
                    scores[idx] += score
        
        # Average scores
        for idx in scores:
            scores[idx] /= len(valid_history)
        
        # Remove items already in history
        history_indices = {self.item_to_idx[item] for item in valid_history}
        for idx in history_indices:
            if idx in scores:
                del scores[idx]
        
        # Get top N items by score
        if not scores:
            return []
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
        
        recommendations = [
            (self.idx_to_item[idx], float(score))
            for idx, score in sorted_items
        ]
        
        return recommendations
    
    def recommend_with_profile(self, user_preferences: Dict[str, float], 
                               n: int = 10) -> List[Tuple[str, float]]:
        """Recommend items based on user preference profile"""
        # This can be extended with more sophisticated preference modeling
        # For now, we use item features weighted by preferences
        
        if self.item_features is None:
            logger.warning("Item features not available")
            return []
        
        # Simple scoring based on popularity and preferences
        scores = []
        
        for _, item in self.item_features.iterrows():
            score = item['popularity_score']
            
            # Apply preference weights
            if 'rating_preference' in user_preferences:
                score *= (1 + user_preferences['rating_preference'] * item['avg_rating'] / 5)
            
            scores.append((item['item_id'], score))
        
        # Sort and return top N
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:n]
    
    def get_item_info(self, item_id: str) -> Dict:
        """Get detailed information about an item"""
        if self.metadata is None:
            return {}
        
        item_data = self.metadata[self.metadata['item_id'] == item_id]
        
        if len(item_data) == 0:
            return {}
        
        item_info = item_data.iloc[0].to_dict()
        
        # Add popularity info if available
        if self.item_features is not None:
            item_feat = self.item_features[self.item_features['item_id'] == item_id]
            if len(item_feat) > 0:
                item_info.update(item_feat.iloc[0].to_dict())
        
        return item_info
    
    def explain_recommendation(self, user_history: List[str], 
                              recommended_item: str) -> List[str]:
        """Explain why an item was recommended with specific details"""
        explanations = []
        
        if recommended_item not in self.item_to_idx:
            return ["Based on your browsing history"]
        
        # Use top-K similarity data instead of full matrix
        rec_idx = self.item_to_idx[recommended_item]
        
        # Find items in history that are similar to recommendation
        similarities = []
        for hist_item in user_history[:10]:  # Limit to recent 10
            if hist_item in self.item_to_idx:
                hist_idx = self.item_to_idx[hist_item]
                # Check if we have similarity data
                if hist_idx in self.top_similar_items:
                    similar_indices = self.top_similar_items[hist_idx]
                    if rec_idx in similar_indices:
                        # Find position in top_similar_items
                        pos = list(similar_indices).index(rec_idx)
                        sim = self.top_similar_scores[hist_idx][pos]
                        similarities.append((hist_item, sim))
        
        if not similarities:
            return ["Based on content similarity with your browsing patterns"]
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Create detailed explanation from matches
        explanations = []
        if len(similarities) >= 3:
            top_sim = similarities[0][1]
            explanations.append(f"Strong match ({top_sim*100:.0f}%) with {len(similarities)} items in your history")
        elif len(similarities) >= 1:
            top_item, top_sim = similarities[0]
            explanations.append(f"Similar content features ({top_sim*100:.0f}% match) with item {top_item[:10]}...")
        
        return explanations if explanations else ["Content-based similarity"]

    
    def save_model(self):
        """Save content-based model with top-K sparse data"""
        logger.info("Saving content-based model...")
        
        model_dir = Path(self.model_config['save_dir'])
        model_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = Path(self.model_config['content_model'])
        
        # Save top-K dictionaries instead of full matrix
        save_data = {
            'item_to_idx': self.item_to_idx,
            'idx_to_item': self.idx_to_item,
        }
        
        # Include top-K data if available
        if hasattr(self, 'top_similar_items') and self.top_similar_items:
            save_data['top_similar_items'] = self.top_similar_items
            save_data['top_similar_scores'] = self.top_similar_scores
            logger.info(f"Saving top-K similarity data for {len(self.top_similar_items)} items")
        else:
            # Fallback for old models (shouldn't happen with new training)
            save_data['similarity_matrix'] = self.similarity_matrix if hasattr(self, 'similarity_matrix') else None
        
        with open(model_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self):
        """Load content-based model with top-K sparse data"""
        logger.info("Loading content-based model...")
        
        model_path = Path(self.model_config['content_model'])
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            saved_data = pickle.load(f)
            self.item_to_idx = saved_data['item_to_idx']
            self.idx_to_item = saved_data['idx_to_item']
            
            # Load top-K data if available (new format)
            if 'top_similar_items' in saved_data:
                self.top_similar_items = saved_data['top_similar_items']
                self.top_similar_scores = saved_data['top_similar_scores']
                self.similarity_matrix = None  # No full matrix
                logger.info(f"Loaded top-K similarity data for {len(self.top_similar_items)} items")
            else:
                # Fallback for old models
                self.similarity_matrix = saved_data.get('similarity_matrix')
                logger.warning("Loaded old model format with full similarity matrix")
        
        # Skip loading features - they're not needed for inference
        # Similarity data is already in the pickle file above
        logger.info("Model loaded successfully (features skipped for speed)")


def train_content_model(config_path: str = "config/config.yaml"):
    """Train and save content-based model"""
    logger.info("="*50)
    logger.info("Training Content-Based Model")
    logger.info("="*50)
    
    # Initialize model
    cb_model = ContentBasedModel(config_path)
    
    # Load features
    cb_model.load_features()
    
    # Compute similarity
    cb_model.compute_item_similarity()
    
    # Save model
    cb_model.save_model()
    
    logger.info("="*50)
    logger.info("Content-Based Model Training Complete!")
    logger.info("="*50)
    
    return cb_model


if __name__ == "__main__":
    train_content_model()
