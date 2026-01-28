"""
Visual Similarity Model
Uses ResNet-50 embeddings and cosine similarity for visual recommendations
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
import pickle
from typing import List, Tuple, Dict
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VisualSimilarityModel:
    """Visual similarity using ResNet-50 embeddings"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize visual similarity model"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.visual_config = self.config['visual']
        self.data_config = self.config['data']
        self.model_config = self.config['models']
        
        self.visual_features = None
        self.item_embeddings = None
        self.item_to_idx = {}
        self.idx_to_item = {}
        self.similarity_matrix = None
        
    def load_visual_features(self):
        """Load visual features"""
        logger.info("Loading visual features...")
        
        intermediate_dir = Path(self.data_config['intermediate_dir'])
        visual_path = intermediate_dir / 'visual_features.pkl'
        
        if not visual_path.exists():
            logger.warning(f"Visual features not found: {visual_path}")
            return False
        
        with open(visual_path, 'rb') as f:
            self.visual_features = pickle.load(f)
        
        logger.info(f"Loaded visual features for {len(self.visual_features)} items")
        
        # Build mappings
        self._build_mappings()
        
        # Create embedding matrix
        self._create_embedding_matrix()
        
        return True
    
    def _build_mappings(self):
        """Build item to index mappings"""
        items = list(self.visual_features.keys())
        self.item_to_idx = {item: idx for idx, item in enumerate(items)}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
    
    def _create_embedding_matrix(self):
        """Create matrix from visual embeddings"""
        n_items = len(self.visual_features)
        embedding_size = len(next(iter(self.visual_features.values())))
        
        self.item_embeddings = np.zeros((n_items, embedding_size))
        
        for item_id, features in self.visual_features.items():
            idx = self.item_to_idx[item_id]
            self.item_embeddings[idx] = features
        
        logger.info(f"Created embedding matrix: {self.item_embeddings.shape}")
    
    def compute_visual_similarity(self):
        """Compute visual similarity matrix"""
        logger.info("Computing visual similarity matrix...")
        
        if self.item_embeddings is None:
            raise ValueError("Visual embeddings not loaded")
        
        # Compute cosine similarity
        self.similarity_matrix = cosine_similarity(self.item_embeddings)
        
        logger.info(f"Similarity matrix shape: {self.similarity_matrix.shape}")
    
    def get_similar_items(self, item_id: str, n: int = 10) -> List[Tuple[str, float]]:
        """Find visually similar items"""
        if self.similarity_matrix is None:
            raise ValueError("Similarity matrix not computed")
        
        if item_id not in self.item_to_idx:
            logger.warning(f"Item {item_id} not found in visual features")
            return []
        
        # Get item index
        item_idx = self.item_to_idx[item_id]
        
        # Get similarity scores
        similarities = self.similarity_matrix[item_idx]
        
        # Sort by similarity (excluding the item itself)
        similar_indices = np.argsort(similarities)[::-1][1:n+1]
        
        # Convert to item IDs with scores
        similar_items = [
            (self.idx_to_item[idx], float(similarities[idx]))
            for idx in similar_indices
        ]
        
        return similar_items
    
    def recommend_items(self, user_history: List[str], n: int = 10) -> List[Tuple[str, float]]:
        """Recommend items based on visual similarity to user's history"""
        if self.similarity_matrix is None:
            raise ValueError("Similarity matrix not computed")
        
        # Get valid items from history
        valid_history = [item for item in user_history if item in self.item_to_idx]
        
        if not valid_history:
            logger.warning("No valid history items with visual features")
            return []
        
        # Aggregate similarity scores
        scores = np.zeros(len(self.item_to_idx))
        
        for item in valid_history:
            item_idx = self.item_to_idx[item]
            scores += self.similarity_matrix[item_idx]
        
        # Average scores
        scores /= len(valid_history)
        
        # Remove items already in history
        history_indices = [self.item_to_idx[item] for item in valid_history]
        scores[history_indices] = -np.inf
        
        # Get top N items
        top_indices = np.argsort(scores)[::-1][:n]
        
        recommendations = [
            (self.idx_to_item[idx], float(scores[idx]))
            for idx in top_indices
        ]
        
        return recommendations
    
    def get_embedding(self, item_id: str) -> np.ndarray:
        """Get visual embedding for an item"""
        if item_id in self.visual_features:
            return self.visual_features[item_id]
        return None
    
    def find_similar_by_embedding(self, embedding: np.ndarray, 
                                  n: int = 10) -> List[Tuple[str, float]]:
        """Find similar items given an embedding vector"""
        if self.item_embeddings is None:
            raise ValueError("Visual embeddings not loaded")
        
        # Compute similarity with all items
        embedding = embedding.reshape(1, -1)
        similarities = cosine_similarity(embedding, self.item_embeddings)[0]
        
        # Get top N
        top_indices = np.argsort(similarities)[::-1][:n]
        
        similar_items = [
            (self.idx_to_item[idx], float(similarities[idx]))
            for idx in top_indices
        ]
        
        return similar_items
    
    def cluster_items(self, n_clusters: int = 10) -> Dict[int, List[str]]:
        """Cluster items based on visual similarity"""
        if self.item_embeddings is None:
            raise ValueError("Visual embeddings not loaded")
        
        from sklearn.cluster import KMeans
        
        logger.info(f"Clustering items into {n_clusters} clusters...")
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(self.item_embeddings)
        
        # Group items by cluster
        clusters = {}
        for idx, label in enumerate(cluster_labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(self.idx_to_item[idx])
        
        logger.info(f"Created {len(clusters)} clusters")
        
        return clusters
    
    def explain_visual_recommendation(self, user_history: List[str], 
                                      recommended_item: str) -> List[str]:
        """Explain visual recommendation"""
        explanations = []
        
        if recommended_item not in self.item_to_idx:
            return ["Visual information not available"]
        
        # Find most visually similar items in history
        similarities = []
        for hist_item in user_history:
            if hist_item in self.item_to_idx:
                hist_idx = self.item_to_idx[hist_item]
                rec_idx = self.item_to_idx[recommended_item]
                sim = self.similarity_matrix[hist_idx, rec_idx]
                similarities.append((hist_item, sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Create explanations
        if similarities:
            top_sim = similarities[0]
            explanations.append(
                f"Visually similar to items you've viewed (similarity: {top_sim[1]:.2f})"
            )
        
        return explanations if explanations else ["Based on visual preferences"]
    
    def save_model(self):
        """Save visual similarity model"""
        logger.info("Saving visual similarity model...")
        
        model_dir = Path(self.model_config['save_dir'])
        model_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = Path(self.model_config['visual_model'])
        
        with open(model_path, 'wb') as f:
            pickle.dump({
                'similarity_matrix': self.similarity_matrix,
                'item_embeddings': self.item_embeddings,
                'item_to_idx': self.item_to_idx,
                'idx_to_item': self.idx_to_item,
            }, f)
        
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self):
        """Load visual similarity model"""
        logger.info("Loading visual similarity model...")
        
        model_path = Path(self.model_config['visual_model'])
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            saved_data = pickle.load(f)
            self.similarity_matrix = saved_data['similarity_matrix']
            self.item_embeddings = saved_data['item_embeddings']
            self.item_to_idx = saved_data['item_to_idx']
            self.idx_to_item = saved_data['idx_to_item']
        
        # Reconstruct visual_features dict
        self.visual_features = {
            item_id: self.item_embeddings[idx]
            for item_id, idx in self.item_to_idx.items()
        }
        
        logger.info("Model loaded successfully")


def train_visual_model(config_path: str = "config/config.yaml"):
    """Train and save visual similarity model"""
    logger.info("="*50)
    logger.info("Training Visual Similarity Model")
    logger.info("="*50)
    
    # Initialize model
    visual_model = VisualSimilarityModel(config_path)
    
    # Load visual features
    if not visual_model.load_visual_features():
        logger.warning("Visual features not available. Skipping visual model training.")
        return None
    
    # Compute similarity
    visual_model.compute_visual_similarity()
    
    # Save model
    visual_model.save_model()
    
    logger.info("="*50)
    logger.info("Visual Similarity Model Training Complete!")
    logger.info("="*50)
    
    return visual_model


if __name__ == "__main__":
    train_visual_model()
