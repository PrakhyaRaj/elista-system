"""
Collaborative Filtering Model
Implements Matrix Factorization using SVD (Surprise library)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
import pickle
from typing import List, Tuple, Dict

from surprise import SVD, Dataset, Reader
from surprise.model_selection import cross_validate
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CollaborativeFilteringModel:
    """Collaborative Filtering using Matrix Factorization (SVD)"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize collaborative filtering model"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.cf_config = self.config['collaborative']
        self.data_config = self.config['data']
        self.model_config = self.config['models']
        
        self.model = None
        self.trainset = None
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load training and test data"""
        logger.info("Loading data for collaborative filtering...")
        
        processed_dir = Path(self.data_config['processed_dir'])
        
        train_df = pd.read_csv(processed_dir / 'train.csv')
        test_df = pd.read_csv(processed_dir / 'test.csv')
        
        logger.info(f"Loaded {len(train_df)} training samples, {len(test_df)} test samples")
        
        return train_df, test_df
    
    def prepare_surprise_data(self, df: pd.DataFrame) -> Dataset:
        """Prepare data for Surprise library"""
        # Define rating scale
        reader = Reader(rating_scale=(1, 5))
        
        # Load data from dataframe
        data = Dataset.load_from_df(df[['user_id', 'item_id', 'rating']], reader)
        
        return data
    
    def train(self, train_df: pd.DataFrame):
        """Train SVD model"""
        logger.info("Training Collaborative Filtering (SVD) model...")
        
        # Prepare data
        data = self.prepare_surprise_data(train_df)
        self.trainset = data.build_full_trainset()
        
        # Initialize SVD model
        self.model = SVD(
            n_factors=self.cf_config['n_factors'],
            n_epochs=self.cf_config['n_epochs'],
            lr_all=self.cf_config['lr_all'],
            reg_all=self.cf_config['reg_all'],
            verbose=True
        )
        
        # Train model
        self.model.fit(self.trainset)
        
        logger.info("Collaborative Filtering model trained successfully")
    
    def predict(self, user_id: str, item_id: str) -> float:
        """Predict rating for a user-item pair"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        prediction = self.model.predict(user_id, item_id)
        return prediction.est
    
    def recommend_items(self, user_id: str, n: int = 10, 
                       candidate_items: List[str] = None) -> List[Tuple[str, float]]:
        """Recommend top N items for a user with popularity fallback for cold users"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Get all items if no candidates specified
        if candidate_items is None:
            # all_items() returns just integers (internal item IDs)
            candidate_items = list(range(self.trainset.n_items))
            # Convert internal ids to raw ids
            candidate_items = [self.trainset.to_raw_iid(iid) for iid in candidate_items]
        
        # Check if user exists in training set
        is_known_user = False
        try:
            self.trainset.to_inner_uid(user_id)
            is_known_user = True
        except:
            pass
        
        # Get items already rated by user
        user_items = set()
        if is_known_user:
            try:
                user_items = set([iid for (iid, _) in self.trainset.ur[self.trainset.to_inner_uid(user_id)]])
                user_items = set([self.trainset.to_raw_iid(iid) for iid in user_items])
            except:
                pass
        
        # Filter out already rated items
        candidate_items = [item for item in candidate_items if item not in user_items]
        
        # Predict ratings for all candidate items
        predictions = []
        for item_id in candidate_items:
            pred_rating = self.predict(user_id, item_id)
            predictions.append((item_id, pred_rating))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        # For unknown users, blend with popularity to improve cold-start
        if not is_known_user and len(predictions) > 0:
            # Get item popularity (number of ratings)
            item_popularity = {}
            for iid in range(self.trainset.n_items):
                raw_iid = self.trainset.to_raw_iid(iid)
                item_popularity[raw_iid] = len(self.trainset.ir[iid])
            
            # Re-score with popularity blend (70% predicted, 30% popularity)
            max_pop = max(item_popularity.values()) if item_popularity else 1
            predictions = [
                (item_id, 0.7 * score + 0.3 * (item_popularity.get(item_id, 0) / max_pop * 5))
                for item_id, score in predictions
            ]
            predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:n]
    
    def get_similar_items(self, item_id: str, n: int = 10) -> List[Tuple[str, float]]:
        """Find similar items based on latent factors"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        try:
            # Get item's latent factor
            inner_id = self.trainset.to_inner_iid(item_id)
            item_factor = self.model.qi[inner_id]
            
            # Compute similarity with all items
            similarities = []
            for iid in range(self.trainset.n_items):
                if iid != inner_id:
                    other_factor = self.model.qi[iid]
                    # Cosine similarity
                    similarity = np.dot(item_factor, other_factor) / (
                        np.linalg.norm(item_factor) * np.linalg.norm(other_factor)
                    )
                    similarities.append((self.trainset.to_raw_iid(iid), similarity))
            
            # Sort by similarity
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            return similarities[:n]
        except:
            logger.warning(f"Could not find similar items for {item_id}")
            return []
    
    def get_user_preferences(self, user_id: str) -> Dict[str, float]:
        """Get user's latent preferences"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        try:
            inner_id = self.trainset.to_inner_uid(user_id)
            user_factors = self.model.pu[inner_id]
            
            return {
                'factors': user_factors,
                'bias': self.model.bu[inner_id]
            }
        except:
            return None
    
    def save_model(self):
        """Save trained model"""
        logger.info("Saving collaborative filtering model...")
        
        model_dir = Path(self.model_config['save_dir'])
        model_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = Path(self.model_config['collaborative_model'])
        
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'trainset': self.trainset
            }, f)
        
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self):
        """Load trained model"""
        logger.info("Loading collaborative filtering model...")
        
        model_path = Path(self.model_config['collaborative_model'])
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            saved_data = pickle.load(f)
            self.model = saved_data['model']
            self.trainset = saved_data['trainset']
        
        logger.info("Model loaded successfully")
    
    def cross_validate(self, train_df: pd.DataFrame, cv: int = 5):
        """Perform cross-validation"""
        logger.info(f"Performing {cv}-fold cross-validation...")
        
        data = self.prepare_surprise_data(train_df)
        
        # Create model for CV
        model = SVD(
            n_factors=self.cf_config['n_factors'],
            n_epochs=self.cf_config['n_epochs'],
            lr_all=self.cf_config['lr_all'],
            reg_all=self.cf_config['reg_all']
        )
        
        # Cross-validate
        results = cross_validate(model, data, measures=['RMSE', 'MAE'], cv=cv, verbose=True)
        
        logger.info(f"Average RMSE: {results['test_rmse'].mean():.4f}")
        logger.info(f"Average MAE: {results['test_mae'].mean():.4f}")
        
        return results


def train_collaborative_model(config_path: str = "config/config.yaml"):
    """Train and save collaborative filtering model"""
    logger.info("="*50)
    logger.info("Training Collaborative Filtering Model")
    logger.info("="*50)
    
    # Initialize model
    cf_model = CollaborativeFilteringModel(config_path)
    
    # Load data
    train_df, test_df = cf_model.load_data()
    
    # Train model
    cf_model.train(train_df)
    
    # Save model
    cf_model.save_model()
    
    logger.info("="*50)
    logger.info("Collaborative Filtering Model Training Complete!")
    logger.info("="*50)
    
    return cf_model


if __name__ == "__main__":
    train_collaborative_model()
