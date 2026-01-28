"""
Hybrid Ensemble System
Combines collaborative, content-based, and visual similarity models
Provides weighted ensemble recommendations with explainability
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
import json
from typing import List, Tuple, Dict
from collections import defaultdict

from src.models.collaborative_filtering import CollaborativeFilteringModel
from src.models.content_based import ContentBasedModel
from src.models.visual_similarity import VisualSimilarityModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridEnsemble:
    """Hybrid recommendation ensemble combining multiple models"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize hybrid ensemble"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.ensemble_config = self.config['ensemble']
        self.model_config = self.config['models']
        self.explainability_config = self.config['explainability']
        
        # Initialize models
        self.cf_model = None
        self.content_model = None
        self.visual_model = None
        
        # Weights
        self.weights = {
            'collaborative': self.ensemble_config['collaborative_weight'],
            'content': self.ensemble_config['content_weight'],
            'visual': self.ensemble_config['visual_weight']
        }
        
        # Load models
        self.load_models()
    
    def load_models(self):
        """Load all trained models"""
        logger.info("Loading ensemble models...")
        
        try:
            import time
            start = time.time()
            self.cf_model = CollaborativeFilteringModel()
            self.cf_model.load_model()
            logger.info(f"✓ Collaborative model loaded in {time.time()-start:.2f}s")
        except Exception as e:
            logger.warning(f"Could not load collaborative model: {e}")
        
        try:
            start = time.time()
            self.content_model = ContentBasedModel()
            self.content_model.load_model()
            logger.info(f"✓ Content-based model loaded in {time.time()-start:.2f}s")
        except Exception as e:
            logger.warning(f"Could not load content-based model: {e}")
        
        try:
            start = time.time()
            self.visual_model = VisualSimilarityModel()
            self.visual_model.load_model()
            logger.info(f"✓ Visual model loaded in {time.time()-start:.2f}s")
        except Exception as e:
            logger.warning(f"Could not load visual model: {e}")
        
        logger.info("All models loaded successfully!")
    
    def normalize_scores(self, scores: List[Tuple[str, float]], 
                        method: str = 'min-max') -> List[Tuple[str, float]]:
        """Normalize recommendation scores"""
        if not scores:
            return scores
        
        values = [score for _, score in scores]
        
        if method == 'min-max':
            min_val = min(values)
            max_val = max(values)
            
            if max_val == min_val:
                normalized = [(item, 1.0) for item, _ in scores]
            else:
                normalized = [
                    (item, (score - min_val) / (max_val - min_val))
                    for item, score in scores
                ]
        elif method == 'z-score':
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            if std_val == 0:
                normalized = [(item, 0.0) for item, _ in scores]
            else:
                normalized = [
                    (item, (score - mean_val) / std_val)
                    for item, score in scores
                ]
        else:
            normalized = scores
        
        return normalized
    
    def get_user_history(self, user_id: str) -> List[str]:
        """Get user's interaction history"""
        try:
            processed_dir = Path(self.config['data']['processed_dir'])
            train_df = pd.read_csv(processed_dir / 'train.csv')
            
            user_items = train_df[train_df['user_id'] == user_id]['item_id'].tolist()
            return user_items
        except Exception as e:
            logger.warning(f"Could not get user history: {e}")
            return []
    
    def recommend(self, user_id: str, n: int = 10, 
                 return_explanations: bool = True) -> List[Dict]:
        """Generate hybrid recommendations with explanations"""
        logger.info(f"Generating recommendations for user {user_id}...")
        
        # Get user history
        user_history = self.get_user_history(user_id)
        
        # Collect recommendations from all models
        all_recommendations = defaultdict(lambda: {'scores': {}, 'sources': []})
        
        # Collaborative Filtering
        if self.cf_model is not None:
            try:
                cf_recs = self.cf_model.recommend_items(user_id, n=n*3)
                if not cf_recs:
                    logger.warning(f"CF returned no recommendations for user {user_id}")
                elif not isinstance(cf_recs, list):
                    logger.warning(f"CF returned invalid format: {type(cf_recs)}")
                elif len(cf_recs) > 0 and not isinstance(cf_recs[0], tuple):
                    logger.warning(f"CF returned invalid recommendation format: {type(cf_recs[0])} - {cf_recs[:3]}")
                else:
                    cf_recs = self.normalize_scores(cf_recs, self.ensemble_config['normalization'])
                    
                    for item, score in cf_recs:
                        all_recommendations[item]['scores']['collaborative'] = score
                        all_recommendations[item]['sources'].append('collaborative')
                    
                    logger.info(f"✓ Got {len(cf_recs)} recommendations from CF")
            except Exception as e:
                import traceback
                logger.warning(f"CF recommendations failed: {e}\n{traceback.format_exc()}")
        
        # Content-Based
        if self.content_model is not None and user_history:
            try:
                cb_recs = self.content_model.recommend_items(user_id, user_history, n=n*3)
                cb_recs = self.normalize_scores(cb_recs, self.ensemble_config['normalization'])
                
                for item, score in cb_recs:
                    all_recommendations[item]['scores']['content'] = score
                    all_recommendations[item]['sources'].append('content')
                
                logger.info(f"✓ Got {len(cb_recs)} recommendations from Content-Based")
            except Exception as e:
                logger.warning(f"Content-based recommendations failed: {e}")
        
        # Visual Similarity
        if self.visual_model is not None and user_history:
            try:
                visual_recs = self.visual_model.recommend_items(user_history, n=n*3)
                visual_recs = self.normalize_scores(visual_recs, self.ensemble_config['normalization'])
                
                for item, score in visual_recs:
                    all_recommendations[item]['scores']['visual'] = score
                    all_recommendations[item]['sources'].append('visual')
                
                logger.info(f"✓ Got {len(visual_recs)} recommendations from Visual")
            except Exception as e:
                logger.warning(f"Visual recommendations failed: {e}")
        
        # Compute weighted ensemble scores
        final_recommendations = []
        
        for item, data in all_recommendations.items():
            # Calculate weighted score
            weighted_score = 0.0
            total_weight = 0.0
            
            for model_name, weight in self.weights.items():
                if model_name in data['scores']:
                    weighted_score += weight * data['scores'][model_name]
                    total_weight += weight
            
            if total_weight > 0:
                weighted_score /= total_weight
            
            # Diversity bonus: boost items recommended by multiple models
            num_sources = len(data['sources'])
            if num_sources > 1:
                diversity_boost = 0.05 * (num_sources - 1)  # 5% boost per additional source
                weighted_score = min(1.0, weighted_score * (1 + diversity_boost))
            
            # Get explanations
            explanations = []
            if return_explanations and self.explainability_config['enable']:
                explanations = self.explain_recommendation(
                    user_id, item, user_history, data['sources']
                )
            
            # Get item info
            item_info = self.get_item_info(item)
            
            final_recommendations.append({
                'item_id': item,
                'score': weighted_score,
                'sources': data['sources'],
                'model_scores': data['scores'],
                'explanations': explanations,
                'item_info': item_info
            })
        
        # Sort by score
        final_recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        # Apply diversity-aware re-ranking for top 2*n candidates
        if len(final_recommendations) > n:
            final_recommendations = self._diversify_recommendations(final_recommendations[:n*2], n)
        
        # Return top N
        return final_recommendations[:n]
    
    def _diversify_recommendations(self, candidates: List[dict], n: int) -> List[dict]:
        """Apply MMR-style diversity to recommendations"""
        if not candidates:
            return candidates
        
        selected = [candidates[0]]  # Start with top recommendation
        remaining = candidates[1:]
        
        while len(selected) < n and remaining:
            # Calculate MMR score: λ * relevance - (1-λ) * max_similarity_to_selected
            lambda_param = 0.7  # Balance relevance vs diversity
            best_idx = 0
            best_score = -float('inf')
            
            for idx, candidate in enumerate(remaining):
                relevance = candidate['score']
                
                # Simple category-based diversity (if available)
                max_similarity = 0.0
                for selected_item in selected:
                    # If same sources, higher similarity
                    common_sources = len(set(candidate['sources']) & set(selected_item['sources']))
                    total_sources = len(set(candidate['sources']) | set(selected_item['sources']))
                    similarity = common_sources / total_sources if total_sources > 0 else 0
                    max_similarity = max(max_similarity, similarity)
                
                mmr_score = lambda_param * relevance - (1 - lambda_param) * max_similarity
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            
            selected.append(remaining.pop(best_idx))
        
        return selected
    
    def explain_recommendation(self, user_id: str, item_id: str, 
                              user_history: List[str], 
                              sources: List[str]) -> List[str]:
        """Generate explanations for a recommendation"""
        explanations = []
        max_reasons = self.explainability_config['max_reasons']
        
        # Collaborative filtering explanation
        if 'collaborative' in sources and self.cf_model is not None:
            # Add variation to avoid repetition
            import random
            cf_explanations = [
                "Users with similar preferences also liked this item",
                "Popular among users with similar tastes to yours",
                "Recommended based on collaborative filtering patterns",
                "Users who enjoyed items you liked also purchased this"
            ]
            explanations.append(random.choice(cf_explanations))
        
        # Content-based explanation
        if 'content' in sources and self.content_model is not None:
            try:
                cb_exp = self.content_model.explain_recommendation(user_history, item_id)
                explanations.extend(cb_exp[:1])
            except:
                pass
        
        # Visual explanation
        if 'visual' in sources and self.visual_model is not None:
            try:
                visual_exp = self.visual_model.explain_visual_recommendation(
                    user_history, item_id
                )
                explanations.extend(visual_exp[:1])
            except:
                pass
        
        # Limit to max reasons
        return explanations[:max_reasons]
    
    def get_item_info(self, item_id: str) -> Dict:
        """Get item information from content model"""
        if self.content_model is not None:
            return self.content_model.get_item_info(item_id)
        return {}
    
    def get_similar_items(self, item_id: str, n: int = 10) -> List[Dict]:
        """Get similar items using ensemble"""
        all_similar = defaultdict(lambda: {'scores': {}, 'sources': []})
        
        # CF similar items
        if self.cf_model is not None:
            try:
                cf_similar = self.cf_model.get_similar_items(item_id, n=n*2)
                cf_similar = self.normalize_scores(cf_similar)
                
                for item, score in cf_similar:
                    all_similar[item]['scores']['collaborative'] = score
                    all_similar[item]['sources'].append('collaborative')
            except:
                pass
        
        # Content-based similar
        if self.content_model is not None:
            try:
                cb_similar = self.content_model.get_similar_items(item_id, n=n*2)
                cb_similar = self.normalize_scores(cb_similar)
                
                for item, score in cb_similar:
                    all_similar[item]['scores']['content'] = score
                    all_similar[item]['sources'].append('content')
            except:
                pass
        
        # Visual similar
        if self.visual_model is not None:
            try:
                visual_similar = self.visual_model.get_similar_items(item_id, n=n*2)
                visual_similar = self.normalize_scores(visual_similar)
                
                for item, score in visual_similar:
                    all_similar[item]['scores']['visual'] = score
                    all_similar[item]['sources'].append('visual')
            except:
                pass
        
        # Compute weighted scores
        similar_items = []
        
        for item, data in all_similar.items():
            weighted_score = 0.0
            total_weight = 0.0
            
            for model_name, weight in self.weights.items():
                if model_name in data['scores']:
                    weighted_score += weight * data['scores'][model_name]
                    total_weight += weight
            
            if total_weight > 0:
                weighted_score /= total_weight
            
            similar_items.append({
                'item_id': item,
                'score': weighted_score,
                'sources': data['sources'],
                'item_info': self.get_item_info(item)
            })
        
        # Sort and return top N
        similar_items.sort(key=lambda x: x['score'], reverse=True)
        return similar_items[:n]
    
    def update_weights(self, new_weights: Dict[str, float]):
        """Update model weights"""
        self.weights.update(new_weights)
        
        # Normalize weights to sum to 1
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v/total for k, v in self.weights.items()}
        
        # Save updated weights
        self.save_weights()
        
        logger.info(f"Updated weights: {self.weights}")
    
    def save_weights(self):
        """Save ensemble weights"""
        weights_path = Path(self.model_config['ensemble_weights'])
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(weights_path, 'w') as f:
            json.dump(self.weights, f, indent=2)
        
        logger.info(f"Weights saved to {weights_path}")
    
    def load_weights(self):
        """Load saved ensemble weights"""
        weights_path = Path(self.model_config['ensemble_weights'])
        
        if weights_path.exists():
            with open(weights_path, 'r') as f:
                self.weights = json.load(f)
            logger.info(f"Loaded weights: {self.weights}")


if __name__ == "__main__":
    ensemble = HybridEnsemble()
    
    # Example: Get recommendations for a user
    user_id = "A1"  # Replace with actual user ID
    recommendations = ensemble.recommend(user_id, n=10)
    
    print("\nTop 10 Recommendations:")
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec['item_info'].get('title', rec['item_id'])}")
        print(f"   Score: {rec['score']:.3f}")
        print(f"   Sources: {', '.join(rec['sources'])}")
        if rec['explanations']:
            print(f"   Why: {rec['explanations'][0]}")
