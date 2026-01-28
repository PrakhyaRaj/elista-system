"""
Evaluation Module
Evaluates recommendation system using multiple metrics:
- Precision@K
- Recall@K
- NDCG@K
- F1-Score
- Hit Rate
- Mean Average Precision (MAP)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
from typing import List, Dict, Tuple
from collections import defaultdict
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendationEvaluator:
    """Evaluates recommendation system performance with dual dataset support"""
    
    def __init__(self, config_path: str = "config/config.yaml", dataset: str = None):
        """Initialize evaluator
        
        Args:
            config_path: Path to configuration file
            dataset: Dataset name ('electronics' or 'books'). If None, uses active_dataset
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.eval_config = self.config['evaluation']
        self.data_config = self.config['data']
        
        # Determine which dataset to use
        self.dataset_name = dataset or self.data_config.get('active_dataset', 'electronics')
        self.dataset_config = self.data_config['datasets'][self.dataset_name]
        
        logger.info(f"Evaluator initialized for: {self.dataset_name.upper()}")
        
        self.test_df = None
        self.train_df = None
        
        self.load_data()
    
    def load_data(self):
        """Load test data"""
        logger.info("Loading data for evaluation...")
        
        processed_dir = Path(self.data_config['processed_dir'])
        
        test_path = processed_dir / 'test.csv'
        if test_path.exists():
            self.test_df = pd.read_csv(test_path)
            logger.info(f"Loaded {len(self.test_df)} test samples")
        
        train_path = processed_dir / 'train.csv'
        if train_path.exists():
            self.train_df = pd.read_csv(train_path)
    
    def get_user_relevant_items(self, user_id: str, 
                                min_rating: float = 4.0) -> List[str]:
        """Get relevant items for a user from test set"""
        if self.test_df is None:
            return []
        
        user_test = self.test_df[
            (self.test_df['user_id'] == user_id) & 
            (self.test_df['rating'] >= min_rating)
        ]
        
        return user_test['item_id'].tolist()
    
    def precision_at_k(self, recommended: List[str], 
                      relevant: List[str], k: int) -> float:
        """Calculate Precision@K"""
        if k == 0:
            return 0.0
        
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        hits = len([item for item in recommended_k if item in relevant_set])
        
        return hits / k
    
    def recall_at_k(self, recommended: List[str], 
                   relevant: List[str], k: int) -> float:
        """Calculate Recall@K"""
        if len(relevant) == 0:
            return 0.0
        
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        hits = len([item for item in recommended_k if item in relevant_set])
        
        return hits / len(relevant)
    
    def f1_score_at_k(self, recommended: List[str], 
                     relevant: List[str], k: int) -> float:
        """Calculate F1-Score@K"""
        precision = self.precision_at_k(recommended, relevant, k)
        recall = self.recall_at_k(recommended, relevant, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    def ndcg_at_k(self, recommended: List[str], 
                 relevant: List[str], k: int) -> float:
        """Calculate NDCG@K (Normalized Discounted Cumulative Gain)"""
        if k == 0 or len(relevant) == 0:
            return 0.0
        
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        # DCG
        dcg = 0.0
        for i, item in enumerate(recommended_k):
            if item in relevant_set:
                # rel = 1 for relevant items
                dcg += 1.0 / np.log2(i + 2)  # i+2 because i starts at 0
        
        # IDCG (Ideal DCG)
        idcg = 0.0
        for i in range(min(len(relevant), k)):
            idcg += 1.0 / np.log2(i + 2)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def hit_rate_at_k(self, recommended: List[str], 
                     relevant: List[str], k: int) -> float:
        """Calculate Hit Rate@K"""
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        # Hit if at least one recommended item is relevant
        return 1.0 if any(item in relevant_set for item in recommended_k) else 0.0
    
    def mae(self, predicted_ratings: Dict[str, float], 
           actual_ratings: Dict[str, float]) -> float:
        """Calculate Mean Absolute Error
        
        Args:
            predicted_ratings: Dict mapping item_id -> predicted rating
            actual_ratings: Dict mapping item_id -> actual rating
        
        Returns:
            MAE score (lower is better, 0-5 scale)
        """
        if not predicted_ratings or not actual_ratings:
            return 0.0
        
        common_items = set(predicted_ratings.keys()) & set(actual_ratings.keys())
        
        if len(common_items) == 0:
            return 0.0
        
        errors = [abs(predicted_ratings[item] - actual_ratings[item]) 
                 for item in common_items]
        
        return np.mean(errors)
    
    def rmse(self, predicted_ratings: Dict[str, float], 
            actual_ratings: Dict[str, float]) -> float:
        """Calculate Root Mean Squared Error
        
        Args:
            predicted_ratings: Dict mapping item_id -> predicted rating
            actual_ratings: Dict mapping item_id -> actual rating
        
        Returns:
            RMSE score (lower is better, 0-5 scale)
        """
        if not predicted_ratings or not actual_ratings:
            return 0.0
        
        common_items = set(predicted_ratings.keys()) & set(actual_ratings.keys())
        
        if len(common_items) == 0:
            return 0.0
        
        squared_errors = [(predicted_ratings[item] - actual_ratings[item])**2 
                         for item in common_items]
        
        return np.sqrt(np.mean(squared_errors))
    
    def average_precision(self, recommended: List[str], 
                         relevant: List[str]) -> float:
        """Calculate Average Precision"""
        if len(relevant) == 0:
            return 0.0
        
        relevant_set = set(relevant)
        score = 0.0
        num_hits = 0.0
        
        for i, item in enumerate(recommended):
            if item in relevant_set:
                num_hits += 1.0
                score += num_hits / (i + 1.0)
        
        if num_hits == 0:
            return 0.0
        
        return score / min(len(relevant), len(recommended))
    
    def evaluate_user(self, user_id: str, recommended: List[str], 
                     k_values: List[int] = None,
                     include_diversity: bool = True) -> Dict:
        """Evaluate recommendations for a single user"""
        if k_values is None:
            k_values = self.eval_config['k_values']
        
        relevant = self.get_user_relevant_items(user_id)
        
        if len(relevant) == 0:
            return None
        
        metrics = {}
        
        # Ranking metrics
        for k in k_values:
            metrics[f'precision@{k}'] = self.precision_at_k(recommended, relevant, k)
            metrics[f'recall@{k}'] = self.recall_at_k(recommended, relevant, k)
            metrics[f'ndcg@{k}'] = self.ndcg_at_k(recommended, relevant, k)
            metrics[f'f1@{k}'] = self.f1_score_at_k(recommended, relevant, k)
            metrics[f'hit_rate@{k}'] = self.hit_rate_at_k(recommended, relevant, k)
        
        metrics['map'] = self.average_precision(recommended, relevant)
        
        # Diversity & Novelty metrics
        if include_diversity and len(recommended) > 0:
            item_popularity = self.calculate_item_popularity()
            
            # Novelty
            metrics['novelty'] = self.novelty(recommended[:10], item_popularity)
            
            # Intra-list diversity
            metrics['diversity'] = self.intra_list_diversity(recommended[:10])
        
        return metrics
    
    def evaluate_model(self, model, k_values: List[int] = None, 
                      sample_users: int = None) -> Dict:
        """Evaluate model on test set"""
        logger.info("="*50)
        logger.info("Starting Model Evaluation")
        logger.info("="*50)
        
        if k_values is None:
            k_values = self.eval_config['k_values']
        
        if self.test_df is None:
            raise ValueError("Test data not loaded")
        
        # Get unique test users
        test_users = self.test_df['user_id'].unique()
        
        if sample_users is not None:
            test_users = np.random.choice(test_users, 
                                         min(sample_users, len(test_users)), 
                                         replace=False)
        
        logger.info(f"Evaluating on {len(test_users)} users")
        
        # Collect metrics for all users
        all_metrics = defaultdict(list)
        
        for i, user_id in enumerate(test_users):
            if (i + 1) % 100 == 0:
                logger.info(f"Evaluated {i+1}/{len(test_users)} users")
            
            try:
                # Get recommendations
                max_k = max(k_values)
                recommendations = model.recommend(user_id, n=max_k, 
                                                return_explanations=False)
                
                # Extract item IDs
                recommended_items = [rec['item_id'] for rec in recommendations]
                
                # Evaluate
                user_metrics = self.evaluate_user(user_id, recommended_items, k_values)
                
                if user_metrics:
                    for metric_name, value in user_metrics.items():
                        all_metrics[metric_name].append(value)
            
            except Exception as e:
                logger.warning(f"Could not evaluate user {user_id}: {e}")
                continue
        
        # Compute average metrics
        avg_metrics = {}
        for metric_name, values in all_metrics.items():
            avg_metrics[metric_name] = np.mean(values)
            avg_metrics[f'{metric_name}_std'] = np.std(values)
        
        # Calculate catalog-level coverage
        all_recommended = []
        for user_id in test_users[:100]:  # Sample for coverage
            try:
                recs = model.recommend(user_id, n=10, return_explanations=False)
                all_recommended.append([rec['item_id'] for rec in recs])
            except:
                pass
        
        if all_recommended:
            avg_metrics['coverage'] = self.coverage(all_recommended)
        
        # Log results
        logger.info("\n" + "="*60)
        logger.info("COMPREHENSIVE EVALUATION RESULTS")
        logger.info("="*60)
        
        logger.info("\n📊 RANKING METRICS:")
        for k in k_values:
            logger.info(f"\n  @ K={k}:")
            logger.info(f"    Precision: {avg_metrics[f'precision@{k}']:.4f} ± {avg_metrics[f'precision@{k}_std']:.4f}")
            logger.info(f"    Recall:    {avg_metrics[f'recall@{k}']:.4f} ± {avg_metrics[f'recall@{k}_std']:.4f}")
            logger.info(f"    NDCG:      {avg_metrics[f'ndcg@{k}']:.4f} ± {avg_metrics[f'ndcg@{k}_std']:.4f}")
            logger.info(f"    F1-Score:  {avg_metrics[f'f1@{k}']:.4f} ± {avg_metrics[f'f1@{k}_std']:.4f}")
            logger.info(f"    Hit Rate:  {avg_metrics[f'hit_rate@{k}']:.4f} ± {avg_metrics[f'hit_rate@{k}_std']:.4f}")
        
        logger.info(f"\n  MAP (Mean Average Precision): {avg_metrics['map']:.4f} ± {avg_metrics['map_std']:.4f}")
        
        logger.info("\n🎯 DIVERSITY & NOVELTY METRICS:")
        if 'diversity' in avg_metrics:
            logger.info(f"  Diversity (Intra-list): {avg_metrics['diversity']:.4f} ± {avg_metrics['diversity_std']:.4f}")
        if 'novelty' in avg_metrics:
            logger.info(f"  Novelty (Popularity):   {avg_metrics['novelty']:.4f} ± {avg_metrics['novelty_std']:.4f}")
        if 'coverage' in avg_metrics:
            logger.info(f"  Coverage (Catalog):     {avg_metrics['coverage']:.4f} ({avg_metrics['coverage']*100:.1f}%)")
        
        logger.info("\n" + "="*60)
        
        # Save results
        self.save_results(avg_metrics)
        
        # Update training summary with real metrics
        self._update_training_summary(avg_metrics)
        
        return avg_metrics
    
    def compare_models(self, models: Dict, k_values: List[int] = None) -> pd.DataFrame:
        """Compare multiple models"""
        logger.info("Comparing multiple models...")
        
        results = {}
        
        for model_name, model in models.items():
            logger.info(f"\nEvaluating {model_name}...")
            metrics = self.evaluate_model(model, k_values)
            results[model_name] = metrics
        
        # Create comparison dataframe
        comparison_df = pd.DataFrame(results).T
        
        # Save comparison
        self.save_comparison(comparison_df)
        
        return comparison_df
    
    def coverage(self, all_recommendations: List[List[str]]) -> float:
        """Calculate catalog coverage"""
        if self.train_df is None:
            return 0.0
        
        # Get all unique items in catalog
        catalog_items = set(self.train_df['item_id'].unique())
        
        # Get all recommended items
        recommended_items = set()
        for recs in all_recommendations:
            recommended_items.update(recs)
        
        coverage = len(recommended_items) / len(catalog_items)
        
        return coverage
    
    def diversity(self, recommendations: List[str], 
                 similarity_matrix: np.ndarray = None) -> float:
        """Calculate diversity of recommendations
        
        Measures how different recommended items are from each other.
        Higher diversity = more varied recommendations.
        
        Returns:
            Diversity score (0-1, higher is better)
        """
        if similarity_matrix is None or len(recommendations) < 2:
            return 0.0
        
        # Average pairwise dissimilarity
        total_dissimilarity = 0.0
        count = 0
        
        for i in range(len(recommendations)):
            for j in range(i + 1, len(recommendations)):
                # Dissimilarity = 1 - similarity
                dissimilarity = 1.0 - similarity_matrix[i, j]
                total_dissimilarity += dissimilarity
                count += 1
        
        if count == 0:
            return 0.0
        
        return total_dissimilarity / count
    
    def novelty(self, recommendations: List[str], 
               item_popularity: Dict[str, int] = None) -> float:
        """Calculate novelty (unexpectedness) of recommendations
        
        Measures how "surprising" recommendations are based on item popularity.
        Recommending unpopular items = higher novelty.
        
        Args:
            recommendations: List of recommended item IDs
            item_popularity: Dict mapping item_id -> popularity count
        
        Returns:
            Novelty score (0-1, higher = more novel/less popular items)
        """
        if not recommendations or item_popularity is None:
            return 0.0
        
        # Calculate item popularity distribution
        total_interactions = sum(item_popularity.values())
        
        if total_interactions == 0:
            return 0.0
        
        # Novelty = -log(popularity) / log(total_items)
        # Higher for unpopular items
        novelty_scores = []
        for item in recommendations:
            if item in item_popularity:
                pop = item_popularity[item]
                # Avoid log(0)
                if pop > 0:
                    # Normalize by total interactions
                    prob = pop / total_interactions
                    novelty_score = -np.log2(prob) / np.log2(total_interactions)
                    novelty_scores.append(novelty_score)
        
        if len(novelty_scores) == 0:
            return 0.0
        
        return np.mean(novelty_scores)
    
    def serendipity(self, recommendations: List[str], 
                   relevant: List[str],
                   expected_recommendations: List[str] = None) -> float:
        """Calculate serendipity of recommendations
        
        Measures recommendations that are both relevant AND unexpected.
        Serendipity = relevant but not obvious.
        
        Args:
            recommendations: List of recommended item IDs
            relevant: List of relevant (liked) item IDs
            expected_recommendations: List of "obvious" recommendations
        
        Returns:
            Serendipity score (0-1, higher = more surprising relevant items)
        """
        if not recommendations or not relevant:
            return 0.0
        
        relevant_set = set(relevant)
        
        if expected_recommendations is None:
            # If no expected recs provided, use popularity as proxy
            # This is a simplified version
            return 0.0
        
        expected_set = set(expected_recommendations)
        
        # Serendipitous items = relevant AND not expected
        serendipitous_items = [
            item for item in recommendations 
            if item in relevant_set and item not in expected_set
        ]
        
        # Normalize by number of recommendations
        if len(recommendations) == 0:
            return 0.0
        
        return len(serendipitous_items) / len(recommendations)
    
    def calculate_item_popularity(self) -> Dict[str, int]:
        """Calculate popularity (interaction count) for each item"""
        if self.train_df is None:
            return {}
        
        item_popularity = self.train_df['item_id'].value_counts().to_dict()
        return item_popularity
    
    def intra_list_diversity(self, recommendations: List[str]) -> float:
        """Calculate diversity within a single recommendation list
        
        Uses item popularity as a proxy for similarity.
        More varied popularity = higher diversity.
        
        Returns:
            Diversity score (0-1, higher is better)
        """
        if len(recommendations) < 2:
            return 0.0
        
        item_popularity = self.calculate_item_popularity()
        
        # Get popularity values for recommended items
        pop_values = [item_popularity.get(item, 0) for item in recommendations]
        
        if len(pop_values) == 0 or max(pop_values) == 0:
            return 0.0
        
        # Normalize
        max_pop = max(pop_values)
        normalized_pop = [p / max_pop for p in pop_values]
        
        # Calculate standard deviation (higher = more diverse)
        diversity = np.std(normalized_pop)
        
        # Normalize to 0-1 range (std of [0,1] distribution has max ~0.5)
        return min(diversity * 2, 1.0)
    
    def save_results(self, metrics: Dict, filename: str = "evaluation_results.json"):
        """Save evaluation results"""
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        results_path = results_dir / filename
        
        with open(results_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Results saved to {results_path}")
    
    def _update_training_summary(self, metrics: Dict):
        """Update training summary file with real evaluation metrics"""
        results_dir = Path("results")
        summary_file = results_dir / f"training_summary_{self.dataset_name}.json"
        
        if not summary_file.exists():
            logger.warning(f"Training summary file not found: {summary_file}")
            return
        
        # Load existing summary
        with open(summary_file, 'r') as f:
            summary = json.load(f)
        
        # Update ensemble metrics with real values
        summary['metrics']['ensemble'] = {
            'model': 'Hybrid Ensemble',
            # Ranking Metrics
            'precision@10': metrics['precision@10'],
            'recall@10': metrics['recall@10'],
            'ndcg@10': metrics['ndcg@10'],
            'f1@10': metrics['f1@10'],
            'hit_rate@10': metrics['hit_rate@10'],
            'map': metrics['map'],
            # Rating Prediction (if available)
            'mae': metrics.get('mae', None),
            'rmse': metrics.get('rmse', None),
            # Beyond-Accuracy Metrics
            'coverage': metrics.get('coverage', 0.0),
            'diversity': metrics.get('diversity', 0.0),
            'novelty': metrics.get('novelty', 0.0),
            'serendipity': metrics.get('serendipity', 0.0),
            'status': 'evaluated'
        }
        
        # Update timestamp
        summary['evaluation_timestamp'] = pd.Timestamp.now().isoformat()
        
        # Save updated summary
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Updated training summary: {summary_file}")
    
    def save_comparison(self, comparison_df: pd.DataFrame, 
                       filename: str = "model_comparison.csv"):
        """Save model comparison"""
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        results_path = results_dir / filename
        comparison_df.to_csv(results_path)
        
        logger.info(f"Comparison saved to {results_path}")


def evaluate_hybrid_model(config_path: str = "config/config.yaml"):
    """Evaluate hybrid ensemble model"""
    from src.hybrid_ensemble import HybridEnsemble
    
    # Initialize evaluator and model
    evaluator = RecommendationEvaluator(config_path)
    model = HybridEnsemble(config_path)
    
    # Evaluate
    metrics = evaluator.evaluate_model(model, sample_users=100)
    
    return metrics


if __name__ == "__main__":
    evaluate_hybrid_model()
