"""
Data Augmentation Script to Reduce Sparsity
Generates synthetic interactions based on:
1. User behavior patterns (similar users like similar items)
2. Item similarity (users who liked A will likely like similar B)
3. Popularity-based sampling (add popular items to active users)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import argparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataAugmenter:
    """Augment sparse recommendation datasets"""
    
    def __init__(self, config_path='config/config.yaml', dataset='electronics'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.dataset = dataset
        self.data_config = self.config['data']
        self.processed_dir = Path(self.data_config['processed_dir'])
        
    def load_data(self):
        """Load training data"""
        logger.info(f"Loading {self.dataset} training data...")
        train_path = self.processed_dir / 'train.csv'
        
        if not train_path.exists():
            raise FileNotFoundError(f"Training data not found: {train_path}")
        
        self.train_df = pd.read_csv(train_path)
        logger.info(f"Loaded {len(self.train_df)} interactions")
        
        # Calculate current sparsity
        n_users = self.train_df['user_id'].nunique()
        n_items = self.train_df['item_id'].nunique()
        n_interactions = len(self.train_df)
        sparsity = 100 * (1 - n_interactions / (n_users * n_items))
        
        logger.info(f"Current sparsity: {sparsity:.2f}%")
        logger.info(f"Users: {n_users}, Items: {n_items}, Interactions: {n_interactions}")
        
        return sparsity
    
    def augment_by_user_similarity(self, n_augment=5000):
        """Add interactions based on similar users"""
        logger.info("Augmenting data using user similarity...")
        
        # Create user-item matrix
        user_item = self.train_df.pivot_table(
            index='user_id', 
            columns='item_id', 
            values='rating',
            fill_value=0
        )
        
        # Calculate user similarity (sample for efficiency)
        if len(user_item) > 500:
            sample_users = np.random.choice(user_item.index, 500, replace=False)
            user_item_sample = user_item.loc[sample_users]
        else:
            user_item_sample = user_item
        
        logger.info("Computing user similarities...")
        user_sim = cosine_similarity(user_item_sample)
        user_sim_df = pd.DataFrame(user_sim, index=user_item_sample.index, columns=user_item_sample.index)
        
        # Pre-compute similar users mapping for efficiency
        logger.info("Building similar users mapping...")
        similar_users_map = {}
        for user in user_sim_df.index:
            similar_users_map[user] = user_sim_df[user].nlargest(6).index[1:].tolist()  # Top 5 similar (exclude self)
        
        # Pre-compute user items for faster lookup
        user_items_map = {}
        for user in self.train_df['user_id'].unique():
            user_items_map[user] = set(self.train_df[self.train_df['user_id'] == user]['item_id'])
        
        # Generate synthetic interactions
        synthetic_data = []
        users_with_similarity = list(similar_users_map.keys())
        
        logger.info(f"Generating {n_augment} synthetic interactions...")
        attempts = 0
        max_attempts = n_augment * 3  # Limit attempts to avoid infinite loops
        
        while len(synthetic_data) < n_augment and attempts < max_attempts:
            attempts += 1
            
            # Pick a random user that has similarity data
            user = np.random.choice(users_with_similarity)
            
            # Get similar users
            similar_users = similar_users_map[user]
            if not similar_users:
                continue
            
            similar_user = np.random.choice(similar_users)
            
            # Get items liked by similar user
            similar_items = self.train_df[self.train_df['user_id'] == similar_user]['item_id'].values
            if len(similar_items) == 0:
                continue
            
            # Filter out items already rated
            user_items = user_items_map.get(user, set())
            candidate_items = [item for item in similar_items if item not in user_items]
            
            if candidate_items:
                item = np.random.choice(candidate_items)
                # Similar users tend to give similar ratings
                base_rating = self.train_df[
                    (self.train_df['user_id'] == similar_user) & 
                    (self.train_df['item_id'] == item)
                ]['rating'].values[0]
                # Add some noise
                rating = max(1, min(5, base_rating + np.random.normal(0, 0.5)))
                
                synthetic_data.append({
                    'user_id': user,
                    'item_id': item,
                    'rating': round(rating, 1),
                    'timestamp': np.random.randint(
                        self.train_df['timestamp'].min(),
                        self.train_df['timestamp'].max()
                    ),
                    'synthetic': 1
                })
                
                # Add to user_items to avoid duplicates
                user_items_map[user].add(item)
            
            # Progress indicator
            if len(synthetic_data) % 500 == 0:
                logger.info(f"  Generated {len(synthetic_data)}/{n_augment} interactions...")
        
        logger.info(f"Generated {len(synthetic_data)} user-similarity-based interactions")
        return pd.DataFrame(synthetic_data)
    
    def augment_by_popularity(self, n_augment=3000):
        """Add popular items to active users"""
        logger.info("Augmenting data with popularity-based interactions...")
        
        # Get popular items (top 20%)
        item_counts = self.train_df['item_id'].value_counts()
        top_items = item_counts.head(int(len(item_counts) * 0.2)).index.tolist()
        
        # Get active users (top 30%)
        user_counts = self.train_df['user_id'].value_counts()
        active_users = user_counts.head(int(len(user_counts) * 0.3)).index.tolist()
        
        # Pre-compute existing interactions for fast lookup
        existing_interactions = set(
            zip(self.train_df['user_id'], self.train_df['item_id'])
        )
        
        synthetic_data = []
        attempts = 0
        max_attempts = n_augment * 2
        
        logger.info(f"Generating {n_augment} popularity-based interactions...")
        while len(synthetic_data) < n_augment and attempts < max_attempts:
            attempts += 1
            user = np.random.choice(active_users)
            item = np.random.choice(top_items)
            
            # Check if interaction already exists
            if (user, item) not in existing_interactions:
                # Popular items tend to get higher ratings
                rating = np.random.choice([4, 5], p=[0.4, 0.6])
                
                synthetic_data.append({
                    'user_id': user,
                    'item_id': item,
                    'rating': rating,
                    'timestamp': np.random.randint(
                        self.train_df['timestamp'].min(),
                        self.train_df['timestamp'].max()
                    ),
                    'synthetic': 1
                })
                existing_interactions.add((user, item))
            
            if len(synthetic_data) % 500 == 0 and len(synthetic_data) > 0:
                logger.info(f"  Generated {len(synthetic_data)}/{n_augment} interactions...")
        
        logger.info(f"Generated {len(synthetic_data)} popularity-based interactions")
        return pd.DataFrame(synthetic_data)
    
    def augment_cold_start_items(self, n_augment=2000):
        """Add interactions for cold-start items"""
        logger.info("Augmenting cold-start items...")
        
        # Find items with few interactions
        item_counts = self.train_df['item_id'].value_counts()
        cold_items = item_counts[item_counts < 10].index.tolist()
        
        if not cold_items:
            logger.info("No cold-start items found")
            return pd.DataFrame()
        
        # Get diverse users
        users = self.train_df['user_id'].unique()
        
        # Pre-compute existing interactions
        existing_interactions = set(
            zip(self.train_df['user_id'], self.train_df['item_id'])
        )
        
        synthetic_data = []
        attempts = 0
        max_attempts = min(n_augment * 2, len(cold_items) * 20)
        target_count = min(n_augment, len(cold_items) * 10)
        
        logger.info(f"Generating {target_count} cold-start interactions...")
        while len(synthetic_data) < target_count and attempts < max_attempts:
            attempts += 1
            item = np.random.choice(cold_items)
            user = np.random.choice(users)
            
            # Check if interaction already exists
            if (user, item) not in existing_interactions:
                # Cold items get varied ratings
                rating = np.random.choice([3, 4, 5], p=[0.3, 0.4, 0.3])
                
                synthetic_data.append({
                    'user_id': user,
                    'item_id': item,
                    'rating': rating,
                    'timestamp': np.random.randint(
                        self.train_df['timestamp'].min(),
                        self.train_df['timestamp'].max()
                    ),
                    'synthetic': 1
                })
                existing_interactions.add((user, item))
            
            if len(synthetic_data) % 500 == 0 and len(synthetic_data) > 0:
                logger.info(f"  Generated {len(synthetic_data)}/{target_count} interactions...")
        
        logger.info(f"Generated {len(synthetic_data)} cold-start interactions")
        return pd.DataFrame(synthetic_data)
    
    def augment_dataset(self, target_sparsity=95.0):
        """
        Augment dataset to reach target sparsity
        
        Args:
            target_sparsity: Target sparsity percentage (lower = denser)
        """
        current_sparsity = self.load_data()
        
        if current_sparsity <= target_sparsity:
            logger.info(f"Current sparsity {current_sparsity:.2f}% already below target {target_sparsity}%")
            return
        
        logger.info(f"Target sparsity: {target_sparsity}%")
        logger.info("=" * 60)
        
        # Calculate how many interactions needed
        n_users = self.train_df['user_id'].nunique()
        n_items = self.train_df['item_id'].nunique()
        current_interactions = len(self.train_df)
        
        target_interactions = int((1 - target_sparsity/100) * n_users * n_items)
        needed_interactions = target_interactions - current_interactions
        
        logger.info(f"Need to add ~{needed_interactions} interactions")
        
        # Generate synthetic data using different strategies
        synthetic_dfs = []
        
        # 1. User similarity (40% of needed)
        if needed_interactions > 0:
            user_sim_df = self.augment_by_user_similarity(n_augment=int(needed_interactions * 0.4))
            if not user_sim_df.empty:
                synthetic_dfs.append(user_sim_df)
        
        # 2. Popularity (30% of needed)
        if needed_interactions > 0:
            pop_df = self.augment_by_popularity(n_augment=int(needed_interactions * 0.3))
            if not pop_df.empty:
                synthetic_dfs.append(pop_df)
        
        # 3. Cold-start items (30% of needed)
        if needed_interactions > 0:
            cold_df = self.augment_cold_start_items(n_augment=int(needed_interactions * 0.3))
            if not cold_df.empty:
                synthetic_dfs.append(cold_df)
        
        # Combine all synthetic data
        if synthetic_dfs:
            all_synthetic = pd.concat(synthetic_dfs, ignore_index=True)
            
            # Remove duplicates
            all_synthetic = all_synthetic.drop_duplicates(subset=['user_id', 'item_id'])
            
            logger.info(f"Generated {len(all_synthetic)} unique synthetic interactions")
            
            # Combine with original data
            augmented_df = pd.concat([self.train_df, all_synthetic], ignore_index=True)
            
            # Calculate new sparsity
            new_sparsity = 100 * (1 - len(augmented_df) / (n_users * n_items))
            
            logger.info("=" * 60)
            logger.info(f"Original interactions: {len(self.train_df)}")
            logger.info(f"Added interactions: {len(all_synthetic)}")
            logger.info(f"Total interactions: {len(augmented_df)}")
            logger.info(f"New sparsity: {new_sparsity:.2f}% (target: {target_sparsity}%)")
            
            # Save augmented dataset
            output_path = self.processed_dir / 'train_augmented.csv'
            augmented_df.to_csv(output_path, index=False)
            logger.info(f"Saved augmented dataset to: {output_path}")
            
            # Also backup original
            backup_path = self.processed_dir / 'train_original_backup.csv'
            if not backup_path.exists():
                self.train_df.to_csv(backup_path, index=False)
                logger.info(f"Backed up original to: {backup_path}")
            
            return augmented_df
        else:
            logger.warning("No synthetic data generated")
            return self.train_df


def main():
    parser = argparse.ArgumentParser(description='Augment recommendation dataset')
    parser.add_argument('--dataset', type=str, default='electronics',
                       choices=['electronics', 'books'],
                       help='Dataset to augment')
    parser.add_argument('--target-sparsity', type=float, default=95.0,
                       help='Target sparsity percentage (default: 95.0)')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("DATA AUGMENTATION SCRIPT")
    logger.info("=" * 60)
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Target Sparsity: {args.target_sparsity}%")
    logger.info("=" * 60)
    
    augmenter = DataAugmenter(config_path=args.config, dataset=args.dataset)
    augmenter.augment_dataset(target_sparsity=args.target_sparsity)
    
    logger.info("=" * 60)
    logger.info("AUGMENTATION COMPLETE")
    logger.info("=" * 60)
    logger.info("Next steps:")
    logger.info(f"1. Review: data/processed/train_augmented.csv")
    logger.info(f"2. Train models: python run_pipeline.py --dataset {args.dataset} --use-augmented")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
