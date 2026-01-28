"""
Data Preprocessing Module
Handles loading, cleaning, and preprocessing of Amazon Electronics dataset
"""

import pandas as pd
import numpy as np
import json
import gzip
from pathlib import Path
from scipy.sparse import csr_matrix, save_npz
from typing import Tuple, Dict
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocesses Amazon dataset (Electronics or Books)"""
    
    def __init__(self, config_path: str = "config/config.yaml", dataset: str = None):
        """Initialize preprocessor with configuration
        
        Args:
            config_path: Path to config file
            dataset: Dataset name ('electronics' or 'books'). If None, uses active_dataset from config
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_config = self.config['data']
        self.prep_config = self.config['preprocessing']
        
        # Determine which dataset to use
        self.dataset_name = dataset or self.data_config.get('active_dataset', 'electronics')
        self.dataset_config = self.data_config['datasets'][self.dataset_name]
        
        logger.info(f"Using dataset: {self.dataset_name.upper()}")
        logger.info(f"Description: {self.dataset_config['description']}")
        
    def load_reviews(self) -> pd.DataFrame:
        """Load reviews dataset (supports both Electronics and Books)"""
        logger.info("Loading reviews data...")
        
        reviews_path = Path(self.data_config['raw_dir']) / self.dataset_config['reviews_file']
        
        if not reviews_path.exists():
            raise FileNotFoundError(f"Reviews file not found: {reviews_path}")
        
        # Get sample size from config
        sample_size = self.prep_config.get('sample_size', None)
        
        # Load CSV with optional sampling
        # Try loading with headers first
        if sample_size and sample_size > 0:
            logger.info(f"Loading sample of {sample_size} reviews...")
            df = pd.read_csv(reviews_path, nrows=sample_size)
        else:
            logger.info("Loading full dataset (this may take a while)...")
            df = pd.read_csv(reviews_path)
        
        logger.info(f"Loaded {len(df)} reviews")
        
        # Log actual columns for debugging
        logger.info(f"CSV columns: {df.columns.tolist()}")
        
        # Check if CSV has no headers (first row looks like data)
        first_col = str(df.columns[0])
        if len(first_col) > 5 and not any(x in first_col.lower() for x in ['user', 'id', 'rating', 'product', 'review']):
            logger.info("CSV appears to have no headers. Using default column names...")
            # Reload without headers
            if sample_size and sample_size > 0:
                df = pd.read_csv(reviews_path, nrows=sample_size, header=None, 
                                names=['item_id', 'user_id', 'rating', 'timestamp'])
            else:
                df = pd.read_csv(reviews_path, header=None,
                                names=['item_id', 'user_id', 'rating', 'timestamp'])
            logger.info(f"Applied column names: {df.columns.tolist()}")
        else:
            # Rename columns to standard names (multiple possible mappings)
            column_mapping = {
                'userId': 'user_id',
                'reviewerID': 'user_id',
                'productId': 'item_id',
                'asin': 'item_id',
                'rating': 'rating',
                'overall': 'rating',
                'timestamp': 'timestamp',
                'unixReviewTime': 'timestamp',
                'reviewText': 'review_text',
                'summary': 'summary'
            }
            
            # Map columns if they exist
            for old_col, new_col in column_mapping.items():
                if old_col in df.columns and new_col not in df.columns:
                    df.rename(columns={old_col: new_col}, inplace=True)
        
        # Ensure required columns exist
        required_cols = ['user_id', 'item_id', 'rating']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}. Available columns: {df.columns.tolist()}")
        
        logger.info(f"Final columns: {df.columns.tolist()}")
        
        return df
    
    def load_metadata(self) -> pd.DataFrame:
        """Load product metadata (supports both Electronics and Books)"""
        logger.info("Loading metadata...")
        
        metadata_path = Path(self.data_config['raw_dir']) / self.dataset_config['metadata_file']
        
        if not metadata_path.exists():
            logger.warning(f"Metadata file not found: {metadata_path}. Using reviews only.")
            return None
        
        try:
            # Load gzipped JSON line by line (memory efficient)
            data = []
            with gzip.open(metadata_path, 'rt', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i % 10000 == 0 and i > 0:
                        logger.info(f"  Loaded {i} metadata records...")
                    
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                    
                    # Limit metadata size for memory efficiency
                    sample_size = self.prep_config.get('sample_size', None)
                    if sample_size and len(data) >= sample_size * 2:
                        logger.info(f"  Limiting metadata to {len(data)} records for memory efficiency")
                        break
            
            if not data:
                logger.warning("No valid metadata records found.")
                return None
            
            df = pd.DataFrame(data)
            logger.info(f"Loaded metadata for {len(df)} products")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading metadata: {e}")
            logger.warning("Continuing without metadata. Only review data will be used.")
            return None
    
    def clean_reviews(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and filter reviews dataset"""
        logger.info("Cleaning reviews...")
        
        initial_count = len(df)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['user_id', 'item_id'])
        
        # Remove missing values
        df = df.dropna(subset=['user_id', 'item_id', 'rating'])
        
        # Use dataset-specific filtering parameters
        min_user_interactions = self.dataset_config.get('min_user_interactions', 
                                                         self.prep_config['min_user_interactions'])
        min_item_interactions = self.dataset_config.get('min_item_interactions',
                                                         self.prep_config['min_item_interactions'])
        
        logger.info(f"Applying filters: min_user={min_user_interactions}, min_item={min_item_interactions}")
        
        # Iteratively filter until convergence
        while True:
            user_counts = df['user_id'].value_counts()
            item_counts = df['item_id'].value_counts()
            
            valid_users = user_counts[user_counts >= min_user_interactions].index
            valid_items = item_counts[item_counts >= min_item_interactions].index
            
            df_filtered = df[df['user_id'].isin(valid_users) & df['item_id'].isin(valid_items)]
            
            if len(df_filtered) == len(df):
                break
            df = df_filtered
        
        logger.info(f"Cleaned reviews: {initial_count} -> {len(df)} ({len(df)/initial_count*100:.1f}% retained)")
        logger.info(f"Unique users: {df['user_id'].nunique()}")
        logger.info(f"Unique items: {df['item_id'].nunique()}")
        
        # Calculate and log sparsity
        n_users = df['user_id'].nunique()
        n_items = df['item_id'].nunique()
        n_interactions = len(df)
        sparsity = 1 - (n_interactions / (n_users * n_items))
        logger.info(f"Dataset sparsity: {sparsity*100:.2f}%")
        
        return df
    
    def clean_metadata(self, metadata: pd.DataFrame, valid_items: set) -> pd.DataFrame:
        """Clean and filter metadata"""
        if metadata is None:
            return None
        
        logger.info("Cleaning metadata...")
        
        # Rename asin to item_id
        if 'asin' in metadata.columns:
            metadata.rename(columns={'asin': 'item_id'}, inplace=True)
        
        # Filter to only items in reviews
        metadata = metadata[metadata['item_id'].isin(valid_items)]
        
        # Handle missing descriptions
        if 'description' in metadata.columns:
            metadata['description'] = metadata['description'].fillna('')
        
        # Handle missing titles
        if 'title' in metadata.columns:
            metadata['title'] = metadata['title'].fillna('Unknown Product')
        
        # Extract categories
        if 'categories' in metadata.columns:
            metadata['category'] = metadata['categories'].apply(
                lambda x: x[0][0] if isinstance(x, list) and len(x) > 0 and len(x[0]) > 0 else 'Electronics'
            )
        else:
            metadata['category'] = 'Electronics'
        
        logger.info(f"Cleaned metadata for {len(metadata)} items")
        
        return metadata
    
    def create_user_item_matrix(self, df: pd.DataFrame) -> csr_matrix:
        """Create user-item interaction matrix (sparse format for memory efficiency)"""
        logger.info("Creating user-item interaction matrix (sparse format)...")
        
        # Create user and item mappings
        self.user_to_idx = {user: idx for idx, user in enumerate(df['user_id'].unique())}
        self.item_to_idx = {item: idx for idx, item in enumerate(df['item_id'].unique())}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        # Create sparse matrix using COO format then convert to CSR
        n_users = len(self.user_to_idx)
        n_items = len(self.item_to_idx)
        
        # Map user and item IDs to indices
        user_indices = df['user_id'].map(self.user_to_idx).values
        item_indices = df['item_id'].map(self.item_to_idx).values
        ratings = df['rating'].values
        
        # Create sparse matrix (uses ~1% of dense matrix memory)
        from scipy.sparse import coo_matrix
        matrix_coo = coo_matrix((ratings, (user_indices, item_indices)), 
                                 shape=(n_users, n_items))
        matrix = matrix_coo.tocsr()  # Convert to CSR for efficient operations
        
        nnz = matrix.nnz
        total = n_users * n_items
        logger.info(f"Created sparse matrix of shape {matrix.shape}")
        logger.info(f"Non-zero entries: {nnz:,} out of {total:,}")
        logger.info(f"Sparsity: {(1 - nnz / total) * 100:.4f}%")
        logger.info(f"Memory saved: {(total * 8 - nnz * 12) / 1e9:.2f} GB (vs dense matrix)")
        
        return matrix
    
    def train_test_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into train and test sets"""
        logger.info("Splitting data into train/test...")
        
        split_ratio = self.prep_config['train_test_split']
        random_seed = self.prep_config['random_seed']
        
        # Split by timestamp if available
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp')
            split_idx = int(len(df) * split_ratio)
            train_df = df.iloc[:split_idx]
            test_df = df.iloc[split_idx:]
        else:
            # Random split
            train_df = df.sample(frac=split_ratio, random_state=random_seed)
            test_df = df.drop(train_df.index)
        
        logger.info(f"Train: {len(train_df)} samples, Test: {len(test_df)} samples")
        
        return train_df, test_df
    
    def save_processed_data(self, train_df: pd.DataFrame, test_df: pd.DataFrame, 
                           metadata: pd.DataFrame, matrix: np.ndarray):
        """Save processed data"""
        logger.info("Saving processed data...")
        
        processed_dir = Path(self.data_config['processed_dir'])
        intermediate_dir = Path(self.data_config['intermediate_dir'])
        
        processed_dir.mkdir(parents=True, exist_ok=True)
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        
        # Save dataframes
        train_df.to_csv(processed_dir / 'train.csv', index=False)
        test_df.to_csv(processed_dir / 'test.csv', index=False)
        
        if metadata is not None:
            metadata.to_csv(processed_dir / 'metadata.csv', index=False)
        
        # Save sparse interaction matrix (uses .npz for sparse format)
        save_npz(intermediate_dir / 'interaction_matrix.npz', matrix)
        logger.info(f"Saved sparse matrix: {(intermediate_dir / 'interaction_matrix.npz').stat().st_size / 1e6:.1f} MB")
        
        # Save mappings
        import pickle
        mappings = {
            'user_to_idx': self.user_to_idx,
            'item_to_idx': self.item_to_idx,
            'idx_to_user': self.idx_to_user,
            'idx_to_item': self.idx_to_item
        }
        with open(intermediate_dir / 'mappings.pkl', 'wb') as f:
            pickle.dump(mappings, f)
        
        logger.info("Processed data saved successfully")
    
    def preprocess(self) -> Dict:
        """Main preprocessing pipeline"""
        logger.info("="*50)
        logger.info("Starting Data Preprocessing Pipeline")
        logger.info("="*50)
        
        # Load data
        reviews_df = self.load_reviews()
        metadata_df = self.load_metadata()
        
        # Clean reviews
        reviews_df = self.clean_reviews(reviews_df)
        
        # Clean metadata
        valid_items = set(reviews_df['item_id'].unique())
        metadata_df = self.clean_metadata(metadata_df, valid_items)
        
        # Create interaction matrix
        matrix = self.create_user_item_matrix(reviews_df)
        
        # Train-test split
        train_df, test_df = self.train_test_split(reviews_df)
        
        # Save processed data
        self.save_processed_data(train_df, test_df, metadata_df, matrix)
        
        logger.info("="*50)
        logger.info("Data Preprocessing Complete!")
        logger.info("="*50)
        
        return {
            'train': train_df,
            'test': test_df,
            'metadata': metadata_df,
            'matrix': matrix,
            'mappings': {
                'user_to_idx': self.user_to_idx,
                'item_to_idx': self.item_to_idx,
                'idx_to_user': self.idx_to_user,
                'idx_to_item': self.idx_to_item
            }
        }


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    preprocessor.preprocess()
