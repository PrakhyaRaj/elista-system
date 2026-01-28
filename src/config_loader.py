"""
Environment Configuration Loader
Loads environment variables from .env file and provides easy access
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from project root
project_root = Path(__file__).parent.parent
env_path = project_root / '.env'

if env_path.exists():
    load_dotenv(env_path)
    print(f"✓ Environment variables loaded from {env_path}")
else:
    print(f"⚠ .env file not found at {env_path}. Using default values or system environment variables.")
    print("  Tip: Copy .env.example to .env and customize as needed.")


class Config:
    """Configuration class to access environment variables with defaults"""
    
    # Project
    PROJECT_NAME = os.getenv('PROJECT_NAME', 'elista-recommendation-system')
    ENVIRONMENT = os.getenv('ENVIRONMENT', 'development')
    
    # Data Paths
    DATA_RAW_PATH = os.getenv('DATA_RAW_PATH', 'data/raw')
    DATA_PROCESSED_PATH = os.getenv('DATA_PROCESSED_PATH', 'data/processed')
    DATA_INTERMEDIATE_PATH = os.getenv('DATA_INTERMEDIATE_PATH', 'data/intermediate')
    
    REVIEWS_FILE = os.getenv('REVIEWS_FILE', 'Electronics.csv')
    METADATA_FILE = os.getenv('METADATA_FILE', 'meta_Electronics.json.gz')
    IMAGES_FOLDER = os.getenv('IMAGES_FOLDER', 'images')
    
    # Model Configuration
    MODELS_PATH = os.getenv('MODELS_PATH', 'models/saved_models')
    RESULTS_PATH = os.getenv('RESULTS_PATH', 'results')
    
    # Collaborative Filtering
    CF_N_FACTORS = int(os.getenv('CF_N_FACTORS', '100'))
    CF_N_EPOCHS = int(os.getenv('CF_N_EPOCHS', '20'))
    CF_LR_ALL = float(os.getenv('CF_LR_ALL', '0.005'))
    CF_REG_ALL = float(os.getenv('CF_REG_ALL', '0.02'))
    
    # Content-Based
    CONTENT_MAX_FEATURES = int(os.getenv('CONTENT_MAX_FEATURES', '5000'))
    CONTENT_MIN_DF = int(os.getenv('CONTENT_MIN_DF', '2'))
    
    # Visual Model
    VISUAL_EMBEDDING_DIM = int(os.getenv('VISUAL_EMBEDDING_DIM', '512'))
    
    # Ensemble Weights
    ENSEMBLE_WEIGHT_CF = float(os.getenv('ENSEMBLE_WEIGHT_CF', '0.5'))
    ENSEMBLE_WEIGHT_CONTENT = float(os.getenv('ENSEMBLE_WEIGHT_CONTENT', '0.3'))
    ENSEMBLE_WEIGHT_VISUAL = float(os.getenv('ENSEMBLE_WEIGHT_VISUAL', '0.2'))
    
    # Training Configuration
    TRAIN_TEST_SPLIT = float(os.getenv('TRAIN_TEST_SPLIT', '0.8'))
    RANDOM_SEED = int(os.getenv('RANDOM_SEED', '42'))
    MIN_USER_INTERACTIONS = int(os.getenv('MIN_USER_INTERACTIONS', '5'))
    MIN_ITEM_INTERACTIONS = int(os.getenv('MIN_ITEM_INTERACTIONS', '5'))
    
    # Cold-Start
    COLD_START_USER_THRESHOLD = int(os.getenv('COLD_START_USER_THRESHOLD', '3'))
    COLD_START_ITEM_THRESHOLD = int(os.getenv('COLD_START_ITEM_THRESHOLD', '3'))
    
    # Evaluation
    @property
    def EVAL_K_VALUES(self):
        k_values_str = os.getenv('EVAL_K_VALUES', '5,10,20')
        return [int(k) for k in k_values_str.split(',')]
    
    TARGET_PRECISION_AT_10 = float(os.getenv('TARGET_PRECISION_AT_10', '0.70'))
    TARGET_RECALL_AT_10 = float(os.getenv('TARGET_RECALL_AT_10', '0.60'))
    TARGET_NDCG_AT_10 = float(os.getenv('TARGET_NDCG_AT_10', '0.70'))
    
    # GUI
    STREAMLIT_SERVER_PORT = int(os.getenv('STREAMLIT_SERVER_PORT', '8501'))
    STREAMLIT_SERVER_ADDRESS = os.getenv('STREAMLIT_SERVER_ADDRESS', 'localhost')
    
    # Logging
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = os.getenv('LOG_FILE', 'logs/elista.log')
    
    # Performance
    MAX_WORKERS = int(os.getenv('MAX_WORKERS', '4'))
    BATCH_SIZE = int(os.getenv('BATCH_SIZE', '1000'))
    CACHE_ENABLED = os.getenv('CACHE_ENABLED', 'true').lower() == 'true'
    
    # Feature Flags
    ENABLE_VISUAL_MODEL = os.getenv('ENABLE_VISUAL_MODEL', 'true').lower() == 'true'
    ENABLE_COLD_START_HANDLER = os.getenv('ENABLE_COLD_START_HANDLER', 'true').lower() == 'true'
    ENABLE_EXPLANATIONS = os.getenv('ENABLE_EXPLANATIONS', 'true').lower() == 'true'
    ENABLE_DIVERSITY_FILTER = os.getenv('ENABLE_DIVERSITY_FILTER', 'false').lower() == 'true'
    ENABLE_A_B_TESTING = os.getenv('ENABLE_A_B_TESTING', 'false').lower() == 'true'
    
    @classmethod
    def get_data_paths(cls):
        """Get all data-related paths"""
        return {
            'raw': cls.DATA_RAW_PATH,
            'processed': cls.DATA_PROCESSED_PATH,
            'intermediate': cls.DATA_INTERMEDIATE_PATH,
            'reviews': f"{cls.DATA_RAW_PATH}/{cls.REVIEWS_FILE}",
            'metadata': f"{cls.DATA_RAW_PATH}/{cls.METADATA_FILE}",
            'images': f"{cls.DATA_RAW_PATH}/{cls.IMAGES_FOLDER}"
        }
    
    @classmethod
    def get_ensemble_weights(cls):
        """Get ensemble weights as a dictionary"""
        return {
            'collaborative': cls.ENSEMBLE_WEIGHT_CF,
            'content': cls.ENSEMBLE_WEIGHT_CONTENT,
            'visual': cls.ENSEMBLE_WEIGHT_VISUAL
        }
    
    @classmethod
    def display_config(cls):
        """Display current configuration"""
        print("=" * 70)
        print("ELISTA RECOMMENDATION SYSTEM - CONFIGURATION")
        print("=" * 70)
        print(f"Environment: {cls.ENVIRONMENT}")
        print(f"Project: {cls.PROJECT_NAME}")
        print(f"\nData Paths:")
        for key, path in cls.get_data_paths().items():
            print(f"  {key}: {path}")
        print(f"\nModel Configuration:")
        print(f"  CF Factors: {cls.CF_N_FACTORS}")
        print(f"  Content Features: {cls.CONTENT_MAX_FEATURES}")
        print(f"  Visual Embedding Dim: {cls.VISUAL_EMBEDDING_DIM}")
        print(f"\nEnsemble Weights:")
        for key, weight in cls.get_ensemble_weights().items():
            print(f"  {key}: {weight}")
        print(f"\nFeature Flags:")
        print(f"  Visual Model: {cls.ENABLE_VISUAL_MODEL}")
        print(f"  Cold-Start Handler: {cls.ENABLE_COLD_START_HANDLER}")
        print(f"  Explanations: {cls.ENABLE_EXPLANATIONS}")
        print("=" * 70)


# Create a singleton instance
config = Config()


if __name__ == "__main__":
    # Test configuration loading
    config.display_config()
