"""
Main Pipeline Runner
Executes the complete recommendation system pipeline with dual-dataset support:
1. Data Preprocessing
2. Feature Engineering  
3. Model Training (Collaborative, Content-Based, Visual)
4. Evaluation
5. Launch GUI (optional)
"""

import argparse
import logging
import sys
from pathlib import Path
import time
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.data_preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineering
from src.models.collaborative_filtering import train_collaborative_model
from src.models.content_based import train_content_model
from src.models.visual_similarity import train_visual_model
from src.evaluation import evaluate_hybrid_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RecommendationPipeline:
    """Main pipeline orchestrator with dual-dataset support"""
    
    def __init__(self, config_path: str = "config/config.yaml", dataset: str = None, use_augmented: bool = False):
        """Initialize pipeline
        
        Args:
            config_path: Path to configuration file
            dataset: Dataset to use ('electronics' or 'books'). If None, uses active_dataset from config
            use_augmented: Whether to use augmented training data
        """
        self.config_path = config_path
        self.dataset = dataset
        self.use_augmented = use_augmented
        
        # Load config to display dataset info
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        active_dataset = dataset or config['data'].get('active_dataset', 'electronics')
        dataset_info = config['data']['datasets'][active_dataset]
        
        logger.info("="*70)
        logger.info("ELISTA E-COMMERCE RECOMMENDATION SYSTEM - PIPELINE")
        logger.info("="*70)
        logger.info(f"\n📊 Dataset: {dataset_info['category']}")
        logger.info(f"   Description: {dataset_info['description']}")
        logger.info(f"   Expected Sparsity: {dataset_info['expected_sparsity']}%")
        logger.info(f"   Min User Interactions: {dataset_info['min_user_interactions']}")
        logger.info(f"   Min Item Interactions: {dataset_info['min_item_interactions']}")
        logger.info("")
    
    def run_preprocessing(self):
        """Step 1: Data Preprocessing"""
        logger.info("\n" + "="*70)
        logger.info("STEP 1: DATA PREPROCESSING")
        logger.info("="*70)
        
        start_time = time.time()
        
        try:
            preprocessor = DataPreprocessor(self.config_path, dataset=self.dataset)
            preprocessor.preprocess()
            
            elapsed_time = time.time() - start_time
            logger.info(f"✓ Preprocessing completed in {elapsed_time:.2f} seconds")
            return True
        
        except Exception as e:
            logger.error(f"✗ Preprocessing failed: {e}")
            return False
    
    def run_feature_engineering(self):
        """Step 2: Feature Engineering"""
        logger.info("\n" + "="*70)
        logger.info("STEP 2: FEATURE ENGINEERING")
        logger.info("="*70)
        
        start_time = time.time()
        
        try:
            feature_eng = FeatureEngineering(self.config_path)
            feature_eng.engineer_features()
            
            elapsed_time = time.time() - start_time
            logger.info(f"✓ Feature engineering completed in {elapsed_time:.2f} seconds")
            return True
        
        except Exception as e:
            logger.error(f"✗ Feature engineering failed: {e}")
            return False
    
    def train_collaborative_model(self):
        """Step 3a: Train Collaborative Filtering Model"""
        logger.info("\n" + "="*70)
        logger.info("STEP 3A: TRAINING COLLABORATIVE FILTERING MODEL")
        logger.info("="*70)
        
        start_time = time.time()
        
        try:
            train_collaborative_model(self.config_path)
            
            elapsed_time = time.time() - start_time
            logger.info(f"✓ Collaborative model trained in {elapsed_time:.2f} seconds")
            return True
        
        except Exception as e:
            logger.error(f"✗ Collaborative model training failed: {e}")
            return False
    
    def train_content_model(self):
        """Step 3b: Train Content-Based Model"""
        logger.info("\n" + "="*70)
        logger.info("STEP 3B: TRAINING CONTENT-BASED MODEL")
        logger.info("="*70)
        
        start_time = time.time()
        
        try:
            train_content_model(self.config_path)
            
            elapsed_time = time.time() - start_time
            logger.info(f"✓ Content-based model trained in {elapsed_time:.2f} seconds")
            return True
        
        except Exception as e:
            logger.error(f"✗ Content-based model training failed: {e}")
            return False
    
    def train_visual_model(self):
        """Step 3c: Train Visual Similarity Model"""
        logger.info("\n" + "="*70)
        logger.info("STEP 3C: TRAINING VISUAL SIMILARITY MODEL")
        logger.info("="*70)
        
        start_time = time.time()
        
        try:
            visual_model = train_visual_model(self.config_path)
            
            if visual_model is None:
                logger.warning("⚠ Visual model training skipped (no images available)")
            else:
                elapsed_time = time.time() - start_time
                logger.info(f"✓ Visual model trained in {elapsed_time:.2f} seconds")
            
            return True
        
        except Exception as e:
            logger.error(f"✗ Visual model training failed: {e}")
            return False
        
        start_time = time.time()
        
        try:
            visual_model = train_visual_model(self.config_path)
            
            if visual_model is None:
                logger.warning("⚠ Visual model training skipped (no images available)")
            else:
                elapsed_time = time.time() - start_time
                logger.info(f"✓ Visual model trained in {elapsed_time:.2f} seconds")
            
            return True
        
        except Exception as e:
            logger.error(f"✗ Visual model training failed: {e}")
            return False
    
    def run_evaluation(self):
        """Step 4: Model Evaluation"""
        logger.info("\n" + "="*70)
        logger.info("STEP 4: MODEL EVALUATION")
        logger.info("="*70)
        
        start_time = time.time()
        
        try:
            metrics = evaluate_hybrid_model(self.config_path)
            
            elapsed_time = time.time() - start_time
            logger.info(f"✓ Evaluation completed in {elapsed_time:.2f} seconds")
            
            # Display key metrics
            logger.info("\n" + "="*70)
            logger.info("KEY PERFORMANCE METRICS")
            logger.info("="*70)
            logger.info(f"Precision@10: {metrics.get('precision@10', 0):.4f}")
            logger.info(f"Recall@10:    {metrics.get('recall@10', 0):.4f}")
            logger.info(f"NDCG@10:      {metrics.get('ndcg@10', 0):.4f}")
            logger.info(f"F1-Score@10:  {metrics.get('f1@10', 0):.4f}")
            logger.info("="*70)
            
            return True
        
        except Exception as e:
            logger.error(f"✗ Evaluation failed: {e}")
            return False
    
    def launch_gui(self):
        """Step 5: Launch Streamlit GUI"""
        logger.info("\n" + "="*70)
        logger.info("STEP 5: LAUNCHING GUI")
        logger.info("="*70)
        
        import subprocess
        
        try:
            logger.info("Starting Streamlit application...")
            logger.info("Access the GUI at: http://localhost:8501")
            
            subprocess.run([
                sys.executable, "-m", "streamlit", "run", 
                "gui/app.py",
                "--server.port=8501",
                "--server.headless=true"
            ])
            
            return True
        
        except Exception as e:
            logger.error(f"✗ GUI launch failed: {e}")
            logger.info("You can manually launch the GUI with: streamlit run gui/app.py")
            return False
    
    def run_full_pipeline(self, skip_preprocessing=False, skip_features=False, 
                         skip_training=False, skip_evaluation=False, 
                         launch_gui=True):
        """Run the complete pipeline"""
        
        pipeline_start_time = time.time()
        
        # Step 1: Preprocessing
        if not skip_preprocessing:
            if not self.run_preprocessing():
                logger.error("Pipeline stopped due to preprocessing failure")
                return False
        else:
            logger.info("Skipping preprocessing (using existing data)")
        
        # Step 2: Feature Engineering
        if not skip_features:
            if not self.run_feature_engineering():
                logger.error("Pipeline stopped due to feature engineering failure")
                return False
        else:
            logger.info("Skipping feature engineering (using existing features)")
        
        # Step 3: Model Training
        if not skip_training:
            # Train all models
            models_success = True
            
            if not self.train_collaborative_model():
                models_success = False
            
            if not self.train_content_model():
                models_success = False
            
            if not self.train_visual_model():
                logger.warning("Visual model training had issues")
            
            if not models_success:
                logger.error("Some models failed to train, but continuing...")
        else:
            logger.info("Skipping model training (using existing models)")
        
        # Step 4: Evaluation
        if not skip_evaluation:
            self.run_evaluation()
        else:
            logger.info("Skipping evaluation")
        
        # Pipeline completion
        total_time = time.time() - pipeline_start_time
        
        logger.info("\n" + "="*70)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info(f"Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        logger.info("="*70)
        
        # Step 5: Launch GUI (optional)
        if launch_gui:
            logger.info("\nLaunching GUI...")
            self.launch_gui()
        else:
            logger.info("\nTo launch the GUI, run: streamlit run gui/app.py")
        
        return True


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Elista E-Commerce Recommendation System Pipeline'
    )
    
    parser.add_argument(
        '--skip-preprocessing',
        action='store_true',
        help='Skip data preprocessing step'
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        choices=['electronics', 'books'],
        default=None,
        help='Dataset to use (electronics or books). If not specified, uses active_dataset from config.'
    )
    
    parser.add_argument(
        '--skip-features',
        action='store_true',
        help='Skip feature engineering step'
    )
    
    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='Skip model training step'
    )
    
    parser.add_argument(
        '--skip-evaluation',
        action='store_true',
        help='Skip evaluation step'
    )
    
    parser.add_argument(
        '--evaluate-only',
        action='store_true',
        help='Run evaluation only (skip preprocessing, features, and training)'
    )
    
    parser.add_argument(        '--use-augmented',
        action='store_true',
        help='Use augmented training data (train_augmented.csv) instead of original'
    )
    
    parser.add_argument(        '--no-gui',
        action='store_true',
        help='Do not launch GUI after pipeline'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--step',
        type=str,
        choices=['preprocess', 'features', 'train', 'evaluate', 'gui'],
        help='Run only a specific step'
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline with dataset selection
    pipeline = RecommendationPipeline(args.config, dataset=args.dataset, use_augmented=args.use_augmented)
    
    # Run specific step or full pipeline
    if args.evaluate_only:
        # Evaluate-only mode: skip everything except evaluation
        print("Running evaluation only (skipping preprocessing, features, and training)...")
        pipeline.run_evaluation()
    elif args.step:
        if args.step == 'preprocess':
            pipeline.run_preprocessing()
        elif args.step == 'features':
            pipeline.run_feature_engineering()
        elif args.step == 'train':
            pipeline.train_collaborative_model()
            pipeline.train_content_model()
            pipeline.train_visual_model()
        elif args.step == 'evaluate':
            pipeline.run_evaluation()
        elif args.step == 'gui':
            pipeline.launch_gui()
    else:
        # Run full pipeline
        pipeline.run_full_pipeline(
            skip_preprocessing=args.skip_preprocessing,
            skip_features=args.skip_features,
            skip_training=args.skip_training,
            skip_evaluation=args.skip_evaluation,
            launch_gui=not args.no_gui
        )


if __name__ == "__main__":
    main()
