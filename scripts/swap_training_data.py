"""
Helper script to swap between original and augmented training data
"""

import shutil
from pathlib import Path
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def swap_training_data(use_augmented=True, data_dir='data/processed'):
    """
    Swap between original and augmented training data
    
    Args:
        use_augmented: If True, use train_augmented.csv. If False, use train_original_backup.csv
        data_dir: Directory containing the training files
    """
    data_path = Path(data_dir)
    train_path = data_path / 'train.csv'
    augmented_path = data_path / 'train_augmented.csv'
    backup_path = data_path / 'train_original_backup.csv'
    temp_path = data_path / 'train_temp.csv'
    
    if use_augmented:
        logger.info("Switching to AUGMENTED training data...")
        
        if not augmented_path.exists():
            logger.error(f"Augmented data not found: {augmented_path}")
            logger.info("Run: python scripts/augment_dataset.py --dataset <dataset>")
            return False
        
        # Backup current train.csv if not already backed up
        if train_path.exists() and not backup_path.exists():
            logger.info(f"Backing up original training data to {backup_path}")
            shutil.copy(train_path, backup_path)
        
        # Replace train.csv with augmented
        logger.info(f"Copying {augmented_path} -> {train_path}")
        shutil.copy(augmented_path, train_path)
        logger.info("✓ Now using AUGMENTED training data")
        
    else:
        logger.info("Switching to ORIGINAL training data...")
        
        if not backup_path.exists():
            logger.error(f"Original backup not found: {backup_path}")
            return False
        
        # Restore original
        logger.info(f"Restoring {backup_path} -> {train_path}")
        shutil.copy(backup_path, train_path)
        logger.info("✓ Now using ORIGINAL training data")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Swap training data')
    parser.add_argument('--use-original', action='store_true',
                       help='Switch back to original (non-augmented) data')
    parser.add_argument('--data-dir', type=str, default='data/processed',
                       help='Directory containing training files')
    
    args = parser.parse_args()
    
    success = swap_training_data(use_augmented=not args.use_original, data_dir=args.data_dir)
    
    if success:
        logger.info("\nTo train with the current data:")
        logger.info("python run_pipeline.py --dataset <dataset>")
    else:
        logger.error("\nFailed to swap training data")


if __name__ == '__main__':
    main()
