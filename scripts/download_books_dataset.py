"""
Amazon Books Dataset Download Script
Downloads and prepares the Amazon Books dataset for use with Elista
"""

import requests
import gzip
import shutil
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BooksDatasetDownloader:
    """Downloads Amazon Books dataset from Stanford SNAP"""
    
    BOOKS_REVIEWS_URL = "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Books_5.json.gz"
    BOOKS_METADATA_URL = "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Books.json.gz"
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_file(self, url: str, filename: str) -> Path:
        """Download a file with progress tracking"""
        output_path = self.data_dir / filename
        
        if output_path.exists():
            logger.info(f"{filename} already exists. Skipping download.")
            return output_path
        
        logger.info(f"Downloading {filename}...")
        logger.info(f"URL: {url}")
        logger.info("This may take several minutes depending on your connection...")
        
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(output_path, 'wb') as f:
                downloaded = 0
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            progress = (downloaded / total_size) * 100
                            logger.info(f"Progress: {progress:.1f}%")
            
            logger.info(f"✅ Downloaded: {filename}")
            return output_path
            
        except Exception as e:
            logger.error(f"❌ Error downloading {filename}: {e}")
            if output_path.exists():
                output_path.unlink()
            raise
    
    def convert_to_csv(self, json_gz_path: Path, output_csv_path: Path, max_records: int = None):
        """Convert JSON.GZ to CSV format"""
        import pandas as pd
        import json
        
        logger.info(f"Converting {json_gz_path.name} to CSV...")
        
        records = []
        count = 0
        
        try:
            with gzip.open(json_gz_path, 'rt', encoding='utf-8') as f:
                for line in f:
                    try:
                        record = json.loads(line.strip())
                        records.append(record)
                        count += 1
                        
                        if count % 100000 == 0:
                            logger.info(f"Processed {count:,} records...")
                        
                        if max_records and count >= max_records:
                            logger.info(f"Reached limit of {max_records:,} records")
                            break
                            
                    except json.JSONDecodeError:
                        continue
            
            df = pd.DataFrame(records)
            # Use proper escaping for special characters in CSV
            df.to_csv(output_csv_path, index=False, escapechar='\\', quoting=1, doublequote=True)
            
            logger.info(f"✅ Converted to CSV: {output_csv_path}")
            logger.info(f"Total records: {len(df):,}")
            logger.info(f"Columns: {list(df.columns)}")
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Error converting to CSV: {e}")
            raise
    
    def download_and_prepare(self, max_records: int = None):
        """Download and prepare Books dataset"""
        logger.info("=" * 60)
        logger.info("Amazon Books Dataset Download & Preparation")
        logger.info("=" * 60)
        
        # Download reviews
        logger.info("\n📥 Step 1: Downloading Reviews...")
        reviews_gz = self.download_file(
            self.BOOKS_REVIEWS_URL,
            "Books_5.json.gz"
        )
        
        # Convert reviews to CSV
        logger.info("\n📝 Step 2: Converting Reviews to CSV...")
        reviews_csv = self.data_dir / "Books.csv"
        df_reviews = self.convert_to_csv(reviews_gz, reviews_csv, max_records)
        
        # Download metadata
        logger.info("\n📥 Step 3: Downloading Metadata...")
        metadata_gz = self.download_file(
            self.BOOKS_METADATA_URL,
            "Books_5.json.gz"
        )
        
        logger.info("\n✅ Dataset preparation complete!")
        logger.info("\nDataset Statistics:")
        logger.info(f"  Reviews: {len(df_reviews):,}")
        logger.info(f"  Users: {df_reviews['reviewerID'].nunique():,}")
        logger.info(f"  Items: {df_reviews['asin'].nunique():,}")
        
        if 'overall' in df_reviews.columns:
            logger.info(f"  Avg Rating: {df_reviews['overall'].mean():.2f}")
        
        logger.info("\n📁 Files created:")
        logger.info(f"  - {reviews_csv}")
        logger.info(f"  - {metadata_gz}")
        
        return df_reviews


def main():
    """Main execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Download Amazon Books Dataset')
    parser.add_argument(
        '--max-records',
        type=int,
        default=None,
        help='Maximum number of records to process (default: all)'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/raw',
        help='Output directory for data files'
    )
    
    args = parser.parse_args()
    
    downloader = BooksDatasetDownloader(args.data_dir)
    downloader.download_and_prepare(max_records=args.max_records)


if __name__ == "__main__":
    main()
