"""
Extract image URLs and titles from metadata.json.gz
Converts Python dict format to CSV for fast loading
"""
import gzip
import ast
import pandas as pd
import os

def extract_metadata():
    """Extract asin, title, and image URL from metadata.json.gz"""
    
    print("Reading metadata.json.gz (3.3GB, may take 1-2 minutes)...")
    
    data = []
    errors = 0
    
    with gzip.open('data/raw/metadata.json.gz', 'rt', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i % 10000 == 0:
                print(f"  Processed {i:,} lines... ({len(data):,} valid records)")
            
            try:
                # Parse Python dict format (single quotes)
                record = ast.literal_eval(line.strip())
                
                # Extract only what we need
                asin = record.get('asin', '')
                title = record.get('title', '')
                imUrl = record.get('imUrl', '')
                categories = record.get('categories', [])
                
                # Get the first meaningful category
                category = 'Electronics'
                if categories and len(categories) > 0:
                    if isinstance(categories[0], list) and len(categories[0]) > 0:
                        # Take the first category in the first path
                        category = str(categories[0][0])
                
                if asin:  # Only add if we have an asin
                    data.append({
                        'asin': asin,
                        'title': title,
                        'imUrl': imUrl,
                        'category': category
                    })
            except:
                errors += 1
    
    print(f"\n✅ Parsed {len(data):,} products")
    print(f"⚠️  {errors:,} lines had parsing errors")
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['asin'])
    print(f"✅ After deduplication: {len(df):,} unique products")
    
    # Count products with images
    has_image = df['imUrl'].notna() & (df['imUrl'] != '')
    print(f"📷 Products with images: {has_image.sum():,} ({100*has_image.sum()/len(df):.1f}%)")
    
    # Save to CSV
    output_path = 'data/processed/metadata_images.csv'
    df.to_csv(output_path, index=False)
    
    file_size = os.path.getsize(output_path) / (1024**2)  # MB
    print(f"\n💾 Saved to: {output_path}")
    print(f"📊 File size: {file_size:.1f} MB")
    
    return df

if __name__ == "__main__":
    df = extract_metadata()
    
    print("\n" + "="*60)
    print("Sample records:")
    print(df.head(3))
