import pandas as pd
import ast

# Load sample data
df = pd.read_csv('data/processed/metadata.csv', nrows=100, low_memory=False)
df = df.drop_duplicates(subset=['item_id'])

print(f"Loaded {len(df)} unique items")

# Check style column
print("\n=== Sample style values ===")
for i in range(min(10, len(df))):
    style = df.iloc[i]['style']
    print(f"{i}: {style}")
    try:
        parsed = ast.literal_eval(str(style)) if pd.notna(style) else {}
        print(f"   Parsed: {parsed}")
        if isinstance(parsed, dict) and 'Format:' in parsed:
            print(f"   Format: {parsed['Format:']}")
    except Exception as e:
        print(f"   Error: {e}")

# Extract categories
def extract_category(style_val):
    if pd.notna(style_val) and str(style_val) != 'nan':
        try:
            style_dict = ast.literal_eval(str(style_val))
            if isinstance(style_dict, dict):
                if 'Format:' in style_dict:
                    format_val = str(style_dict['Format:']).strip()
                    if format_val and format_val != '':
                        return format_val
        except:
            pass
    return 'Electronics'

df['category'] = df['style'].apply(extract_category)
print("\n=== Category distribution ===")
print(df['category'].value_counts())
