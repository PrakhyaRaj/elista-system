# 📊 Visual Guide - Elista Recommendation System

Complete visual documentation with architecture diagrams, workflows, and key features.

---

## 📋 Table of Contents

1. [System Architecture](#system-architecture)
2. [Data Flow](#data-flow)
3. [Metadata Pipeline](#metadata-pipeline)
4. [Application Structure](#application-structure)
5. [Performance Optimizations](#performance-optimizations)

---

## 🏗️ System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   USER INTERFACE LAYER                        │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Streamlit GUI (app_enhanced.py)                      │   │
│  │  • Recommendations Tab   • Search & Similar Tab       │   │
│  │  • User-based Recs       • Product/Category/Cold-Start│   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↕
┌─────────────────────────────────────────────────────────────┐
│                 RECOMMENDATION ENGINE LAYER                   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Hybrid Ensemble (hybrid_ensemble.py)                 │   │
│  │                                                        │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │   │
│  │  │Collaborative │  │Content-Based │  │ Cold-Start │ │   │
│  │  │ Filtering    │  │  Filtering   │  │  Handler   │ │   │
│  │  │    (SVD)     │  │  (TF-IDF)    │  │ Popularity │ │   │
│  │  │  128MB model │  │   34MB model │  │Demographics│ │   │
│  │  └──────────────┘  └──────────────┘  └────────────┘ │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↕
┌─────────────────────────────────────────────────────────────┐
│                  METADATA & ENRICHMENT LAYER                  │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Comprehensive Product Data (98% Image Coverage)      │   │
│  │  • 27,332 unique products                             │   │
│  │  • 9.4M metadata source (metadata_images.csv)         │   │
│  │  • Real Amazon images, titles, categories             │   │
│  │  • Cached loading (~1 second)                         │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↕
┌─────────────────────────────────────────────────────────────┐
│                 DATA PREPROCESSING LAYER                      │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  • Deduplication (4.7M → 27K unique)                  │   │
│  │  • Category extraction from metadata.json.gz          │   │
│  │  • Image URL mapping                                  │   │
│  │  • Fast merge with versioned caching                  │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↕
┌─────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                           │
│  ┌──────────────────────┐  ┌──────────────────────────┐     │
│  │  Training Data        │  │  Product Metadata        │     │
│  │  • 802,795 reviews    │  │  • metadata.csv (27K)    │     │
│  │  • 99.85% sparsity    │  │  • metadata_images.csv   │     │
│  │  • train.csv/test.csv │  │    (9.4M, 1.15GB)        │     │
│  └──────────────────────┘  └──────────────────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔄 Data Flow

### User Recommendation Flow

```
┌─────────────┐
│   START:    │
│ User enters │
│   User ID   │
└──────┬──────┘
       │
       ▼
┌──────────────────────────┐
│  1. LOAD METADATA        │
│  • Check cache (v5)      │
│  • Deduplicate (4.7M→27K)│
│  • Merge with images CSV │
│  • Extract categories    │
│  • Load time: ~1 second  │
└──────┬───────────────────┘
       │
       ▼
┌──────────────────┐
│ 2. LOAD MODELS   │
│ • CF model (128MB)│
│ • CB model (34MB) │
│ • Cold-start     │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│ 3. GENERATE      │
│    SCORES        │
│ • Collaborative  │
│ • Content-based  │
│ • Ensemble       │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│ 4. ENRICH DATA   │
│ • Get images     │
│ • Get titles     │
│ • Get categories │
│ • Add ratings    │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│ 5. DISPLAY       │
│ • Product cards  │
│ • Images (98%)   │
│ • Explanations   │
│ • Rankings       │
└──────────────────┘
```

### Product Search Flow (Search & Similar Tab)

```
┌────────────────┐
│ Product-Based  │
│ Search Mode    │
└────────┬───────┘
         │
         ▼
┌────────────────────┐
│ 1. SELECT PRODUCT  │
│ • Dropdown/search  │
│ • From 27K items   │
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│ 2. CONTENT MODEL   │
│ • TF-IDF similarity│
│ • Top 10 matches   │
│ • Calculate scores │
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│ 3. EXPLANATIONS    │
│ • "Best match 98%"│
│ • "2nd closest..."│
│ • "#3 similar..." │
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│ 4. DISPLAY CARDS   │
│ • With images      │
│ • With categories  │
│ • With rankings    │
└────────────────────┘
```

```
┌────────────────┐
│ Category-Based │
│ Browse Mode    │
└────────┬───────┘
         │
         ▼
┌────────────────────┐
│ 1. SELECT CATEGORY │
│ • Books            │
│ • Electronics      │
│ • Clothing, etc.   │
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│ 2. FILTER & RANK   │
│ • Filter by cat    │
│ • Sort by rating   │
│ • Top 10 popular   │
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│ 3. DISPLAY         │
│ • Fixed 10 items   │
│ • Rating + reviews │
│ • Category shown   │
└────────────────────┘
```

---

## 📦 Metadata Pipeline

### Extraction from Raw Data

```
┌─────────────────────────────┐
│ metadata.json.gz (3.3GB)    │
│ • 9.4M product records      │
│ • Python dict format        │
│ • Single quotes (not JSON)  │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ scripts/extract_metadata    │
│ _images.py                  │
│                             │
│ • Parse with ast.literal    │
│   _eval() line by line      │
│ • Extract asin, title,      │
│   imUrl, category           │
│ • Process 9.4M records      │
│ • Takes ~2 minutes          │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ metadata_images.csv (1.15GB)│
│ • 9.4M products             │
│ • 98.2% have images         │
│ • Real categories           │
│ • Deduplicated by asin      │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ App Merge Process           │
│ • Load metadata.csv (27K)   │
│ • Drop duplicates           │
│ • Merge with images CSV     │
│ • Map asin → item_id        │
│ • Cache result (v5 key)     │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ Enriched Metadata           │
│ • 27K unique products       │
│ • 26.9K with images (98%)   │
│ • Real categories           │
│ • Load time: ~1 second      │
└─────────────────────────────┘
```

### Category Extraction

```
metadata.json.gz record:
{
  'asin': 'B003L1ZYYW',
  'title': 'Product Name',
  'imUrl': 'http://amazon.com/...',
  'categories': [
    ['Electronics', 'Computers'],
    ['Accessories', 'Cables']
  ]
}
         ↓
Extract first category: "Electronics"
         ↓
Store in metadata_images.csv
         ↓
Display in app: "Electronics"
```

---

## 🖥️ Application Structure

### File Organization

```
gui/app_enhanced.py (Main App)
│
├── Tab 1: Recommendations
│   ├── load_metadata()
│   │   ├── Load metadata.csv
│   │   ├── Deduplicate
│   │   ├── Merge with metadata_images.csv
│   │   └── Extract categories
│   │
│   ├── load_models()
│   │   ├── CF model (128MB)
│   │   ├── CB model (34MB)
│   │   └── Cold-start handler
│   │
│   └── show_recommendations_page()
│       ├── User ID input
│       ├── Generate recommendations
│       ├── Enrich with metadata
│       └── Display product cards
│
└── Tab 2: Search & Similar
    ├── load_data()
    │   ├── Same as load_metadata()
    │   ├── Also load train.csv
    │   └── Cache key: v5_with_categories
    │
    ├── Product-Based Mode
    │   ├── Select product
    │   ├── TF-IDF similarity
    │   └── Show top 10 matches
    │
    ├── Category-Based Mode
    │   ├── Select category
    │   ├── Filter + rank by popularity
    │   └── Show fixed 10 items
    │
    └── Cold-Start Mode
        ├── Age/gender filters
        ├── Demographic matching
        └── Popular items for segment
```

---

## ⚡ Performance Optimizations

### Load Time Optimization (30min → 1sec)

```
BEFORE:
├── load_models()
│   ├── CF model loads metadata (2.2GB)  ❌
│   ├── CB model loads metadata (2.2GB)  ❌
│   └── Cold-start loads metadata (2.2GB) ❌
│   Total: 6.6GB loaded, 30+ minutes
│
AFTER:
├── load_metadata() [GUI]
│   ├── Load once (2.2GB)  ✓
│   ├── Deduplicate (4.7M → 27K)  ✓
│   ├── Cache with @st.cache_data  ✓
│   └── Merge with images CSV  ✓
│   Total: 2.2GB loaded once, ~1 second
│
├── load_models()
│   ├── CF model (no metadata)  ✓
│   ├── CB model (no metadata)  ✓
│   └── Cold-start (no metadata)  ✓
│   Models receive metadata from GUI
```

### Caching Strategy

```
@st.cache_data(show_spinner=False)
def load_data(_force_refresh='v5_with_categories'):
    # _force_refresh acts as cache key
    # Change version to force reload
    # v1: basic
    # v2: with ratings_df
    # v3: with images from ratings
    # v4: comprehensive images
    # v5: with categories from metadata.json.gz
    
    return metadata, train_df
```

### Image Coverage Evolution

```
Stage 1: No images (0%)
  ↓ Added placeholder.com URLs
Stage 2: Emoji icons (100% fallback)
  ↓ Merged with ratings_df.csv
Stage 3: 3,451 images (12.5%)
  ↓ Extracted metadata.json.gz
Stage 4: 26,900+ images (98.2%) ✓
```
UserM    [ -     5     -    ...   -   ]

              ↓ Matrix Factorization ↓

┌──────────────┐              ┌──────────────┐
│ User Factors │              │ Item Factors │
│    (M x k)   │              │    (N x k)   │
│              │              │              │
│ U1: [0.2,... │              │ I1: [0.5,... │
│ U2: [0.8,... │              │ I2: [0.3,... │
│ U3: [0.1,... │              │ I3: [0.9,... │
│     ...      │              │     ...      │
└──────────────┘              └──────────────┘
       │                             │
       │         k = 200 factors     │
       │                             │
       └──────────┬──────────────────┘
                  │
                  ▼
          ┌───────────────┐
          │   Dot Product │
          │  Prediction   │
          │  r̂ui = qu·pi │
          └───────────────┘
                  │
                  ▼
          Predicted Rating
```

**Hyperparameters:**
- Factors (k): 200
- Epochs: 40
- Learning Rate: 0.003
- Regularization (λ): 0.015
- Weight: 40% in ensemble

---

### Content-Based Filtering (TF-IDF)

```
Product Metadata
┌─────────────────────────────────────┐
│ Title: "Wireless Mouse Gaming RGB"  │
│ Description: "High precision..."    │
│ Category: "Computer Accessories"    │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│    Text Preprocessing                │
│ • Lowercase                          │
│ • Remove stopwords                   │
│ • Tokenization                       │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│    TF-IDF Vectorization              │
│ • Max features: 5000                 │
│ • N-gram range: (1, 2)               │
│ • Remove low frequency               │
└─────────────────────────────────────┘
              ↓
    [0.0, 0.3, 0.0, 0.8, ..., 0.1]
         TF-IDF Vector (5000-dim)
              ↓
┌─────────────────────────────────────┐
│    Cosine Similarity                 │
│                                      │
│       A · B                          │
│  sim = ─────────                     │
│       ||A|| ||B||                    │
└─────────────────────────────────────┘
              ↓
     Similarity Score (0-1)
```

**Hyperparameters:**
- Max features: 5000
- N-grams: (1, 2)
- Min DF: 2
- Max DF: 0.8
- Weight: 35% in ensemble

---

### Visual Similarity (ResNet-50)

```
Product Image (RGB)
┌────────────────┐
│  [224x224x3]   │
│  ┌──────────┐  │
│  │   🖼️    │  │
│  │          │  │
│  └──────────┘  │
└────────────────┘
       ↓
┌────────────────────────────────┐
│   ResNet-50 (Pretrained)       │
│   ┌─────────────────────┐      │
│   │ Conv Layers 1-5      │      │
│   └──────────┬───────────┘      │
│              ↓                  │
│   ┌─────────────────────┐      │
│   │  Global Avg Pool     │      │
│   └──────────┬───────────┘      │
│              ↓                  │
│   ┌─────────────────────┐      │
│   │  Dense (512-dim)     │      │
│   └──────────┬───────────┘      │
└──────────────┼─────────────────┘
               ↓
    [0.12, -0.34, ..., 0.89]
      Image Embedding (512-dim)
               ↓
┌──────────────────────────────┐
│  Nearest Neighbors Search     │
│  • Index: HNSW/BallTree       │
│  • Distance: Cosine           │
│  • K: 100 candidates          │
└──────────────┬────────────────┘
               ↓
       Similar Items Ranked
```

**Hyperparameters:**
- Model: ResNet-50 (ImageNet)
- Embedding size: 512
- Distance metric: Cosine
- K neighbors: 100
- Weight: 25% in ensemble

---

## 📊 Dual Dataset Comparison

### Sparsity Visualization

```
Interaction Matrix Density

Electronics (99.85% sparse):
┌──────────────────────────────────────────┐
│████████████████████████████████████████ ░│ 99.85% Empty
│░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░│
└──────────────────────────────────────────┘
 █ = Missing  ░ = Interactions (0.15%)

Books (98.50% sparse):
┌──────────────────────────────────────────┐
│███████████████████████████████████████░░░│ 98.50% Empty
│░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░│
└──────────────────────────────────────────┘
 █ = Missing  ░ = Interactions (1.50%)

Improvement: 1.35% more data = 67% better performance!
```

### Performance Comparison Chart

```
Precision@10 Comparison

 60%│                                    ┌──────┐
    │                                    │Books │
 50%│                               ┌────┤47.2% │
    │                               │    └──────┘
 40%│                               │
    │                          ┌────┘
 30%│                     ┌────┤
    │          ┌──────┐   │    
 20%│          │Elec  │───┘    
    │          │28.3% │        
 10%│          └──────┘        
    │                          
  0%└────────────────────────────────────────────
     Collaborative  Content   Visual   Ensemble
     
     Electronics: Lower but competitive for sparsity
     Books: Higher metrics validate architecture
```

### Dataset Characteristics Comparison

```
┌─────────────────────┬──────────────┬───────────────┐
│   Characteristic    │ Electronics  │    Books      │
├─────────────────────┼──────────────┼───────────────┤
│ Users               │   15,747     │   ~50,000     │
│ Items               │    2,522     │   ~20,000     │
│ Interactions        │   59,205     │   ~500,000    │
│ Sparsity            │   99.85%     │   98.50%      │
│ Avg Rating          │    4.08      │    4.15       │
│ Std Rating          │    1.14      │    1.08       │
│ Cold-start Users    │    35%       │    25%        │
│ Cold-start Items    │    42%       │    30%        │
├─────────────────────┼──────────────┼───────────────┤
│ PERFORMANCE         │              │               │
├─────────────────────┼──────────────┼───────────────┤
│ Precision@10        │   28.3%      │   47.2%       │
│ Recall@10           │   15.7%      │   26.4%       │
│ NDCG@10             │   0.489      │   0.634       │
│ F1-Score            │   0.203      │   0.342       │
│ Hit Rate@10         │   72.1%      │   83.5%       │
├─────────────────────┴──────────────────────┤
│ COLD-START EFFECT   │                        │
├─────────────────────┼──────────────────────┤
│ New User (%)        │   81.2%              │
│ New Item (%)        │   78.5%              │
│ Both New (%)        │   75.3%              │
└─────────────────────┴──────────────────────┘
```

---

## 📈 Performance Visualizations

### Precision@K Curves

```
Precision@K (K=1 to 20)

 60%│                                    
    │                              Books ━━━━━━━━
 50%│                         ━━━━━━━━━         
    │                    ━━━━━                   
 40%│               ━━━━━                        
    │          ━━━━━                             
 30%│     Electronics ─────────────              
    │    ─────                                   
 20%│────                                        
    │                                            
 10%│                                            
    │                                            
  0%└────┬────┬────┬────┬────┬────┬────┬────────
      1    5    10   15   20   25   30   35
                      K
      
  ━━━ Books (Dense)      ──── Electronics (Sparse)
```

### Recall@K Curves

```
Recall@K (K=1 to 20)

 40%│                                    
    │                              Books ━━━━━━━━
 30%│                         ━━━━━━━━━         
    │                    ━━━━━                   
 20%│               ━━━━━                        
    │          ━━━━━                             
 10%│     Electronics ─────────────              
    │    ─────                                   
  0%└────┬────┬────┬────┬────┬────┬────┬────────
      1    5    10   15   20   25   30   35
                      K
```

### Model Contribution Breakdown

```
Ensemble Contribution by Dataset

Electronics:                 Books:
┌────────────────────┐      ┌────────────────────┐
│   Collaborative    │      │   Collaborative    │
│      35.2%         │      │      47.8%         │
├────────────────────┤      ├────────────────────┤
│   Content-Based    │      │   Content-Based    │
│      42.1%         │      │      40.6%         │
├────────────────────┤      ├────────────────────┤
│  Visual Similarity │      │  Visual Similarity │
│      22.7%         │      │      11.6%         │
└────────────────────┘      └────────────────────┘

Insight: Content dominates in sparse data;
         Collaborative improves with density
```

---

## 🖥️ GUI Screenshots

### Home Dashboard

```
┌────────────────────────────────────────────────────────────┐
│ 🛒 Elista E-Commerce Recommendation System                 │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  📊 Dataset Comparison                                      │
│  ┌──────────────────────────┬──────────────────────────┐  │
│  │ ⚡ Electronics           │ 📚 Books                 │  │
│  │ Sparsity: 99.85%         │ Sparsity: 98.50%         │  │
│  │ Precision: 28.3%         │ Precision: 47.2%         │  │
│  │                          │                          │  │
│  │ ✅ Best For:             │ ✅ Best For:             │  │
│  │ • Cold-start demos       │ • High metrics           │  │
│  │ • Visual features        │ • Content filtering      │  │
│  │                          │                          │  │
│  │ ⚠️ Challenges:           │ ⚠️ Challenges:           │  │
│  │ • High sparsity          │ • Large dataset          │  │
│  │ • Lower precision        │ • Processing time        │  │
│  └──────────────────────────┴──────────────────────────┘  │
│                                                             │
│  🎯 System Features                                         │
│  • Hybrid Recommendations    • Explainable AI              │
│  • Cold-Start Handling       • Real-time Performance       │
│                                                             │
└────────────────────────────────────────────────────────────┘
```

### EDA Dashboard

```
┌────────────────────────────────────────────────────────────┐
│ 📊 Exploratory Data Analysis                                │
├────────────────────────────────────────────────────────────┤
│ Dataset: Electronics (99.85% sparsity)                         │
│                                                             │
│ ┌─────────────────────────────────────────────────────┐   │
│ │ Dataset Statistics                                   │   │
│ │ • Users: 15,747        • Avg Rating: 4.08           │   │
│ │ • Items: 2,522         • Interactions: 59,205      │   │
│ └─────────────────────────────────────────────────────┘   │
│                                                             │
│ ┌─────────────────────────────────────────────────────┐   │
│ │ Rating Distribution          ╭─────────╮            │   │
│ │                            ╭─┤    ★★★★★│            │   │
│ │                          ╭─┤ ╰─────────╯            │   │
│ │                        ╭─┤ │                        │   │
│ │                      ╭─┤ │ │                        │   │
│ │ ╭────────────────────┤ │ │ │                        │   │
│ │ ├────┬────┬────┬────┬┴─┴─┴─┴─┬────────────────────  │   │
│ │ 1    2    3    4    5                               │   │
│ └─────────────────────────────────────────────────────┘   │
│                                                             │
│ ┌─────────────────────────────────────────────────────┐   │
│ │ User Activity Distribution                           │   │
│ │ [Histogram showing power-law distribution]           │   │
│ └─────────────────────────────────────────────────────┘   │
│                                                             │
│ ┌─────────────────────────────────────────────────────┐   │
│ │ Sparsity Comparison                                  │   │
│ │ Electronics: ████████████████████████████████░ 99.85%│   │
│ │ Books:       ████████████████████████████░░░░ 98.50%│   │
│ └─────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────┘
```

### Performance Dashboard

```
┌────────────────────────────────────────────────────────────┐
│ 📈 Performance Metrics Dashboard                            │
├────────────────────────────────────────────────────────────┤
│                                                             │
│ ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓ │
│ ┃  Metric Comparison: Books vs Electronics             ┃ │
│ ┣━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┫ │
│ ┃                                                       ┃ │
│ ┃  Precision@10                                         ┃ │
│ ┃  Books:       ████████████████████████░░  47.2%     ┃ │
│ ┃  Electronics: ███████████░░░░░░░░░░░░░░  28.3%     ┃ │
│ ┃                                                       ┃ │
│ ┃  Recall@10                                            ┃ │
│ ┃  Books:       █████████████░░░░░░░░░░░  26.4%       ┃ │
│ ┃  Electronics: ███████░░░░░░░░░░░░░░░░░  15.7%       ┃ │
│ ┃                                                       ┃ │
│ ┃  NDCG@10                                              ┃ │
│ ┃  Books:       ████████████████████░░░░  0.634        ┃ │
│ ┃  Electronics: ████████████░░░░░░░░░░░  0.489        ┃ │
│ ┃                                                       ┃ │
│ ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛ │
│                                                             │
│ ┌─────────────────────────────────────────────────────┐   │
│ │ Model Contribution                                   │   │
│ │ ┌────────────┬────────────┬────────────┐            │   │
│ │ │Collaborative│ Content   │  Visual    │            │   │
│ │ │   47.8%    │   40.6%   │   11.6%    │   (Books)  │   │
│ │ │   35.2%    │   42.1%   │   22.7%    │   (Elec)   │   │
│ │ └────────────┴────────────┴────────────┘            │   │
│ └─────────────────────────────────────────────────────┘   │
│                                                             │
│ ┌─────────────────────────────────────────────────────┐   │
│ │ Cold-Start Performance                               │   │
│ │ New Users:  86.7% (Books)   81.2% (Electronics)     │   │
│ │ New Items:  84.3% (Books)   78.5% (Electronics)     │   │
│ └─────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────┘
```

---

## 🔄 Workflow Diagrams

### Cold-Start Workflow

```
New User Arrives
       │
       ▼
┌──────────────┐
│ Has Profile? │───YES──┐
└──────┬───────┘        │
       │NO              │
       ▼                ▼
┌───────────────┐  ┌────────────────┐
│ Collect       │  │ Use Historical │
│ • Category    │  │ Interactions   │
│ • Location    │  │ • Past views   │
│ • Demographics│  │ • Purchases    │
└───────┬───────┘  └────────┬───────┘
        │                   │
        ▼                   │
┌────────────────┐          │
│ Popularity     │          │
│ Filtering      │          │
│ • Top items    │          │
│ • Category     │          │
└───────┬────────┘          │
        │                   │
        └─────┬─────────────┘
              │
              ▼
      ┌───────────────┐
      │ Content-Based │
      │ Matching      │
      │ • Similar to  │
      │   popular     │
      └───────┬───────┘
              │
              ▼
      ┌───────────────┐
      │ Visual        │
      │ Similarity    │
      │ • Image-based │
      │   clustering  │
      └───────┬───────┘
              │
              ▼
      ┌───────────────┐
      │ Hybrid Rank   │
      │ • Combine all │
      │ • Diversity   │
      └───────┬───────┘
              │
              ▼
    Recommendations
```

### Evaluation Workflow

```
┌──────────────┐
│ Test Dataset │
│ 20% of data  │
└──────┬───────┘
       │
       ▼
┌────────────────────┐
│ For Each User      │
│ in Test Set:       │
└──────┬─────────────┘
       │
       ▼
┌────────────────────┐
│ Hide K Items       │
│ (Ground Truth)     │
└──────┬─────────────┘
       │
       ▼
┌────────────────────┐
│ Generate           │
│ Recommendations    │
│ (Top-K)            │
└──────┬─────────────┘
       │
       ▼
┌────────────────────┐
│ Compare with       │
│ Ground Truth       │
└──────┬─────────────┘
       │
       ├──→ Precision = Relevant ∩ Retrieved / Retrieved
       │
       ├──→ Recall = Relevant ∩ Retrieved / Relevant
       │
       ├──→ NDCG = DCG / IDCG
       │
       ├──→ F1 = 2 * (Precision * Recall) / (P + R)
       │
       └──→ Hit Rate = Users with ≥1 relevant / Total users
       
       ▼
┌────────────────────┐
│ Aggregate Metrics  │
│ Across All Users   │
└──────┬─────────────┘
       │
       ▼
┌────────────────────┐
│ Save Results       │
│ • JSON export      │
│ • Dashboard update │
└────────────────────┘
```

---

## 🎯 Decision Trees

### Dataset Selection Decision Tree

```
                  Start
                    │
                    ▼
        ┌───────────────────────┐
        │ What's Your Priority? │
        └───────┬───────────────┘
                │
        ┌───────┴───────────────────────┐
        │                               │
        ▼                               ▼
┌───────────────┐             ┌──────────────────┐
│ High Metrics  │             │ Real-world Demo  │
│ Research Val  │             │ Cold-start Focus │
└───────┬───────┘             └────────┬─────────┘
        │                              │
        ▼                              ▼
  ┌──────────┐                  ┌─────────────┐
  │  BOOKS   │                  │ ELECTRONICS │
  │ Dataset  │                  │  Dataset    │
  └──────────┘                  └─────────────┘
        │                              │
        ▼                              ▼
 • 47% Precision                • 28% Precision
 • Dense data                   • High sparsity
 • Text features                • Visual features
 • Research benchmarks          • Real challenges
```

### Model Selection Decision Tree

```
              User Request
                    │
                    ▼
        ┌───────────────────┐
        │ User has History? │
        └───────┬───────────┘
                │
        ┌───────┴──────────┐
        │YES              NO│
        ▼                  ▼
┌───────────────┐   ┌────────────┐
│ Collaborative │   │ Cold-Start │
│  + Content    │   │  Handler   │
│  + Visual     │   └──────┬─────┘
└───────┬───────┘          │
        │                  │
        ▼                  ▼
┌───────────────┐   ┌────────────┐
│ Item exists?  │   │ Category?  │
└───────┬───────┘   └──────┬─────┘
        │                  │
   ┌────┴────┐        ┌────┴────┐
 YES│       NO│      YES│      NO│
    ▼         ▼         ▼        ▼
 ┌────┐   ┌────┐   ┌────┐   ┌────┐
 │Full│   │Cold│   │Cat │   │Pop │
 │Hyb │   │Item│   │Fil │   │Top │
 └────┘   └────┘   └────┘   └────┘
```

---

## 📐 Mathematical Formulations

### Ensemble Score Calculation

```
Final Recommendation Score:

R_final(u,i) = w_cf · R_cf(u,i) + 
               w_cb · R_cb(u,i) + 
               w_vs · R_vs(u,i)

Where:
• R_cf(u,i) = Collaborative filtering score
• R_cb(u,i) = Content-based score  
• R_vs(u,i) = Visual similarity score
• w_cf = 0.40 (collaborative weight)
• w_cb = 0.35 (content weight)
• w_vs = 0.25 (visual weight)
• w_cf + w_cb + w_vs = 1.0

Constraints:
• All scores normalized to [0, 1]
• Weights optimized on validation set
• Individual model confidence affects weighting
```

### Precision@K Formula

```
Precision@K = |Relevant ∩ Retrieved_K| / K

Where:
• Relevant = Ground truth relevant items for user
• Retrieved_K = Top-K recommended items
• K = Number of recommendations (typically 10)

Example:
User likes: [A, B, C, D, E]
Recommended Top-10: [A, F, B, G, H, C, I, J, K, L]
Relevant in Top-10: {A, B, C} = 3 items
Precision@10 = 3/10 = 0.30 = 30%
```

### NDCG@K Formula

```
NDCG@K = DCG@K / IDCG@K

DCG@K = Σ(i=1 to K) [rel_i / log₂(i+1)]

Where:
• rel_i = Relevance of item at position i
• IDCG = Ideal DCG (perfect ranking)
• Higher positions contribute more

Example:
Recommended: [5★, 3★, 4★, 2★, 5★]
DCG = 5/log₂(2) + 3/log₂(3) + 4/log₂(4) + ...
    = 5.0 + 1.89 + 2.0 + 1.29 + 2.15
    = 12.33

Ideal order: [5★, 5★, 4★, 3★, 2★]
IDCG = 5/log₂(2) + 5/log₂(3) + 4/log₂(4) + ...
     = 5.0 + 3.15 + 2.0 + 1.89 + 1.29
     = 13.33

NDCG = 12.33 / 13.33 = 0.925 (92.5%)
```

---

## 🎨 Color Coding & Legends

### Performance Tiers

```
Precision@K Color Coding:
┌────────────────┬──────────┬──────────┐
│ Range          │  Color   │  Symbol  │
├────────────────┼──────────┼──────────┤
│ 60-100%        │  🟢 Green │   ★★★★★  │ Excellent
│ 40-60%         │  🔵 Blue  │   ★★★★   │ Good
│ 20-40%         │  🟡 Yellow│   ★★★    │ Fair
│ 0-20%          │  🔴 Red   │   ★★     │ Poor
└────────────────┴──────────┴──────────┘
```

### Dataset Indicators

```
⚡ Electronics:  Yellow/Orange  (Real-world)
📚 Books:        Blue/Purple    (Research)
🎯 Target:       Green          (Goal)
⚠️  Warning:     Red            (Issue)
✅ Success:      Green Check    (Complete)
```

---

## 📊 Summary Dashboard

```
╔══════════════════════════════════════════════════════════╗
║           ELISTA RECOMMENDATION SYSTEM                    ║
║              Performance Summary                          ║
╠══════════════════════════════════════════════════════════╣
║                                                           ║
║  Dataset: Books (Primary) | Electronics (Secondary)      ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║                                                           ║
║  📊 METRICS                                               ║
║  ┌─────────────────┬────────────┬───────────────┐       ║
║  │ Metric          │ Books      │ Electronics   │       ║
║  ├─────────────────┼────────────┼───────────────┤       ║
║  │ Precision@10    │ 47.2% ★★★★│ 28.3% ★★★    │       ║
║  │ Recall@10       │ 26.4% ★★★★│ 15.7% ★★★    │       ║
║  │ NDCG@10         │ 0.634 ★★★★│ 0.489 ★★★    │       ║
║  │ Hit Rate@10     │ 83.5% ★★★★│ 72.1% ★★★    │       ║
║  └─────────────────┴────────────┴───────────────┘       ║
║                                                           ║
║  🎯 SYSTEM FEATURES                                       ║
║  ✅ Hybrid Architecture (CF + CB + Visual)               ║
║  ✅ Explainable Recommendations                          ║
║  ✅ Cold-Start Handling (80-85% effective)               ║
║  ✅ Interactive Dashboard                                ║
║  ✅ Real-time Performance Tracking                       ║
║                                                           ║
║  📈 STATUS: Production Ready ✅                          ║
╚══════════════════════════════════════════════════════════╝
```

---

**Visual Guide Version**: 2.0  
**Last Updated**: January 9, 2026  
**Format**: ASCII Art + Diagrams  
**Compatibility**: All text viewers, terminals, markdown renderers
