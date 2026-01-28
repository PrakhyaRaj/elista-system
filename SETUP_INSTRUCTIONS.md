# 🚀 Elista Recommendation System - Quick Setup Guide

## Quick Navigation
- [Prerequisites](#prerequisites) → [Environment Setup](#environment-setup) → [Launch App](#launch-app) → [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **Storage**: 5GB free space
- **OS**: Windows/macOS/Linux

### Check Python Version
```powershell
python --version  # Should show 3.8.x or higher
```

---

## Environment Setup

### Step 1: Navigate to Project Directory
```powershell
cd "elista-system"
```

### Step 2: Activate Virtual Environment

**Virtual environment already exists!** Just activate it:

```powershell
# Windows PowerShell
.\elista\Scripts\Activate.ps1

# Windows CMD
elista\Scripts\activate.bat

# macOS/Linux
source elista/bin/activate
```

**Expected**: You'll see `(elista)` prefix in your terminal

**If activation fails** (Windows execution policy error):
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 3: Verify Installation (Optional)
```powershell
python -c "import streamlit, pandas, surprise; print('✅ All packages installed')"
```

---

## Launch App

### Run the Application

```powershell
# Make sure virtual environment is activated first!
streamlit run gui/app_enhanced.py
```

**Expected**: Browser opens automatically to `http://localhost:8501`

**If browser doesn't open**: Manually navigate to `http://localhost:8501`

---

## Using the Application

### Recommendations Tab
1. Enter a User ID (e.g., `A2SUAM1J3GNN3B`)
2. Adjust slider for number of recommendations (5-20)
3. Click "Get Recommendations"
4. View products with images, ratings, and categories

### Search & Similar Items Tab

**Product-Based**:
- Select or type a product name
- Get 10 similar products
- See similarity percentages

**Category-Based**:
- Choose category (Books, Electronics, Clothing, etc.)
- Browse 10 popular products
- Fixed at 10 items per category

**Cold-Start**:
- For new users
- Filter by age and gender
- Get demographic-based recommendations

---

## Data Files

### Already Included
- ✅ `data/processed/metadata.csv` - Product metadata (27K unique)
- ✅ `data/processed/train.csv` - Training interactions (802K)
- ✅ `data/processed/test.csv` - Test split
- ✅ `models/saved_models/electronics/` - Pre-trained models

### Optional: Re-extract Metadata
If you want to regenerate metadata with images from raw source:

```powershell
python scripts/extract_metadata_images.py
```

**Takes**: ~2 minutes  
**Creates**: `data/processed/metadata_images.csv` (1.15GB)  
**Coverage**: 9.4M products, 98.2% with images

---

## Troubleshooting

### Common Issues

#### 1. ModuleNotFoundError: No module named 'surprise'
```powershell
pip install scikit-surprise
```

#### 2. Streamlit won't start
```powershell
# Check if port 8501 is in use
netstat -an | findstr 8501

# Kill existing streamlit processes (Windows)
Get-Process | Where-Object {$_.ProcessName -eq 'streamlit'} | Stop-Process -Force

# Run again
streamlit run gui/app_enhanced.py
```

#### 3. Virtual Environment Activation Fails
```powershell
# Windows PowerShell execution policy fix
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Then try activating again
.\elista\Scripts\Activate.ps1
```

#### 4. "KeyError: 'title'" or Missing Columns
Clear Streamlit cache and restart:
```powershell
# Stop the app (Ctrl+C)
# Clear cache
streamlit cache clear

# Run again
streamlit run gui/app_enhanced.py
```

#### 5. Images Not Loading
Check if metadata_images.csv exists:
```powershell
Test-Path "data\processed\metadata_images.csv"
```

If not found, extract it:
```powershell
python scripts/extract_metadata_images.py
```

#### 6. Slow Loading (~30 seconds)
This is normal on first run. Subsequent runs should be ~1 second due to caching.

---

## Performance Tips

### Faster Loading
- Keep metadata_images.csv in `data/processed/`
- Don't modify CSV files (breaks cache)
- Use SSD for data storage if possible

### Memory Usage
- App uses ~2-3GB RAM normally
- Peak usage during model loading: ~4GB
- Close other applications if experiencing slowness

---

## File Locations

### Essential Files
```
data/processed/
├── metadata.csv           (Required - 4.7M rows)
├── metadata_images.csv    (Required - 9.4M products, 98% images)
├── train.csv              (Required - 802K samples)
└── test.csv               (Required - test split)

models/saved_models/electronics/
├── collaborative_model.pkl  (Required - 128MB)
└── content_model.pkl        (Required - 34MB)

data/raw/
├── Electronics_5.json.gz    (Optional - source reviews)
└── metadata.json.gz         (Optional - source metadata)
```

### Generated Files (Optional)
```
data/intermediate/
├── interaction_matrix.npz   (Auto-generated if missing)
└── *_features.csv           (Auto-generated if missing)
```

---

## Next Steps

### After Setup
1. ✅ Launch app: `streamlit run gui/app_enhanced.py`
2. ✅ Try Recommendations tab with User ID: `A2SUAM1J3GNN3B`
3. ✅ Explore Search & Similar tab
4. ✅ Test Cold-Start recommendations

### Optional Enhancements
- Extract metadata for even more products: `python scripts/extract_metadata_images.py`
- Generate synthetic data to reduce sparsity: `python scripts/augment_dataset.py`

---

## Support

### Need Help?
1. Check this guide's [Troubleshooting](#troubleshooting) section
2. Review error messages carefully
3. Check [README.md](README.md) for architecture details
4. See [VISUAL_GUIDE.md](VISUAL_GUIDE.md) for system diagrams

### Performance Benchmarks
- **Load Time**: ~1 second (after first run)
- **Recommendation Generation**: <500ms
- **Image Coverage**: 98.2%
- **Total Products**: 27,332 unique items
   - Coverage: 0.6234

✨ Complete! Results saved to: results/
```

### Output Files Created

```
data/
├── processed/
│   ├── train.csv              # Training data
│   ├── test.csv               # Test data
│   └── metadata.csv           # Item metadata
└── intermediate/
    ├── user_features.csv
    ├── item_features.csv
    └── interaction_matrix.npy

models/
└── saved_models/
    └── electronics/           # Or 'books'
        ├── collaborative.pkl
        ├── content_based.pkl
        └── visual.pkl

results/
├── training_summary.json      # Comprehensive metrics
├── evaluation_results.json
└── evaluation_summary.json
```

### What to Do Next
After pipeline completes:
```powershell
# Launch GUI to test recommendations
streamlit run gui\app_enhanced.py
```

---

## Path B: Interactive Notebooks Execution

### When to Use
- ✅ You want to understand each step
- ✅ You're learning recommendation systems
- ✅ You want to experiment with parameters
- ✅ You need detailed visualizations

### Notebook Execution Order

#### **Notebook 1: EDA Analysis** 
**File**: `notebooks/01_EDA_Analysis.ipynb`  
**Duration**: 5-10 minutes per dataset  
**When**: Run FIRST to understand your data

**Purpose**:
- Explore dataset statistics
- Analyze sparsity and distributions
- Identify cold-start users/items
- Compare datasets

**How to Run**:

**Option 1 - VS Code**:
```powershell
code notebooks\01_EDA_Analysis.ipynb
```
- Click "Select Kernel" → Choose "Python (elista)"
- Click "Run All" or execute cells one by one

**Option 2 - Jupyter Lab**:
```powershell
jupyter lab notebooks\01_EDA_Analysis.ipynb
```

**Critical Configuration** (Cell 4):
```python
# SET THIS VARIABLE
DATASET = 'electronics'  # Or 'books'
```

**What Happens**:
1. Loads raw dataset
2. Calculates statistics (users, items, sparsity)
3. Generates visualizations (ratings, distributions)
4. Analyzes cold-start problems
5. Saves summary to `results/eda_summary_{dataset}.json`

**Output Files**:
- `results/eda_summary_electronics.json`
- `results/eda_summary_books.json` (if you run for Books)

**Run for Both Datasets**:
1. Run with `DATASET = 'electronics'`
2. Change to `DATASET = 'books'`
3. Re-run all cells
4. Compare results in final cell

---

#### **Notebook 2: Model Training**
**File**: `notebooks/02_Model_Training.ipynb`  
**Duration**: 20-40 minutes per dataset  
**When**: Run SECOND (after EDA, or skip EDA and run directly)

**Purpose**:
- Train SVD++ (Collaborative Filtering)
- Train TF-IDF (Content-Based)
- Train ResNet-50 (Visual Similarity)
- Build Hybrid Ensemble
- Evaluate performance

**How to Run**:
```powershell
# VS Code
code notebooks\02_Model_Training.ipynb

# Jupyter Lab
jupyter lab notebooks\02_Model_Training.ipynb
```

**Critical Configuration** (Cell 4):
```python
# SET THIS VARIABLE
DATASET = 'electronics'  # Or 'books'
```

**What Happens**:

**Section 1-2**: Configuration & Data Loading (5 min)
- Loads config for selected dataset
- Preprocesses data (train/test split)
- Shows dataset characteristics

**Section 3**: Feature Engineering (5 min)
- Creates user features (interaction history, preferences)
- Creates item features (metadata, categories)
- Builds interaction matrix

**Section 4**: Train SVD++ Model (8-15 min)
- Collaborative filtering using matrix factorization
- Predicts ratings based on user-item patterns
- Saves to `models/saved_models/{dataset}/collaborative.pkl`

**Section 5**: Train TF-IDF Model (3-5 min)
- Content-based filtering using text features
- Computes item similarity from descriptions
- Saves to `models/saved_models/{dataset}/content_based.pkl`

**Section 6**: Train Visual Model (2-5 min)
- Visual similarity using ResNet-50
- Falls back to content-based if no images
- Saves to `models/saved_models/{dataset}/visual.pkl`

**Section 7**: Build Ensemble (2 min)
- Combines all models with weights (40%/35%/25%)
- Optimizes ensemble performance

**Section 8-9**: Generate & Evaluate (5 min)
- Produces recommendations for test users
- Calculates Precision@10, Recall@10, NDCG@10
- Compares with expected performance

**Section 10**: Save Results
- Saves models to `models/saved_models/{dataset}/`
- Saves metrics to `results/training_summary_{dataset}.json`

**Output Files**:
- `models/saved_models/electronics/*.pkl` (3 model files)
- `models/saved_models/books/*.pkl` (if running Books)
- `results/training_summary_electronics.json`
- `results/training_summary_books.json`

**Performance Expectations**:

| Dataset | Training Time | Expected Precision@10 |
|---------|--------------|---------------------|
| Electronics | 20-30 min | 20-35% |
| Books | 25-40 min | 40-55% |

**Training Notes**:
- SVD++ takes longest (10-15 min)
- Visual model may use fallback (no images)
- Ensemble typically outperforms individual models by 5-10%

---

#### **Notebook 3: Evaluation Analysis**
**File**: `notebooks/03_Evaluation_Analysis.ipynb`  
**Duration**: 5-10 minutes  
**When**: Run THIRD (after training at least one dataset)

**Purpose**:
- Deep dive into model performance
- Compare Electronics vs Books
- Analyze quality metrics (coverage, diversity)
- Generate insights and recommendations

**How to Run**:
```powershell
# VS Code
code notebooks\03_Evaluation_Analysis.ipynb

# Jupyter Lab
jupyter lab notebooks\03_Evaluation_Analysis.ipynb
```

**No Configuration Needed**: Automatically analyzes all trained models

**What Happens**:

**Section 1**: Load Training Results
- Reads `results/training_summary_*.json` files
- Checks which datasets have been trained

**Section 2-3**: Dataset Comparison
- Compares users, items, interactions
- Shows training/test split sizes

**Section 4**: Model Performance
- Compares Collaborative vs Content vs Ensemble
- Shows Precision, Recall, NDCG metrics

**Section 5**: Visual Comparison
- Interactive charts comparing datasets
- Bar plots for each metric

**Section 6**: Expected vs Actual
- Compares actual performance with predictions
- Identifies overperforming/underperforming areas

**Section 7**: Quality Metrics
- Coverage: % of items recommended
- Diversity: Variety in recommendations
- Novelty: Surprise factor

**Section 8**: Key Insights
- Automatic analysis of results
- Dataset-specific recommendations
- Model improvement suggestions

**Section 9**: Save Report
- Saves to `results/evaluation_report.json`
- Generates `results/evaluation_report.md`

**Output Files**:
- `results/evaluation_report.json`
- `results/evaluation_report.md` (human-readable)

**Prerequisites**:
Must have run training (Pipeline or Notebook 2) for at least one dataset

**Best Practice**:
Run this after training both datasets to see comprehensive comparison

---

### Notebook Workflow Summary

```
┌─────────────────────────────────────────────────────┐
│             NOTEBOOK EXECUTION ORDER                 │
├─────────────────────────────────────────────────────┤
│                                                      │
│  START → 01_EDA_Analysis.ipynb                      │
│          ├─ Set: DATASET = 'electronics'            │
│          ├─ Run all cells (5-10 min)                │
│          ├─ Review statistics & visualizations       │
│          └─ Output: results/eda_summary_*.json      │
│                                                      │
│  NEXT → 02_Model_Training.ipynb                     │
│          ├─ Set: DATASET = 'electronics'            │
│          ├─ Run all cells (20-40 min)               │
│          ├─ Monitor training progress               │
│          └─ Output: models/saved_models/*/          │
│                    results/training_summary_*.json  │
│                                                      │
│  THEN → [OPTIONAL] Repeat 01 & 02 for 'books'      │
│                                                      │
│  FINALLY → 03_Evaluation_Analysis.ipynb             │
│             ├─ No configuration needed              │
│             ├─ Run all cells (5-10 min)             │
│             ├─ Review performance comparison        │
│             └─ Output: results/evaluation_report.*  │
│                                                      │
└─────────────────────────────────────────────────────┘
```

---

## GUI Launch & Usage

### When to Launch GUI
**After** completing either:
- Path A: Pipeline execution, OR
- Path B: Notebook 2 (Model Training)

### Launch Command
```powershell
streamlit run gui\app_enhanced.py
```

**Expected Output**:
```
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501
```

Browser opens automatically at `http://localhost:8501`

### GUI Features

#### **Sidebar**

**1. Dataset Selection**
```
📊 Select Dataset
[ Electronics ▼ ]  ← Dropdown
```
- Switch between Electronics and Books
- System automatically loads corresponding models
- Shows dataset advantages/disadvantages

**2. Dataset Comparison**
Click to expand:
```
Electronics (99.85% sparsity)
✓ Real-world use case
✓ Visual similarity applicable
⚠️ High sparsity challenge

Books (98.50% sparsity)
✓ Better metrics
✓ Rich text metadata
⚠️ Less visual features
```

**3. Model Weights Display**
```
🤝 Collaborative: 40%
📝 Content-Based: 35%
🖼️ Visual: 25%
```

#### **Main Interface**

**Tab 1: User Search**
```
Enter User ID: [A123456789XYZ]
Number of Recommendations: [10]
[Get Recommendations]
```

**Output**: Top 10 personalized items with scores

**Tab 2: Cold-Start**
```
Browse items below...
[☑] Item A
[☐] Item B
[☑] Item C
[Generate Recommendations]
```

**Output**: Recommendations for users with no history

**Tab 3: Feedback**
- Rate recommendations
- Improve system accuracy

### GUI Troubleshooting

**Port Already in Use**:
```powershell
streamlit run gui\app_enhanced.py --server.port 8502
```

**GUI Not Loading**:
```powershell
# Kill existing Streamlit processes
Get-Process | Where-Object {$_.Name -like "*streamlit*"} | Stop-Process
```

---

## Configuration & Customization

### Edit Configuration File
```powershell
code config\config.yaml
```

### Key Sections

**1. Dataset Selection**
```yaml
data:
  active_dataset: electronics  # Change to 'books'
```

**2. Filtering Thresholds**
```yaml
datasets:
  electronics:
    min_interactions:
      user: 15    # Increase to reduce sparsity
      item: 10
  books:
    min_interactions:
      user: 20    # Higher quality filtering
      item: 50
```

**3. Model Weights**
```yaml
models:
  hybrid:
    weights:
      collaborative: 0.40  # Adjust these
      content: 0.35
      visual: 0.25
```

**4. Training Parameters**
```yaml
models:
  collaborative:
    n_factors: 100        # Matrix factorization dimensions
    n_epochs: 20          # Training iterations
  content:
    max_features: 1000    # TF-IDF vocabulary size
```

### After Editing Config
```powershell
# Re-run pipeline with new settings
python run_pipeline.py --dataset electronics
```

---

## Verification & Health Check

### Quick Health Check
```powershell
# All-in-one verification
python -c "import surprise, torch, streamlit, sklearn; print('✅ Packages OK')" ; `
Test-Path "data\raw\Electronics.csv" ; `
Test-Path "config\config.yaml" ; `
Get-ChildItem "models\saved_models" -Recurse -Filter "*.pkl" | Measure-Object | Select-Object -ExpandProperty Count
```

**Expected**: `✅ Packages OK`, `True`, `True`, number of model files

### Detailed Verification

**1. Check Datasets**
```powershell
Get-ChildItem "data\raw\*.csv" | Select-Object Name, @{N='Size (MB)';E={[math]::Round($_.Length/1MB,2)}}
```

**2. Check Trained Models**
```powershell
Get-ChildItem "models\saved_models" -Recurse -Filter "*.pkl" | Select-Object FullName
```

**3. Check Results**
```powershell
Get-ChildItem "results\*.json" | Select-Object Name, LastWriteTime
```

**4. Test Imports**
```powershell
python -c "from src.data_preprocessing import DataPreprocessor; print('✅ Imports work')"
```

---

## Troubleshooting

### Issue 1: Virtual Environment Won't Activate
**Error**: `Activate.ps1 cannot be loaded because running scripts is disabled`

**Solution**:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Issue 2: Package Installation Fails
**Error**: `ERROR: Could not build wheels for package X`

**Solution**:
```powershell
# Update build tools
python -m pip install --upgrade pip setuptools wheel

# Install problematic package separately
pip install package-name --no-cache-dir
```

### Issue 3: Dataset Not Found
**Error**: `FileNotFoundError: data/raw/Electronics.csv not found`

**Solution**:
```powershell
# For Books dataset
python scripts\download_books_dataset.py

# For Electronics - download from:
# http://jmcauley.ucsd.edu/data/amazon/
```

### Issue 4: Out of Memory During Training
**Error**: `MemoryError` or system freezes

**Solution** - Edit `config/config.yaml`:
```yaml
models:
  collaborative:
    n_factors: 50         # Reduce from 100
    n_epochs: 10          # Reduce from 20
  content:
    max_features: 500     # Reduce from 1000
```

### Issue 5: CUDA/GPU Issues
**Error**: `RuntimeError: CUDA out of memory`

**Solution**:
```powershell
# Force CPU-only mode
$env:CUDA_VISIBLE_DEVICES="-1"
python run_pipeline.py --dataset electronics
```

### Issue 6: Jupyter Kernel Not Found
**Error**: `No kernel found for 'elista'`

**Solution**:
```powershell
# Install and register kernel
pip install ipykernel
python -m ipykernel install --user --name=elista --display-name="Python (elista)"
```

### Issue 7: Streamlit Port Conflict
**Error**: `OSError: [Errno 98] Address already in use`

**Solution**:
```powershell
# Use different port
streamlit run gui\app_enhanced.py --server.port 8502

# Or kill existing process
Get-Process | Where-Object {$_.Name -like "*streamlit*"} | Stop-Process -Force
```

---

## Complete Workflow Examples

### Example 1: First-Time Setup (Electronics Only)
**Time**: ~50 minutes

```powershell
# 1. Setup (10 min)
python -m venv elista
.\elista\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Train (30 min)
python run_pipeline.py --dataset electronics

# 3. Launch (instant)
streamlit run gui\app_enhanced.py
```

### Example 2: Complete Analysis (Both Datasets)
**Time**: ~2 hours

```powershell
# 1. Setup (10 min)
python -m venv elista
.\elista\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Download Books (15 min)
python scripts\download_books_dataset.py

# 3. Train Electronics (30 min)
python run_pipeline.py --dataset electronics

# 4. Train Books (35 min)
python run_pipeline.py --dataset books

# 5. Launch GUI (instant)
streamlit run gui\app_enhanced.py
```

### Example 3: Interactive Learning (Notebooks)
**Time**: ~90 minutes

```powershell
# 1. Setup (10 min)
python -m venv elista
.\elista\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. EDA (10 min)
jupyter lab notebooks\01_EDA_Analysis.ipynb
# Set DATASET='electronics', run all cells

# 3. Training (40 min)
jupyter lab notebooks\02_Model_Training.ipynb
# Set DATASET='electronics', run all cells

# 4. Evaluation (10 min)
jupyter lab notebooks\03_Evaluation_Analysis.ipynb
# Run all cells

# 5. Launch GUI (instant)
streamlit run gui\app_enhanced.py
```

---

## Performance Benchmarks

### Expected Training Times

| Dataset | Pipeline | Notebook | Total (Both Paths) |
|---------|----------|----------|-------------------|
| Electronics | 25-40 min | 40-60 min | 35-50 min |
| Books | 30-50 min | 50-70 min | 45-60 min |

### Expected Metrics

| Metric | Electronics | Books |
|--------|------------|-------|
| Precision@10 | 20-35% | 40-55% |
| Recall@10 | 10-20% | 20-30% |
| NDCG@10 | 0.40-0.55 | 0.55-0.70 |
| Coverage | 50-70% | 60-80% |
| Diversity | 0.5-0.7 | 0.6-0.8 |

### Hardware Performance

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 4 cores | 8+ cores |
| RAM | 8GB | 16GB |
| Storage | 5GB | 10GB+ |
| GPU | Not required | CUDA-capable (optional) |

---

## Quick Command Reference

### Environment
```powershell
# Create
python -m venv elista

# Activate
.\elista\Scripts\Activate.ps1

# Install
pip install -r requirements.txt

# Verify
python -c "import surprise, torch, streamlit; print('OK')"
```

### Training
```powershell
# Pipeline - Electronics
python run_pipeline.py --dataset electronics

# Pipeline - Books
python run_pipeline.py --dataset books

# Notebooks
jupyter lab notebooks\01_EDA_Analysis.ipynb
jupyter lab notebooks\02_Model_Training.ipynb
jupyter lab notebooks\03_Evaluation_Analysis.ipynb
```

### GUI
```powershell
# Launch
streamlit run gui\app_enhanced.py

# Custom port
streamlit run gui\app_enhanced.py --server.port 8502

# Stop
Get-Process | Where-Object {$_.Name -like "*streamlit*"} | Stop-Process
```

### Verification
```powershell
# Datasets
Test-Path "data\raw\Electronics.csv"
Test-Path "data\raw\Books.csv"

# Models
Get-ChildItem "models\saved_models" -Recurse -Filter "*.pkl"

# Results
Get-ChildItem "results\*.json"
```

---

## File Structure After Setup

```
elista-intelligent-e-commerce-recommendation-system/
│
├── 📚 Documentation (3 files)
│   ├── README.md                    # Project overview
│   ├── VISUAL_GUIDE.md              # Architecture diagrams
│   └── SETUP_INSTRUCTIONS.md        # This file
│
├── 📓 Notebooks (3 files)
│   ├── 01_EDA_Analysis.ipynb        # Run FIRST
│   ├── 02_Model_Training.ipynb      # Run SECOND
│   └── 03_Evaluation_Analysis.ipynb # Run THIRD
│
├── 🎨 GUI
│   └── app.py                       # Launch after training
│
├── 🐍 Source Code
│   ├── run_pipeline.py              # Automated training
│   └── src/                         # Core modules
│
├── ⚙️ Configuration
│   └── config/config.yaml           # All settings
│
├── 📊 Data (after setup)
│   ├── raw/
│   │   ├── Electronics.csv
│   │   └── Books.csv
│   ├── processed/
│   └── intermediate/
│
├── 🤖 Models (after training)
│   └── saved_models/
│       ├── electronics/
│       └── books/
│
└── 📈 Results (after execution)
    ├── eda_summary_*.json
    ├── training_summary_*.json
    └── evaluation_report.*
```

---

## Summary: What to Run When

### First Time Ever (Required)
1. ✅ `python -m venv elista` - Create environment
2. ✅ `.\elista\Scripts\Activate.ps1` - Activate environment
3. ✅ `pip install -r requirements.txt` - Install packages

### Data Acquisition (Optional)
4. ⚡ `python scripts\download_books_dataset.py` - Get Books dataset (if needed)

### Choose ONE Training Approach

**Option A - Automated Pipeline**:
5. 🚀 `python run_pipeline.py --dataset electronics` - Train models (30 min)

**Option B - Interactive Notebooks**:
5. 📓 Run `01_EDA_Analysis.ipynb` → Set DATASET → Run all cells (10 min)
6. 📓 Run `02_Model_Training.ipynb` → Set DATASET → Run all cells (40 min)
7. 📓 Run `03_Evaluation_Analysis.ipynb` → Run all cells (10 min)

### Launch & Test (After Training)
8. ✅ `streamlit run gui\app_enhanced.py` - Launch GUI

### Optional: Train Second Dataset
9. ⚡ Repeat steps 5-7 with `DATASET='books'` or `--dataset books`

---

## Getting Help

**Documentation**:
- **README.md**: Project overview and features
- **VISUAL_GUIDE.md**: Architecture diagrams and workflows
- **This file**: Complete setup instructions

**Check Issues**:
1. Review [Troubleshooting](#troubleshooting) section
2. Verify environment: `python --version`, `pip list`
3. Check file paths and permissions

**System Info**:
```powershell
python --version
pip list | Select-String "surprise|torch|streamlit"
Get-ChildItem "data\raw" | Select-Object Name
```

---

**You're ready to build intelligent recommendations! 🚀**
