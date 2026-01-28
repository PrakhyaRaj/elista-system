# Elista E-Commerce Recommendation System - User Manual

## Table of Contents
1. [Introduction](#introduction)
2. [Installation](#installation)
3. [Getting Started](#getting-started)
4. [Using the System](#using-the-system)
5. [Advanced Features](#advanced-features)
6. [Troubleshooting](#troubleshooting)
7. [FAQ](#faq)

## Introduction

Welcome to the Elista E-Commerce Recommendation System! This intelligent platform provides personalized product recommendations using advanced machine learning techniques combined with explainable AI.

### Key Benefits
- **Accurate Recommendations**: Hybrid approach combining multiple AI models
- **Transparent**: Understand why products are recommended
- **Cold-Start Friendly**: Works for new users and new products
- **Interactive**: Easy-to-use web interface

## Installation

### System Requirements
- Python 3.8 or higher
- 8GB RAM minimum (16GB recommended)
- 10GB free disk space
- Internet connection for initial setup

### Installation Steps

1. **Download the System**
   ```bash
   cd elista-intelligent-e-commerce-recommendation-system
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare Dataset**
   - Place your Amazon Electronics dataset in `data/raw/`
   - Required file: `Electronics.csv`
   - Optional: `Electronics_5.json.gz` (for metadata)
   - Optional: Product images in `data/raw/images/`

## Getting Started

### Step 1: Run the Pipeline

Execute the complete setup:
```bash
python run_pipeline.py
```

This will:
1. Preprocess your data
2. Extract features
3. Train all recommendation models
4. Evaluate performance
5. Launch the GUI

**Note**: Initial training may take 30-60 minutes depending on dataset size.

### Step 2: Access the GUI

Once launched, open your browser and navigate to:
```
http://localhost:8501
```

## Using the System

### Home Page

The home page provides:
- Overview of system capabilities
- Performance metrics
- Quick start guide

### Getting Recommendations

#### For Existing Users

1. Navigate to **"👤 User Recommendations"**
2. Enter the User ID (e.g., "A1234567890")
3. Select number of recommendations (5-20)
4. Click **"🔮 Get Recommendations"**

#### For New Users

1. Navigate to **"👤 User Recommendations"**
2. Check **"I'm a new user"**
3. Select number of recommendations
4. Click **"🔮 Get Recommendations"**

The system will provide popular and trending items suitable for new users.

### Understanding Recommendations

Each recommendation shows:
- **Product Title**: Name of the product
- **Category**: Product category
- **Score**: Confidence score (0-1)
- **Explanations**: Why this item was recommended
- **Sources**: Which models contributed (Collaborative, Content-Based, Visual)

#### Example Explanation:
> "Similar to 'Sony Headphones' that you viewed (similarity: 0.85)"

### Finding Similar Products

1. Navigate to **"🔍 Search & Similar Items"**
2. Enter a Product ID (e.g., "B00005N5PF")
3. Select number of similar items
4. Click **"🔎 Find Similar Items"**

The system will display products similar to your query based on:
- Content similarity
- Visual similarity
- User interaction patterns

### Providing Feedback

Help improve recommendations by providing feedback:
- Click **👍 Like** if you find a recommendation relevant
- Click **👎 Dislike** if the recommendation is not useful

Feedback is recorded to improve future recommendations.

## Advanced Features

### System Analytics

Navigate to **"📊 System Analytics"** to view:
- Overall system performance metrics
- Precision, Recall, NDCG scores
- Performance visualizations

### Customizing Model Weights

Navigate to **"⚙️ Settings"** to adjust how much each model contributes:

1. **Collaborative Filtering Weight**: User behavior patterns
2. **Content-Based Weight**: Product features and descriptions
3. **Visual Weight**: Product image similarity

**Default Weights:**
- Collaborative: 50%
- Content: 30%
- Visual: 20%

**Tip**: Increase visual weight for fashion/electronics where appearance matters.

### Running Individual Components

Instead of the full pipeline, run specific steps:

**Preprocess Data Only:**
```bash
python run_pipeline.py --step preprocess
```

**Train Models Only:**
```bash
python run_pipeline.py --step train
```

**Launch GUI Only:**
```bash
streamlit run gui/app_enhanced.py
```

## Troubleshooting

### Problem: "Models not found" error

**Solution:**
```bash
python run_pipeline.py --step train
```

### Problem: GUI won't load

**Solution:**
1. Check if port 8501 is available
2. Try manual launch:
   ```bash
   streamlit run gui/app_enhanced.py --server.port 8502
   ```

### Problem: Out of memory during training

**Solution:**
Edit `config/config.yaml`:
```yaml
visual:
  batch_size: 16  # Reduce from 32

collaborative:
  n_factors: 50   # Reduce from 100
```

### Problem: No recommendations for user

**Possible Causes:**
- User ID not in training data → Use cold-start mode
- User has too few interactions → Check minimum threshold in config

### Problem: Slow recommendations

**Solutions:**
- Reduce number of recommendations requested
- Check system resources (RAM/CPU)
- Consider using cached results

## FAQ

### Q: How accurate are the recommendations?

**A:** The system targets >70% precision at top-10 recommendations. Actual performance depends on your dataset quality and size.

### Q: Can I use my own dataset?

**A:** Yes! Format your data as:
```csv
user_id,item_id,rating,timestamp
U1,I1,5.0,1234567890
```

### Q: How does the cold-start handler work?

**A:** For new users, we recommend:
- Popular items
- Trending items
- Category-based items (if preferences known)

For new items, we use content-based similarity to existing items.

### Q: What if I don't have product images?

**A:** The system works without images! It will use collaborative and content-based filtering only.

### Q: How often should I retrain models?

**A:** Recommended schedule:
- Daily: Update popularity metrics
- Weekly: Retrain collaborative model
- Monthly: Full pipeline retraining

### Q: Can I deploy this in production?

**A:** This is a research/prototype system. For production:
- Add authentication and security
- Implement caching (Redis)
- Use production-grade database
- Add API layer
- Implement monitoring and logging

### Q: How do I interpret NDCG scores?

**A:** NDCG (Normalized Discounted Cumulative Gain):
- 1.0 = Perfect ranking
- 0.7-0.9 = Excellent
- 0.5-0.7 = Good
- <0.5 = Needs improvement

### Q: What makes this system "explainable"?

**A:** Each recommendation includes:
- Reasoning (why recommended)
- Source models (which algorithms contributed)
- Confidence scores
- Similar items from your history

### Q: How do I add more users/items?

**A:** 
1. Add data to `Electronics.csv`
2. Run: `python run_pipeline.py --skip-features`
3. The system will incorporate new data

## Support

For additional help:
- Check the main README.md
- Review code documentation
- Open an issue on GitHub
- Contact the development team

## Best Practices

### Data Quality
- Ensure consistent user/item IDs
- Remove duplicate entries
- Handle missing values appropriately

### Performance Optimization
- Use appropriate hardware for dataset size
- Consider sampling for very large datasets
- Monitor memory usage during training

### Model Tuning
- Start with default weights
- Adjust based on evaluation metrics
- A/B test different configurations

### User Experience
- Provide clear explanations
- Allow feedback collection
- Update recommendations regularly

---

**Version:** 1.0  
**Last Updated:** January 2026  
**Authors:** Elista Development Team
