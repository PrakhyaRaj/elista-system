# Environment Variables Configuration

This document explains the environment variables used in the Elista E-Commerce Recommendation System.

## Setup

### Quick Setup
```bash
# Copy the example file
cp .env.example .env

# Edit with your values (optional - defaults work fine)
notepad .env  # Windows
nano .env     # Linux/Mac
```

### What's Tracked in Git?
- ✅ `.env.example` - Example file with all variables (safe to commit)
- ❌ `.env` - Your actual configuration (in .gitignore)
- ❌ `elista/` - Your virtual environment (in .gitignore)

## Environment Variables Reference

### Project Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `PROJECT_NAME` | `elista-recommendation-system` | Project identifier |
| `ENVIRONMENT` | `development` | Environment type (development/staging/production) |

### Data Paths
| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_RAW_PATH` | `data/raw` | Raw dataset location |
| `DATA_PROCESSED_PATH` | `data/processed` | Processed data output |
| `DATA_INTERMEDIATE_PATH` | `data/intermediate` | Feature matrices and intermediate files |
| `REVIEWS_FILE` | `Electronics.csv` | Reviews dataset filename |
| `METADATA_FILE` | `meta_Electronics.json.gz` | Product metadata filename |
| `IMAGES_FOLDER` | `images` | Product images folder name |

### Model Hyperparameters

#### Collaborative Filtering (SVD)
| Variable | Default | Description |
|----------|---------|-------------|
| `CF_N_FACTORS` | `100` | Number of latent factors |
| `CF_N_EPOCHS` | `20` | Training epochs |
| `CF_LR_ALL` | `0.005` | Learning rate |
| `CF_REG_ALL` | `0.02` | Regularization parameter |

#### Content-Based Filtering
| Variable | Default | Description |
|----------|---------|-------------|
| `CONTENT_MAX_FEATURES` | `5000` | Maximum TF-IDF features |
| `CONTENT_MIN_DF` | `2` | Minimum document frequency |

#### Visual Similarity
| Variable | Default | Description |
|----------|---------|-------------|
| `VISUAL_EMBEDDING_DIM` | `512` | ResNet-50 embedding dimension |

### Ensemble Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `ENSEMBLE_WEIGHT_CF` | `0.5` | Collaborative filtering weight |
| `ENSEMBLE_WEIGHT_CONTENT` | `0.3` | Content-based weight |
| `ENSEMBLE_WEIGHT_VISUAL` | `0.2` | Visual similarity weight |

**Note:** Weights should sum to 1.0

### Training Parameters
| Variable | Default | Description |
|----------|---------|-------------|
| `TRAIN_TEST_SPLIT` | `0.8` | Train/test split ratio |
| `RANDOM_SEED` | `42` | Random seed for reproducibility |
| `MIN_USER_INTERACTIONS` | `5` | Minimum user interactions to include |
| `MIN_ITEM_INTERACTIONS` | `5` | Minimum item interactions to include |
| `COLD_START_USER_THRESHOLD` | `3` | User interaction threshold for cold-start |
| `COLD_START_ITEM_THRESHOLD` | `3` | Item interaction threshold for cold-start |

### Evaluation Metrics
| Variable | Default | Description |
|----------|---------|-------------|
| `EVAL_K_VALUES` | `5,10,20` | K values for Precision@K, Recall@K, etc. |
| `TARGET_PRECISION_AT_10` | `0.70` | Target precision at K=10 |
| `TARGET_RECALL_AT_10` | `0.60` | Target recall at K=10 |
| `TARGET_NDCG_AT_10` | `0.70` | Target NDCG at K=10 |

### GUI Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `STREAMLIT_SERVER_PORT` | `8501` | Streamlit server port |
| `STREAMLIT_SERVER_ADDRESS` | `localhost` | Streamlit server address |

### Logging
| Variable | Default | Description |
|----------|---------|-------------|
| `LOG_LEVEL` | `INFO` | Logging level (DEBUG/INFO/WARNING/ERROR/CRITICAL) |
| `LOG_FILE` | `logs/elista.log` | Log file path |

### Performance Tuning
| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_WORKERS` | `4` | Maximum parallel workers |
| `BATCH_SIZE` | `1000` | Processing batch size |
| `CACHE_ENABLED` | `true` | Enable caching |

### Feature Flags
| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_VISUAL_MODEL` | `true` | Enable visual similarity model |
| `ENABLE_COLD_START_HANDLER` | `true` | Enable cold-start strategies |
| `ENABLE_EXPLANATIONS` | `true` | Enable recommendation explanations |
| `ENABLE_DIVERSITY_FILTER` | `false` | Enable diversity filtering |
| `ENABLE_A_B_TESTING` | `false` | Enable A/B testing features |

## Usage in Code

### Python Code
```python
from src.config_loader import config

# Access configuration
print(f"Project: {config.PROJECT_NAME}")
print(f"CF Factors: {config.CF_N_FACTORS}")

# Get ensemble weights
weights = config.get_ensemble_weights()
print(weights)  # {'collaborative': 0.5, 'content': 0.3, 'visual': 0.2}

# Get data paths
paths = config.get_data_paths()
print(paths['reviews'])  # data/raw/Electronics.csv

# Display all configuration
config.display_config()
```

### Command Line Testing
```bash
# Test configuration loading
python src/config_loader.py
```

## Best Practices

### Development
- Use `.env` for local development settings
- Keep sensitive data out of `.env.example`
- Test with default values first

### Production
- Set `ENVIRONMENT=production` in production `.env`
- Use stronger `SECRET_KEY` values
- Enable appropriate feature flags
- Consider using environment-specific configurations

### Team Collaboration
1. Update `.env.example` when adding new variables
2. Document new variables in this README
3. Never commit `.env` to version control
4. Share environment-specific configs securely (not in git)

## Troubleshooting

### .env file not loading
```bash
# Check if file exists
ls -la .env

# Verify python-dotenv is installed
pip install python-dotenv

# Test loading
python -c "from src.config_loader import config; config.display_config()"
```

### Variable not updating
- Restart your application after changing `.env`
- Check for typos in variable names
- Verify no extra spaces around `=`

### Using system environment variables
If `.env` file is not present, the system will fall back to:
1. System environment variables
2. Default values defined in `config_loader.py`

## Security Notes

⚠️ **Never commit these to git:**
- `.env` file with real credentials
- Database passwords
- API keys
- Secret keys
- AWS credentials

✅ **Safe to commit:**
- `.env.example` with placeholder values
- Documentation about variables
- Default non-sensitive values

---

For more information, see the [Quick Start Guide](QUICK_START_GUIDE.md).
