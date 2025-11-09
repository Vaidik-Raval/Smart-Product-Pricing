# Smart Product Pricing ML Challenge 2025 🚀

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![ML](https://img.shields.io/badge/ML-Challenge-green.svg)](https://github.com)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)](https://github.com)

A comprehensive machine learning solution for predicting e-commerce product prices using multimodal data (text + images).

## 🎯 Challenge Overview

In e-commerce, determining optimal product pricing is crucial for marketplace success. This project develops an ML solution that analyzes product details (text descriptions and images) to predict accurate product prices.

### Key Features
- **Multimodal Learning**: Combines text and image features for price prediction
- **Large Dataset**: 75K training samples with complete product details
- **Production Ready**: Optimized pipeline for real-world deployment
- **Comprehensive Evaluation**: SMAPE-based scoring system

## 📁 Project Structure

```
📦 student_resource/
├── 📊 dataset/                     # Core datasets
│   ├── train.csv                   # Training data (75K samples)
│   ├── test.csv                    # Test data for predictions
│   ├── sample_test.csv             # Sample test input
│   └── sample_test_out.csv         # Sample output format
├── 🧠 src/                         # Source code modules
│   ├── utils.py                    # Utility functions (image download)
│   ├── example.ipynb               # Example notebook
│   └── __pycache__/               # Python cache
├── 🏗️ sample_code.py               # Basic implementation template
├── ⚡ Solution.py                  # Advanced ML solution
├── 📝 Documentation_template.md    # Submission documentation template
└── 📖 README.md                   # This file
```

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Install required packages
pip install pandas numpy scikit-learn xgboost lightgbm catboost
pip install matplotlib seaborn tqdm optuna
pip install requests urllib3 pillow
```

### 2. Data Overview

**Input Features:**
- `sample_id`: Unique identifier
- `catalog_content`: Product title + description + pack quantity
- `image_link`: Product image URL
- `price`: Target variable (training only)

**Dataset Size:**
- Training: 75,000 products with prices
- Test: 75,000 products for prediction

### 3. Basic Usage

#### Option A: Quick Start (Random Baseline)
```bash
python sample_code.py
```

#### Option B: Advanced Solution (ML Pipeline)
```bash
python Solution.py
```

### 4. Image Download (Optional)
```python
from src.utils import download_images
import pandas as pd

# Load data
df = pd.read_csv('dataset/train.csv')

# Download images
download_images(df['image_link'].tolist(), 'images/')
```

## 🏆 Evaluation & Submission

### Evaluation Metric
**SMAPE (Symmetric Mean Absolute Percentage Error)**
```
SMAPE = (1/n) * Σ |predicted - actual| / ((|actual| + |predicted|)/2)
```
- Range: 0% to 200% (lower is better)
- Example: Actual=$100, Predicted=$120 → SMAPE=18.18%

### Submission Format
Output CSV with exactly 2 columns:
```csv
sample_id,price
TEST_001,45.99
TEST_002,129.50
...
```

### Requirements
1. ✅ Predict ALL test samples (75K predictions)
2. ✅ Positive float prices only
3. ✅ Match exact format of `sample_test_out.csv`
4. ✅ Include 1-page methodology documentation

## 🧪 Development Workflow

### 1. Exploratory Data Analysis
```python
import pandas as pd
import matplotlib.pyplot as plt

# Load and explore data
train_df = pd.read_csv('dataset/train.csv')
print(f"Dataset shape: {train_df.shape}")
print(f"Price range: ${train_df['price'].min():.2f} - ${train_df['price'].max():.2f}")

# Visualize price distribution
plt.hist(train_df['price'], bins=50)
plt.title('Product Price Distribution')
plt.show()
```

### 2. Feature Engineering
- **Text Features**: TF-IDF, word embeddings, product categories
- **Image Features**: CNN features, visual similarity
- **Hybrid Features**: Text-image fusion techniques

### 3. Model Development
- **Baseline**: Random Forest, Linear Regression
- **Advanced**: XGBoost, LightGBM, Neural Networks
- **Ensemble**: Combine multiple model predictions

## ⚠️ Important Constraints

### Academic Integrity
🚫 **STRICTLY PROHIBITED:**
- External price lookup from websites/APIs
- Web scraping current market prices
- Using external pricing databases
- Any internet-based price augmentation

✅ **ALLOWED:**
- Feature engineering from provided data
- Pre-trained image/text models (≤8B parameters)
- Open-source ML libraries and frameworks

## 💡 Tips for Success

1. **Multimodal Approach**: Combine text and image features effectively
2. **Feature Engineering**: Extract meaningful features from catalog content
3. **Outlier Handling**: Identify and handle price outliers appropriately
4. **Model Ensemble**: Combine predictions from multiple models
5. **Cross-Validation**: Robust evaluation using proper CV strategies

## 📚 File Descriptions

| File | Purpose | Usage |
|------|---------|-------|
| `sample_code.py` | Basic template with random predictions | Quick start / baseline |
| `Solution.py` | Advanced ML pipeline | Production solution |
| `src/utils.py` | Helper functions for image download | Image processing |
| `Documentation_template.md` | Submission document template | Final submission |

## 🔍 Key Data Fields
**Training Data Fields:**
- `sample_id`: Unique identifier (e.g., "TRAIN_001")
- `catalog_content`: Product title + description + pack quantity
- `image_link`: Direct URL to product image
- `price`: Target price in USD (float)

**Example:**
```
sample_id: TRAIN_001
catalog_content: "Apple iPhone 14 Pro Max 256GB Space Black | Latest A16 Bionic Chip | IPQ: 1"
image_link: "https://m.media-amazon.com/images/I/71XfHPR36-L.jpg"
price: 1299.99
```

## 📈 Performance Benchmarks

| Model Type | Expected SMAPE | Training Time |
|------------|---------------|---------------|
| Random Baseline | ~80-100% | 1 second |
| Linear Regression | ~40-60% | 1 minute |
| Random Forest | ~25-35% | 5 minutes |
| XGBoost/LightGBM | ~15-25% | 10-30 minutes |
| Deep Learning | ~10-20% | 1-4 hours |

## 🛠️ Advanced Features in Solution.py

- **Feature Engineering**: TF-IDF, brand extraction, category detection
- **Model Ensemble**: XGBoost + LightGBM + CatBoost combination
- **Hyperparameter Optimization**: Optuna-based auto-tuning
- **Cross-Validation**: Robust 5-fold validation strategy
- **Performance Monitoring**: Real-time training metrics

## 🤝 Contributing & Support

For questions about the challenge or technical issues:
1. Check existing documentation and code comments
2. Review the provided `Documentation_template.md`
3. Ensure all academic integrity guidelines are followed

## 📄 License

This project follows the challenge guidelines requiring MIT/Apache 2.0 licensed models with ≤8B parameters.

---

**Good luck with your ML Challenge 2025 submission! 🚀**

*Remember: The goal is to build the most accurate price prediction model using only the provided training data and your machine learning expertise.*
