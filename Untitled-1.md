


# 🛒 ML Challenge 2025: Smart Product Pricing Solution

## 🧠 Problem Statement

In e-commerce, determining the optimal price point for products is critical. This challenge requires building a machine learning model to predict the price of products based on their catalog content (title, description, and item pack quantity) and associated image data. The pricing logic involves a complex interplay of brand, specifications, quantity, quality, and more.

Your goal: Develop an ML pipeline that accurately predicts the price of each product with a **SMAPE (Symmetric Mean Absolute Percentage Error) < 40%**.


## 📁 Project Structure

```

.
├── dataset/
│   ├── train.csv
│   ├── test.csv
│   ├── sample_test.csv
│   ├── sample_test_out.csv
├── src/
│   ├── utils.py                  # Image download helper
├── notebooks/
│   ├── main_model.ipynb          # Main training and prediction notebook
│   ├── test.ipynb                # Sample usage of utils
├── test_out.csv                  # Final predictions (submission file)
├── trained_model_<timestamp>.pkl # Saved model for reuse
├── test_out_new_<timestamp>.csv # Backup prediction file
├── Documentation_template.md    # Methodology document template
└── README.md                    # This file

````

---

## 📊 Dataset Description

Each sample in the dataset has the following fields:

| Column Name     | Description                                                               |
|-----------------|---------------------------------------------------------------------------|
| `sample_id`     | Unique identifier of the sample                                           |
| `catalog_content` | Combined text containing title, description, and item pack quantity     |
| `image_link`    | URL of the product image (not used in this version but planned for future)|
| `price`         | Target variable (only in training data)                                   |

---

## 🔧 Setup Instructions

### 🔗 Dependencies

Install all required libraries using pip:

```bash
pip install pandas numpy scikit-learn tqdm matplotlib seaborn scipy
pip install transformers torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install sentence-transformers
pip install xgboost lightgbm catboost
pip install optuna
pip install tensorflow
````

---

## 🚀 Solution Overview

### ✅ Models Used:

* `RandomForestRegressor`
* `GradientBoostingRegressor`
* `Ridge Regression`
* **Ensemble Model** (Weighted combination of the above)

### 🧠 Feature Engineering:

Advanced text analysis is performed on `catalog_content` including:

* Word/character count
* Quantity and pack size detection
* Category classification (food, electronics, etc.)
* Unit extraction (oz, lb, kg, etc.)
* Brand/quality score detection
* Sentence-transformer embeddings (`all-MiniLM-L6-v2`)

### 🔬 Text Representation:

* Embeddings via SentenceTransformer (`all-MiniLM-L6-v2`)
* Advanced regex-based feature extraction

### 📐 Metrics:

* Main evaluation: **SMAPE**
* Additional: MAE, RMSE, Residual analysis

---

## ⚙️ Training

Run the training pipeline via Jupyter Notebook or script:

```python
model = ProductPricingModel()
training_results = model.train(train_df)
```

Ensemble weights are optimized for minimal SMAPE on the validation split.

---

## 🧪 Prediction & Submission

To generate predictions and create submission:

```python
predictions = model.predict(test_df)
create_submission_file(test_df, predictions, 'test_out.csv')
```

Ensure that:

* `sample_id` is an integer
* `price` is a float and **strictly > 0**
* Output CSV matches the format of `sample_test_out.csv`

---

## 📉 Evaluation Metric

**SMAPE (Symmetric Mean Absolute Percentage Error)**

[
\text{SMAPE} = \frac{100%}{n} \sum_{i=1}^{n} \frac{| \hat{y}_i - y_i |}{(|y_i| + |\hat{y}_i|)/2}
]

Lower SMAPE indicates better accuracy.

---

## 📦 Final Output

The model generates a file:

```
test_out.csv
```

| sample_id | price         |
| --------- | ------------- |
| 217392    | 62.0800077815 |
| 209156    | 17.1897627207 |

Additionally:

* A timestamped backup: `test_out_new_<timestamp>.csv`
* A saved model: `trained_model_<timestamp>.pkl`

---

## 📈 Results Summary

| Metric                | Value                 |
| --------------------- | --------------------- |
| Best Validation SMAPE | XX.XX% (e.g., 32.85%) |
| Final Training SMAPE  | XX.XX%                |
| Training MAE          | $XX.XX                |
| Training RMSE         | $XX.XX                |

---

## 🧾 Licensing & Compliance

* ✅ All models comply with **MIT/Apache 2.0** license.
* ✅ Total parameters used < 8 Billion.
* ❌ **No external data or web scraping used.**
* ✅ Only training data provided in `train.csv` is used.

---

## 📝 Methodology Document

As required, include a 1-page PDF/Markdown covering:

* Feature engineering strategy
* Models/architectures used
* Ensembling logic
* Hyperparameter tuning techniques (e.g., Optuna)
* Any tradeoffs or key decisions

---

## ✅ Submission Checklist

* [x] `test_out.csv` in correct format ✅
* [x] No missing or negative prices ✅
* [x] Predictions for all sample IDs ✅
* [x] Model saved as `.pkl` ✅
* [x] 1-page documentation prepared ✅
* [x] No external price lookups used ✅

---

## 👨‍💻 Future Enhancements

* 🔍 Incorporate product image embeddings using CNN (e.g., ResNet, CLIP)
* ⚖️ Dynamic ensembling via meta-learners or stacking
* ⚙️ Integrate Optuna for deeper hyperparameter optimization
* 📊 Leverage transformers like BERT for deeper context extraction

---

