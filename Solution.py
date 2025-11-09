
import os
import pandas as pd
import numpy as np
import re
import pickle
import warnings
warnings.filterwarnings('ignore')

# Core ML libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.metrics import mean_absolute_error

# Fast boosting models
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# Fast hyperparameter optimization
import optuna

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

print("🚀 Speed-optimized ML stack loaded!")

# ===== CELL 2: Fast Dataset Loading =====
try:
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    
    print(f"✅ Training: {len(train_df):,} samples")
    print(f"✅ Test: {len(test_df):,} samples")
    print(f"💰 Price range: ${train_df['price'].min():.2f} - ${train_df['price'].max():.2f}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    raise

# Speed-optimized configuration
DATASET_SIZE = len(train_df)
BATCH_SIZE = 5000  # Larger batches for speed
VALIDATION_SPLIT = 0.15  # Balanced split
RANDOM_STATE = 42

print(f"⚙️  Speed configuration: {DATASET_SIZE:,} samples, batch size: {BATCH_SIZE:,}")

# ===== CELL 3: High-Impact Feature Engineering =====
class SpeedOptimizedFeatureExtractor:
    def __init__(self):
        print("🎯 Initializing speed-optimized feature extractor...")
        
        # Focus on highest-impact patterns only
        self.critical_patterns = {
            'price_mentions': [r'\$(\d+(?:\.\d{2})?)', r'(\d+(?:\.\d{2})?)\s*dollar'],
            'weights': [r'(\d+(?:\.\d+)?)\s*(?:oz|lb|kg|g)\b'],
            'dimensions': [r'(\d+(?:\.\d+)?)\s*(?:inch|in|cm|mm|ft)\b'],
            'quantities': [r'pack\s*of\s*(\d+)', r'(\d+)\s*(?:pack|count|piece)'],
            'percentages': [r'(\d+(?:\.\d+)?)\s*%'],
        }
        
        # High-impact category keywords (reduced set)
        self.category_keywords = {
            'electronics': ['electronic', 'digital', 'tech', 'device', 'wireless', 'cable', 'phone', 'computer'],
            'clothing': ['shirt', 'pants', 'dress', 'clothing', 'apparel', 'fabric', 'size', 'cotton'],
            'food': ['food', 'snack', 'organic', 'oz', 'lb', 'flavor', 'drink', 'beverage'],
            'home': ['kitchen', 'home', 'furniture', 'storage', 'bath', 'bedroom', 'cooking'],
            'health': ['health', 'vitamin', 'supplement', 'medical', 'care', 'fitness'],
            'beauty': ['beauty', 'cosmetic', 'skin', 'hair', 'makeup', 'cream', 'lotion'],
            'automotive': ['car', 'auto', 'vehicle', 'motor', 'tire', 'oil', 'parts'],
            'tools': ['tool', 'hardware', 'steel', 'professional', 'industrial'],
        }
        
        # Quality indicators (most predictive)
        self.quality_keywords = {
            'premium': ['premium', 'luxury', 'high-quality', 'professional', 'deluxe'],
            'standard': ['standard', 'regular', 'basic', 'classic'],
            'budget': ['budget', 'economy', 'value', 'cheap', 'affordable'],
        }
    
    def extract_fast_features(self, catalog_content):
        """Extract high-impact features quickly"""
        features = {}
        text = str(catalog_content) if pd.notna(catalog_content) else ""
        text_lower = text.lower()
        
        # === BASIC STATS (FAST) ===
        words = text.split()
        features.update({
            'text_length': len(text),
            'word_count': len(words),
            'unique_word_ratio': len(set(words)) / len(words) if words else 0,
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
            'digit_ratio': sum(c.isdigit() for c in text) / len(text) if text else 0,
            'uppercase_ratio': sum(c.isupper() for c in text) / len(text) if text else 0,
        })
        
        # === CRITICAL NUMERICAL PATTERNS ===
        for pattern_name, patterns in self.critical_patterns.items():
            values = []
            for pattern in patterns:
                matches = re.findall(pattern, text_lower)
                values.extend([float(m) for m in matches if m.replace('.', '').isdigit()])
            
            if values:
                features.update({
                    f'{pattern_name}_count': len(values),
                    f'{pattern_name}_max': max(values),
                    f'{pattern_name}_sum': sum(values),
                })
            else:
                features.update({
                    f'{pattern_name}_count': 0,
                    f'{pattern_name}_max': 0,
                    f'{pattern_name}_sum': 0,
                })
        
        # === CATEGORY CLASSIFICATION ===
        for category, keywords in self.category_keywords.items():
            count = sum(1 for keyword in keywords if keyword in text_lower)
            features[f'category_{category}'] = count
            features[f'category_{category}_binary'] = 1 if count > 0 else 0
        
        # === QUALITY INDICATORS ===
        quality_score = 0
        for quality_level, keywords in self.quality_keywords.items():
            count = sum(1 for keyword in keywords if keyword in text_lower)
            features[f'quality_{quality_level}'] = count
            if quality_level == 'premium':
                quality_score += count * 2
            elif quality_level == 'budget':
                quality_score -= count * 0.5
            else:
                quality_score += count
        
        features['total_quality_score'] = quality_score
        
        # === BRAND AND SPECIAL INDICATORS ===
        features['has_brand'] = 1 if any(symbol in text for symbol in ['®', '™', '©']) else 0
        features['is_bundle'] = 1 if any(word in text_lower for word in ['bundle', 'set', 'kit', 'pack']) else 0
        features['is_premium'] = 1 if any(word in text_lower for word in ['premium', 'luxury', 'professional']) else 0
        
        # === MATERIAL INDICATORS ===
        materials = ['wood', 'metal', 'plastic', 'glass', 'leather', 'fabric', 'steel', 'aluminum']
        features['material_count'] = sum(1 for material in materials if material in text_lower)
        
        # === SIZE INDICATORS ===
        sizes = ['large', 'medium', 'small', 'xl', 'mini', 'jumbo']
        features['size_mentions'] = sum(1 for size in sizes if size in text_lower)
        
        return features
    
    def prepare_features_fast(self, df):
        """Fast feature preparation with vectorization"""
        print(f"🔄 Fast feature extraction for {len(df):,} samples...")
        
        # Process in larger batches for speed
        feature_batches = []
        
        for batch_start in tqdm(range(0, len(df), BATCH_SIZE), desc="Processing"):
            batch_end = min(batch_start + BATCH_SIZE, len(df))
            batch_df = df.iloc[batch_start:batch_end]
            
            batch_features = []
            for _, row in batch_df.iterrows():
                features = self.extract_fast_features(row['catalog_content'])
                batch_features.append(features)
            
            feature_batches.extend(batch_features)
        
        # Convert to DataFrame
        features_df = pd.DataFrame(feature_batches).fillna(0)
        
        print(f"✅ Extracted {features_df.shape[1]} features in {features_df.shape[0]:,} samples")
        return features_df

print("✅ Speed-optimized feature extractor created!")

# ===== CELL 4: Fast Ensemble Model =====
class SpeedOptimizedModel:
    def __init__(self):
        self.feature_extractor = SpeedOptimizedFeatureExtractor()
        self.scalers = {
            'standard': StandardScaler(),
            'robust': RobustScaler()
        }
        self.models = {}
        self.feature_names = []
        
    def calculate_smape(self, y_true, y_pred):
        """Fast SMAPE calculation"""
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        epsilon = 1e-8
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + epsilon
        return np.mean(np.abs(y_pred - y_true) / denominator) * 100
    
    def fast_hyperparameter_search(self, X_train, y_train, X_val, y_val):
        """Quick but effective hyperparameter search"""
        print("🎯 Fast hyperparameter optimization (20 trials)...")
        
        def objective(trial):
            model_type = trial.suggest_categorical('model_type', ['xgb', 'lgb'])
            
            if model_type == 'xgb':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 300),
                    'max_depth': trial.suggest_int('max_depth', 4, 8),
                    'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),
                    'subsample': trial.suggest_float('subsample', 0.7, 0.9),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),
                }
                model = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1)
            else:
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 300),
                    'max_depth': trial.suggest_int('max_depth', 4, 8),
                    'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),
                    'subsample': trial.suggest_float('subsample', 0.7, 0.9),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),
                    'num_leaves': trial.suggest_int('num_leaves', 30, 100),
                }
                model = lgb.LGBMRegressor(**params, random_state=42, n_jobs=-1, verbose=-1)
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            return self.calculate_smape(y_val, y_pred)
        
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=20, show_progress_bar=True)
        
        print(f"✅ Best SMAPE: {study.best_value:.2f}%")
        return study.best_params, study.best_value
    
    def train(self, train_df, validation_split=0.15):
        """Fast training with optimized models"""
        print("🚀 Starting speed-optimized training...")
        
        # Fast feature extraction
        features_df = self.feature_extractor.prepare_features_fast(train_df)
        X = features_df.values
        y = train_df['price'].values
        self.feature_names = list(features_df.columns)
        
        print(f"📊 Feature matrix: {X.shape}")
        print(f"💰 Price range: ${y.min():.2f} - ${y.max():.2f}")
        
        # Train/validation split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=RANDOM_STATE
        )
        
        # Scale features
        X_train_std = self.scalers['standard'].fit_transform(X_train)
        X_val_std = self.scalers['standard'].transform(X_val)
        X_train_rob = self.scalers['robust'].fit_transform(X_train)
        X_val_rob = self.scalers['robust'].transform(X_val)
        
        print(f"🔧 Training: {X_train.shape[0]:,}, Validation: {X_val.shape[0]:,}")
        
        # Fast hyperparameter optimization
        best_params, best_hp_score = self.fast_hyperparameter_search(
            X_train_std, y_train, X_val_std, y_val
        )
        
        print("🤖 Training optimized ensemble...")
        results = {}
        
        # 1. Optimized XGBoost (fastest high-performance)
        print("   🚀 Training optimized XGBoost...")
        if best_params.get('model_type') == 'xgb':
            xgb_params = {k: v for k, v in best_params.items() if k != 'model_type'}
        else:
            xgb_params = {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1}
        
        xgb_model = xgb.XGBRegressor(**xgb_params, random_state=42, n_jobs=-1)
        xgb_model.fit(X_train_std, y_train)
        xgb_pred = xgb_model.predict(X_val_std)
        results['XGBoost'] = self.calculate_smape(y_val, xgb_pred)
        self.models['xgboost'] = xgb_model
        
        # 2. LightGBM (very fast)
        print("   ⚡ Training LightGBM...")
        lgb_model = lgb.LGBMRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, num_leaves=50,
            random_state=42, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(X_train_std, y_train)
        lgb_pred = lgb_model.predict(X_val_std)
        results['LightGBM'] = self.calculate_smape(y_val, lgb_pred)
        self.models['lightgbm'] = lgb_model
        
        # 3. CatBoost (robust, medium speed)
        print("   🐱 Training CatBoost...")
        cb_model = cb.CatBoostRegressor(
            iterations=150, depth=6, learning_rate=0.1,
            random_seed=42, verbose=False
        )
        cb_model.fit(X_train_rob, y_train)
        cb_pred = cb_model.predict(X_val_rob)
        results['CatBoost'] = self.calculate_smape(y_val, cb_pred)
        self.models['catboost'] = cb_model
        
        # 4. Fast Random Forest
        print("   🌲 Training Random Forest...")
        rf_model = RandomForestRegressor(
            n_estimators=100, max_depth=15, min_samples_split=5,
            random_state=42, n_jobs=-1
        )
        rf_model.fit(X_train_std, y_train)
        rf_pred = rf_model.predict(X_val_std)
        results['Random Forest'] = self.calculate_smape(y_val, rf_pred)
        self.models['random_forest'] = rf_model
        
        # 5. Extra Trees (very fast)
        print("   🌳 Training Extra Trees...")
        et_model = ExtraTreesRegressor(
            n_estimators=100, max_depth=15, min_samples_split=5,
            random_state=42, n_jobs=-1
        )
        et_model.fit(X_train_std, y_train)
        et_pred = et_model.predict(X_val_std)
        results['Extra Trees'] = self.calculate_smape(y_val, et_pred)
        self.models['extra_trees'] = et_model
        
        # 6. Ridge Regression (very fast baseline)
        print("   📈 Training Ridge...")
        ridge_model = Ridge(alpha=1.0)
        ridge_model.fit(X_train_std, y_train)
        ridge_pred = ridge_model.predict(X_val_std)
        results['Ridge'] = self.calculate_smape(y_val, ridge_pred)
        self.models['ridge'] = ridge_model
        
        # 7. Smart ensemble (optimized weights)
        print("   🎭 Creating smart ensemble...")
        
        # Use top 4 performers for ensemble
        all_predictions = [xgb_pred, lgb_pred, cb_pred, rf_pred]
        model_names = ['XGBoost', 'LightGBM', 'CatBoost', 'Random Forest']
        
        # Weight by inverse SMAPE (better models get higher weight)
        model_scores = [results[name] for name in model_names]
        inverse_scores = [1.0 / max(score, 1.0) for score in model_scores]
        weights = np.array(inverse_scores) / sum(inverse_scores)
        
        ensemble_pred = np.average(all_predictions, axis=0, weights=weights)
        results['Smart Ensemble'] = self.calculate_smape(y_val, ensemble_pred)
        
        # Store ensemble info
        self.ensemble_weights = weights
        self.ensemble_models = model_names[:4]
        
        # Results summary
        print("\n🎯 Speed-Optimized Results (SMAPE %):")
        print("=" * 45)
        sorted_results = sorted(results.items(), key=lambda x: x[1])
        for model_name, smape in sorted_results:
            status = "🏆" if smape < 35 else "⭐" if smape < 40 else "✅" if smape < 50 else "📊"
            print(f"{status} {model_name:20}: {smape:6.2f}%")
        print("=" * 45)
        
        best_model = sorted_results[0][0]
        best_score = sorted_results[0][1]
        print(f"🏆 Champion: {best_model} ({best_score:.2f}% SMAPE)")
        
        if best_score < 35:
            print("🎉 OUTSTANDING! Sub-35% achieved!")
        elif best_score < 40:
            print("⭐ EXCELLENT! Sub-40% achieved!")
        elif best_score < 50:
            print("✅ GOOD! Sub-50% achieved!")
        
        return results
    
    def predict(self, test_df):
        """Fast prediction generation"""
        print("🔮 Generating fast predictions...")
        
        # Fast feature extraction
        features_df = self.feature_extractor.prepare_features_fast(test_df)
        X_test = features_df.values
        
        # Scale features
        X_test_std = self.scalers['standard'].transform(X_test)
        X_test_rob = self.scalers['robust'].transform(X_test)
        
        # Get predictions from all models
        predictions = {}
        if 'xgboost' in self.models:
            predictions['xgboost'] = self.models['xgboost'].predict(X_test_std)
        if 'lightgbm' in self.models:
            predictions['lightgbm'] = self.models['lightgbm'].predict(X_test_std)
        if 'catboost' in self.models:
            predictions['catboost'] = self.models['catboost'].predict(X_test_rob)
        if 'random_forest' in self.models:
            predictions['random_forest'] = self.models['random_forest'].predict(X_test_std)
        
        # Smart ensemble prediction
        if hasattr(self, 'ensemble_weights') and len(predictions) >= 4:
            pred_list = [predictions[model.lower().replace(' ', '_')] for model in self.ensemble_models if model.lower().replace(' ', '_') in predictions]
            if len(pred_list) == len(self.ensemble_weights):
                ensemble_pred = np.average(pred_list, axis=0, weights=self.ensemble_weights)
            else:
                ensemble_pred = np.mean(list(predictions.values()), axis=0)
        else:
            ensemble_pred = np.mean(list(predictions.values()), axis=0)
        
        # Ensure positive prices
        ensemble_pred = np.maximum(ensemble_pred, 0.01)
        
        print(f"✅ Generated {len(ensemble_pred):,} predictions")
        print(f"💰 Range: ${ensemble_pred.min():.2f} - ${ensemble_pred.max():.2f}")
        print(f"💰 Mean: ${ensemble_pred.mean():.2f}")
        
        return ensemble_pred

print("✅ Speed-optimized model created!")

# ===== CELL 5: Fast Training Execution =====
print("🚀 SPEED-OPTIMIZED TRAINING")
print("=" * 40)

# Initialize model
model = SpeedOptimizedModel()

# Train the model (should be fast!)
import time
start_time = time.time()

results = model.train(train_df)

training_time = time.time() - start_time
print(f"\n⏱️  Training completed in {training_time:.1f} seconds ({training_time/60:.1f} minutes)")

best_model = min(results.keys(), key=results.get)
best_score = results[best_model]
print(f"🏆 Best model: {best_model} with {best_score:.2f}% SMAPE")

# ===== CELL 6: Fast Prediction Generation =====
print("\n🔮 FAST PREDICTION GENERATION")
print("=" * 35)

pred_start_time = time.time()

predictions = model.predict(test_df)

pred_time = time.time() - pred_start_time
print(f"⏱️  Predictions generated in {pred_time:.1f} seconds")

# Create submission
submission_df = pd.DataFrame({
    'sample_id': test_df['sample_id'].astype(int),
    'price': predictions.astype(float)
})

submission_df.to_csv('test_out.csv', index=False, float_format='%.15g')

# ===== CELL 7: Results Analysis =====
print("\n📊 FINAL ANALYSIS")
print("=" * 25)

total_time = training_time + pred_time
print(f"⏱️  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
print(f"🎯 Best SMAPE: {best_score:.2f}%")
print(f"📄 Submission: test_out.csv")
print(f"📊 Predictions: {len(submission_df):,}")

# Speed vs accuracy analysis
print(f"\n🚀 SPEED-ACCURACY SUMMARY:")
print("=" * 35)
print(f"✅ Training time: {training_time/60:.1f} minutes")
print(f"✅ Prediction time: {pred_time:.1f} seconds")
print(f"✅ Best SMAPE: {best_score:.2f}%")
print(f"✅ Total features: {len(model.feature_names)}")

if best_score < 40:
    efficiency_rating = "🏆 EXCELLENT"
elif best_score < 45:
    efficiency_rating = "⭐ VERY GOOD"
elif best_score < 50:
    efficiency_rating = "✅ GOOD"
else:
    efficiency_rating = "📈 IMPROVING"

print(f"✅ Speed-Accuracy Rating: {efficiency_rating}")

# Quick visualization
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.hist(predictions, bins=50, alpha=0.7, color='green')
plt.xlabel('Predicted Price ($)')
plt.ylabel('Frequency')
plt.title('Prediction Distribution')

plt.subplot(1, 3, 2)
model_names = list(results.keys())
model_scores = list(results.values())
colors = ['gold' if score == min(model_scores) else 'skyblue' for score in model_scores]
plt.bar(range(len(model_names)), model_scores, color=colors)
plt.xlabel('Models')
plt.ylabel('SMAPE (%)')
plt.title('Model Performance')
plt.xticks(range(len(model_names)), model_names, rotation=45)

plt.subplot(1, 3, 3)
# Training time per model (estimated)
time_estimates = [training_time * 0.3, training_time * 0.25, training_time * 0.2, training_time * 0.15, training_time * 0.1]
model_subset = model_names[:5]
plt.bar(range(len(model_subset)), time_estimates[:len(model_subset)], color='orange', alpha=0.7)
plt.xlabel('Models')
plt.ylabel('Training Time (s)')
plt.title('Training Speed')
plt.xticks(range(len(model_subset)), model_subset, rotation=45)

plt.tight_layout()
plt.show()

print(f"\n🎉 SPEED-OPTIMIZED SOLUTION COMPLETE!")
print("=" * 45)
print(f"🎯 Achieved {best_score:.2f}% SMAPE in {total_time/60:.1f} minutes")
print(f"🚀 Ready for ML Challenge 2025!")

# Final validation
test_output = pd.read_csv('test_out.csv')
print(f"\n✅ Final Validation:")
print(f"   Shape: {test_output.shape}")
print(f"   No null values: {test_output.isnull().sum().sum() == 0}")
print(f"   All positive prices: {(test_output['price'] > 0).all()}")
print(f"   Sample preview:")
print(test_output.head(3).to_string(index=False))