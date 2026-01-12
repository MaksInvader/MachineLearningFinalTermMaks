# Music Year Prediction - Regression Analysis

A machine learning project comparing linear models and gradient boosting algorithms to predict the release year of songs based on audio features.

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Models Evaluated](#models-evaluated)
- [Results](#results)
- [Key Insights](#key-insights)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Usage](#usage)

---

## 🎯 Project Overview

This project implements a comprehensive comparison between **linear regression models** and **gradient boosting algorithms** for predicting music release years from audio features. The analysis follows machine learning best practices including:

- ✅ Time-aware train/validation split (no temporal leakage)
- ✅ Separate preprocessing pipelines for different model types
- ✅ MAE (Mean Absolute Error) as the primary evaluation metric
- ✅ No target variable transformation
- ✅ Proper feature scaling for linear models only

---

## 📊 Dataset

### Overview
- **Total Samples**: 515,345
- **Features**: 90 audio features (f1 to f90)
- **Target Variable**: Year (release year of songs)
- **Year Range**: 1922 - 2011
- **Missing Values**: None (0)

### Data Quality
- **Complete Dataset**: No missing values detected
- **Outliers in Target**: 0 (0.00%)
- **Feature Value Range**: Varies across features
- **Target Distribution**: 
  - Mean: 1999.45
  - Median: 2002.00
  - Std Dev: 11.97

### Key Characteristics
- All features are numerical (no encoding needed)
- Strong correlations detected between some features and target
- Feature scaling required for linear models
- Time-based structure suitable for temporal split

---

## 🔬 Methodology

### 1. Exploratory Data Analysis (EDA)
Conducted comprehensive analysis including:
- Dataset overview and statistics
- Target variable distribution analysis
- Feature correlation analysis
- Outlier detection using IQR method
- Distribution analysis (skewness & kurtosis)
- Feature importance preview

**Notebook**: [EDA.ipynb](EDA.ipynb)

### 2. Model Training & Evaluation

#### Data Split Strategy
**Time-aware split** to prevent temporal leakage:
```
Training Set:   Years ≤ 2005
Validation Set: Years > 2005
```

This ensures the model predicts the **future from the past**, simulating real-world deployment.

#### Preprocessing Pipelines

**Pipeline A: Linear Models (Ridge/Lasso/ElasticNet)**
- StandardScaler (mandatory for scale-sensitive models)
- Regularization (Ridge, Lasso, or ElasticNet)

**Pipeline B: Gradient Boosters (LightGBM/XGBoost)**
- No scaling (tree-based models are scale-invariant)
- Early stopping to prevent overfitting

**Notebook**: [train.ipynb](train.ipynb)

---

## 🤖 Models Evaluated

| Model | Type | Scaling | Regularization | Key Parameters |
|-------|------|---------|----------------|----------------|
| **Ridge** | Linear | Yes (StandardScaler) | L2 | alpha=1.0 |
| **Lasso** | Linear | Yes (StandardScaler) | L1 | alpha=1.0 |
| **ElasticNet** | Linear | Yes (StandardScaler) | L1+L2 | alpha=1.0, l1_ratio=0.5 |
| **LightGBM** | Gradient Boosting | No | - | n_estimators=500, lr=0.05, num_leaves=64 |
| **XGBoost** | Gradient Boosting | No | - | n_estimators=500, lr=0.05, max_depth=6 |

---

## 📈 Results

### Model Performance Comparison

| Rank | Model | Type | Val MAE (years) | Improvement vs Ridge |
|------|-------|------|-----------------|---------------------|
| 🥇 | **XGBoost** | Gradient Boosting | **8.8454** | **10.1%** |
| 🥈 | **LightGBM** | Gradient Boosting | **8.8930** | **9.6%** |
| 🥉 | **Ridge** | Linear | **9.8408** | - (baseline) |
| 4 | **ElasticNet** | Linear | 12.0390 | -22.3% |
| 5 | **Lasso** | Linear | 12.2641 | -24.6% |

### Comprehensive Error Statistics

```
================================================================================
MODEL PERFORMANCE DETAILED ANALYSIS
================================================================================

Ridge:
  MAE:          9.8408 years
  Median Error: 9.6193 years
  Max Error:    50.7749 years
  Within  5y:   10.22%
  Within 10y:   54.28%

Lasso:
  MAE:          12.2641 years
  Median Error: 12.1357 years
  Max Error:    24.9921 years
  Within  5y:   0.00%
  Within 10y:   9.51%

ElasticNet:
  MAE:          12.0390 years
  Median Error: 11.9357 years
  Max Error:    26.7109 years
  Within  5y:   0.04%
  Within 10y:   14.44%

LightGBM:
  MAE:          8.8930 years
  Median Error: 8.1361 years
  Max Error:    46.2560 years
  Within  5y:   15.01%
  Within 10y:   67.75%

XGBoost:
  MAE:          8.8454 years
  Median Error: 8.1571 years
  Max Error:    41.1483 years
  Within  5y:   17.50%  ⭐ Best
  Within 10y:   66.74%

================================================================================
```

### Key Performance Metrics

#### Best Model: XGBoost
- **Validation MAE**: 8.85 years
- **Predictions within 5 years**: 17.50%
- **Predictions within 10 years**: 66.74%
- **Median Error**: 8.16 years

#### Performance Improvement
- **XGBoost vs Ridge**: 10.1% better (Δ 0.996 years)
- **LightGBM vs Ridge**: 9.6% better (Δ 0.948 years)

---

## 💡 Key Insights

### 1. Model Type Comparison
- **Gradient Boosting models significantly outperform linear models**
  - XGBoost: 8.85 years MAE
  - LightGBM: 8.89 years MAE
  - Ridge: 9.84 years MAE
  - Lasso/ElasticNet: >12 years MAE

### 2. Importance of Feature Scaling
- Feature scaling is **critical** for linear models
- Without proper scaling, linear models underperform
- Tree-based models are naturally scale-invariant

### 3. Regularization Effects
- **Ridge** (L2) performs best among linear models
- **Lasso** (L1) and **ElasticNet** show aggressive feature selection but worse performance
- Suggests that most features contribute useful information

### 4. Time-Aware Split Benefits
- Ensures realistic evaluation
- Prevents temporal leakage
- Simulates production deployment scenario

### 5. Prediction Quality
- Best model (XGBoost) predicts within ~9 years on average
- 67% of predictions within 10-year window
- 17.5% of predictions within 5-year window

### 6. Model Complexity vs Performance
- Gradient boosting's ability to capture **non-linear relationships** is crucial
- Linear assumptions are too restrictive for this dataset
- Early stopping prevents overfitting in gradient boosters

---

## 📁 Project Structure

```
MusicRegression/
├── README.md                                  # This file
├── EDA.ipynb                                  # Exploratory Data Analysis
├── train.ipynb                                # Model Training & Evaluation
├── midterm-regresi-dataset.csv               # Original dataset (no headers)
└── midterm-regresi-dataset-headered.csv      # Processed dataset with headers
```

---

## 🛠️ Requirements

### Python Packages
```
pandas
numpy
matplotlib
seaborn
scikit-learn
lightgbm
xgboost
scipy
```

### Installation
```bash
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm xgboost scipy
```

---

## 🚀 Usage

### 1. Exploratory Data Analysis
```bash
jupyter notebook EDA.ipynb
```

Run all cells to:
- Load and explore the dataset
- Analyze target variable distribution
- Examine feature correlations
- Detect outliers
- Generate the headered CSV file

### 2. Model Training
```bash
jupyter notebook train.ipynb
```

Run all cells to:
- Load preprocessed data
- Perform time-aware train/val split
- Train all 5 models
- Compare performance
- Generate visualizations
- View comprehensive results

---

## 📊 Visualizations

The notebooks include comprehensive visualizations:

### EDA.ipynb
- Target variable distributions (histogram, boxplot, KDE)
- Feature distributions
- Correlation heatmaps
- Scatter plots (features vs year)

### train.ipynb
- Model performance bar chart
- Actual vs Predicted scatter plots (all models)
- Residual plots (all models)
- Error distribution histograms (all models)
- Feature importance (LightGBM)

---

## 🎓 Methodology Checklist

✅ **Time-aware split** (no future leakage)  
✅ **Separate preprocessing pipelines**  
✅ **Feature scaling for linear models only**  
✅ **No target transformation**  
✅ **MAE as primary metric**  
✅ **Early stopping for gradient boosters**  
✅ **No data leakage** (scaling after split)  
✅ **Fair comparison** (same train/val split)  
✅ **Robust evaluation** (MAE handles outliers)

---

## 🚀 Future Improvements (Optional)

1. **RobustScaler** for linear models (better outlier handling)
2. **Hyperparameter tuning** using GridSearchCV or Optuna
3. **Quantile regression** for uncertainty estimation
4. **Feature engineering** (interactions, polynomial features)
5. **Ensemble methods** (stacking, blending)
6. **Deep learning** approaches (Neural Networks)
7. **Feature selection** based on importance scores
8. **Cross-validation** for more robust evaluation

---

## 📝 Conclusion

This project demonstrates that:

1. **Gradient boosting algorithms (XGBoost, LightGBM) significantly outperform linear models** for music year prediction, achieving ~9 years MAE vs ~10-12 years for linear models.

2. **Proper methodology matters**: Time-aware splitting, appropriate preprocessing, and fair comparison lead to reliable results.

3. **Feature scaling is crucial** for linear models but unnecessary for tree-based models.

4. **Non-linear relationships** in audio features make gradient boosting more suitable than linear regression.

5. **Best model (XGBoost)** achieves 8.85 years MAE with 67% of predictions within 10 years.

The analysis provides a strong foundation for production deployment and further optimization.

---

## 👨‍💻 Author

Muhammad Adrean Karim Syauqy
Final Term ML Project - Music Regression Analysis

---

## 📄 License

This project is for educational purposes.

---

**Last Updated**: January 2026
