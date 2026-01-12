# Final Term Machine Learning Projects
**Muhammad Adrean Karim Syauqy (1103223168) - TK-46-04**

## 📋 Purpose
This repository contains three machine learning projects developed as part of the Final Term Examination for Machine Learning Class. Each project demonstrates different ML techniques including deep learning for image classification, ensemble methods for fraud detection, and regression for music popularity prediction.

## 🎯 Project Overview
This repository showcases practical implementations of various machine learning algorithms across different domains:

### 1. **Fish Classification** 🐟
- **Task**: Multi-class image classification
- **Domain**: Computer Vision
- **Dataset**: Fish species images
- **Approach**: Deep Learning with Transfer Learning

### 2. **Fraud Detection** 💳
- **Task**: Binary classification for fraudulent transactions
- **Domain**: Financial Security
- **Dataset**: Transaction data
- **Approach**: Ensemble Learning with Gradient Boosting

### 3. **Music Regression** 🎵
- **Task**: Regression for music popularity prediction
- **Domain**: Entertainment Analytics
- **Dataset**: Music features and metrics
- **Approach**: Regression modeling

---

## 🤖 Models and Results

### Fish Classification
**Models Implemented:**
- **ResNet** (baseline) - `best_fish_model.pth`
- **ConvNeXt** - `best_convnext_fish_model.pth`
- **DenseNet** - `best_densenet_fish_model.pth`
- **EfficientNet** - `best_efficientnet_fish_model.pth`
- **MobileNet** - `best_mobilenet_fish_model.pth`

**Key Metrics:**
- Accuracy, Precision, Recall, F1-Score
- Results documented in notebooks and model checkpoints

### Fraud Detection
**Models Implemented:**
- **XGBoost** - `submission_xgb.csv`
- **LightGBM** - `submission_lgb.csv`
- **CatBoost** - `catboost_model.cbm` / `submission_cat.csv`
- **Ensemble (Average)** - `submission_ensemble_avg.csv`
- **Ensemble (Weighted)** - `submission_ensemble_weighted.csv`
- **Best Model** - `submission_best_model.csv`

**Key Metrics:**
- AUC-ROC, Precision, Recall, F1-Score
- Training logs available in `catboost_info/`

### Music Regression
**Models Implemented:**
- Various regression algorithms (detailed in notebooks)

**Key Metrics:**
- RMSE, MAE, R² Score
- Results documented in training notebook

---

## 📂 Repository Navigation

### Directory Structure
```
FinalTermML/
├── README.md                          # This file
├── FishClassification/
│   ├── EDA.ipynb                     # Exploratory Data Analysis
│   ├── QUICKSTART.md                 # Quick start guide
│   ├── README.md                     # Project-specific documentation
│   ├── requirements.txt              # Python dependencies
│   ├── best_*_model.pth             # Trained model weights
│   └── checkpoints/                  # Training checkpoints
├── FraudDetection/
│   ├── EDA.ipynb                     # Exploratory Data Analysis
│   ├── train.ipynb                   # Model training notebook
│   ├── test.ipynb                    # Model testing notebook
│   ├── README.md                     # Project-specific documentation
│   ├── *_model.cbm                   # CatBoost model
│   ├── submission_*.csv              # Model predictions
│   └── catboost_info/                # Training logs and metrics
└── MusicRegression/
    ├── EDA.ipynb                     # Exploratory Data Analysis
    ├── train.ipynb                   # Model training notebook
    ├── README.md                     # Project-specific documentation
    └── midterm-regresi-dataset*.csv  # Dataset files
```

### How to Navigate Each Project

#### 🐟 Fish Classification
1. Start with [FishClassification/README.md](FishClassification/README.md) or [FishClassification/QUICKSTART.md](FishClassification/QUICKSTART.md)
2. Review [FishClassification/EDA.ipynb](FishClassification/EDA.ipynb) for data exploration
3. Check `requirements.txt` for dependencies
4. Load pre-trained models (`.pth` files) for inference

#### 💳 Fraud Detection
1. Start with [FraudDetection/README.md](FraudDetection/README.md)
2. Explore the data in [FraudDetection/EDA.ipynb](FraudDetection/EDA.ipynb)
3. Review model training in [FraudDetection/train.ipynb](FraudDetection/train.ipynb)
4. Check predictions in [FraudDetection/test.ipynb](FraudDetection/test.ipynb)
5. Compare submission files to see different model performances

#### 🎵 Music Regression
1. Start with [MusicRegression/README.md](MusicRegression/README.md)
2. Explore the data in [MusicRegression/EDA.ipynb](MusicRegression/EDA.ipynb)
3. Review model training in [MusicRegression/train.ipynb](MusicRegression/train.ipynb)

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Jupyter Notebook / JupyterLab
- Required packages (see individual `requirements.txt` files)

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd FinalTermML

# Install dependencies for each project
cd FishClassification
pip install -r requirements.txt

cd ../FraudDetection
pip install -r requirements.txt  # if exists

cd ../MusicRegression
pip install -r requirements.txt  # if exists
```

### Running the Notebooks
```bash
# Launch Jupyter
jupyter notebook

# Navigate to the desired project folder and open .ipynb files
```

---

## 📊 Additional Files
- [Google Drive Folder](https://drive.google.com/drive/folders/1z2rMGiiDFUHS3In6zOK4qdRnMorTZ9gt?usp=sharing) - Additional resources, datasets, and supplementary materials

---

## 📝 Notes
- Each project folder contains its own README with detailed information
- EDA notebooks provide insights into data distributions and patterns
- Model weights and predictions are saved for reproducibility
- Training logs and metrics are available in respective directories

---

## 👨‍💻 Author
**Muhammad Adrean Karim Syauqy**  
Student ID: 1103223168  
Class: TK-46-04  
Machine Learning Class - Final Term Project

---

## 📄 License
This project is submitted as part of academic coursework.