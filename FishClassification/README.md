# Fish Classification using Deep Learning

A comprehensive machine learning project for classifying 31 different species of fish using both custom CNN architectures and transfer learning with state-of-the-art pre-trained models.

![Model Comparison](models_comparison.png)

## 🎯 Project Highlights

- **31 Fish Species** classified with high accuracy
- **5 Deep Learning Models** evaluated and compared
- **Best Model**: ConvNeXt Tiny achieving **95.17% test accuracy**
- **Transfer Learning**: Demonstrates 27% improvement over custom CNN (95.17% vs 68.37%)
- **Production-Ready**: Multiple model checkpoints available for deployment
- **Comprehensive Pipeline**: End-to-end implementation from EDA to evaluation

## 📊 Quick Results

| Model | Accuracy | F1-Score | Parameters |
|-------|----------|----------|------------|
| ConvNeXt Tiny | 95.17% | 0.952 | 400K (trainable) |
| EfficientNet-B0 | 90.18% | 0.902 | 400K (trainable) |
| DenseNet121 | 89.72% | 0.898 | 400K (trainable) |
| MobileNetV3-Small | 85.24% | 0.852 | 380K (trainable) |
| Custom CNN | 68.37% | 0.682 | 3.5M (all trainable) |

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Models](#models)
- [Training Strategy](#training-strategy)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Model Checkpoints](#model-checkpoints)
- [Project Structure](#project-structure)
- [Quick Start Guide](QUICKSTART.md) 📖

## Overview

This project implements multiple deep learning approaches to classify fish images across 31 different species. The study compares:
- **Custom CNN Architecture** - Built from scratch for this specific task
- **Transfer Learning Models** - Fine-tuned pre-trained models including ConvNeXt, EfficientNet, MobileNetV3, and DenseNet

## Dataset

### Dataset Structure
The dataset is organized into three splits:
- **Training Set**: Used for model training
- **Validation Set**: Used for hyperparameter tuning and model selection
- **Test Set**: Used for final evaluation

### Fish Species (31 Classes)
1. Bangus
2. Big Head Carp
3. Black Spotted Barb
4. Catfish
5. Climbing Perch
6. Fourfinger Threadfin
7. Freshwater Eel
8. Glass Perchlet
9. Goby
10. Gold Fish
11. Gourami
12. Grass Carp
13. Green Spotted Puffer
14. Indian Carp
15. Indo-Pacific Tarpon
16. Jaguar Gapote
17. Janitor Fish
18. Knifefish
19. Long-Snouted Pipefish
20. Mosquito Fish
21. Mudfish
22. Mullet
23. Pangasius
24. Perch
25. Scat Fish
26. Silver Barb
27. Silver Carp
28. Silver Perch
29. Snakehead
30. Tenpounder
31. Tilapia

### Dataset Location
```
FishImgDataset/
├── train/
│   ├── Bangus/
│   ├── Big Head Carp/
│   └── ... (31 classes)
├── val/
│   ├── Bangus/
│   ├── Big Head Carp/
│   └── ... (31 classes)
└── test/
    ├── Bangus/
    ├── Big Head Carp/
    └── ... (31 classes)
```

## Data Preprocessing

### Exploratory Data Analysis (EDA)
1. **Class Distribution Analysis**: Analyzed the number of images per class to identify imbalances
2. **Image Dimension Analysis**: 
   - Computed min, max, mean, and standard deviation of image dimensions
   - Identified images with dimensions less than 100x100 pixels
3. **File Format Analysis**: Identified various formats (JPG, GIF, PNG, etc.)

### Data Cleaning Steps
1. **Format Standardization**: Converted all images to JPG format
2. **Size Pruning**: Removed images smaller than 100x100 pixels
3. **Size Optimization**: Resized large images to maximum 512px while preserving aspect ratio
4. **Quality**: Maintained JPEG quality at 95% during conversion

### Data Augmentation Pipeline

#### Training Augmentations
- Random horizontal flip (p=0.5)
- Random rotation (±15 degrees)
- Color jitter (brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
- Custom resize with padding to 224×224 (preserves aspect ratio)
- ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]

#### Validation/Test Pipeline
- Custom resize with padding to 224×224
- ImageNet normalization

### Class Imbalance Handling
- **WeightedRandomSampler**: Balances class distribution during training
- **Weighted CrossEntropyLoss**: Assigns higher weights to underrepresented classes

## Models

### 1. Custom CNN (FishClassifier)
**Architecture:**
- 3 Convolutional Blocks (32 → 64 → 128 channels)
- Each block: 2 Conv2D + BatchNorm + ReLU + MaxPool
- Adaptive Global Average Pooling
- Fully Connected Head: 128 → 256 → 128 → 31 classes
- Dropout (0.5, 0.3) for regularization

**Parameters:** ~3.5M trainable parameters

### 2. ConvNeXt Tiny (Transfer Learning)
**Architecture:**
- Pre-trained ConvNeXt Tiny backbone (frozen)
- Custom classifier head: 1024 → 512 → 256 → 31 classes
- Dropout (0.5, 0.3) for regularization

**Parameters:** ~400K trainable parameters (28M total)

### 3. EfficientNet-B0 (Transfer Learning)
**Architecture:**
- Pre-trained EfficientNet-B0 backbone (frozen)
- Custom classifier head: 1280 → 512 → 256 → 31 classes
- Dropout (0.5, 0.3) for regularization

**Parameters:** ~400K trainable parameters (5.3M total)

### 4. MobileNetV3 Small (Transfer Learning)
**Architecture:**
- Pre-trained MobileNetV3 Small backbone (frozen)
- Custom classifier head: 576 → 512 → 256 → 31 classes
- Dropout (0.5, 0.3) for regularization

**Parameters:** ~380K trainable parameters (2.5M total)

### 5. DenseNet121 (Transfer Learning)
**Architecture:**
- Pre-trained DenseNet121 backbone (frozen)
- Custom classifier head: 1024 → 512 → 256 → 31 classes
- Dropout (0.5, 0.3) for regularization

**Parameters:** ~400K trainable parameters (8M total)

## Training Strategy

### Optimization
- **Loss Function**: Weighted CrossEntropyLoss (class-weighted)
- **Optimizer**: Adam (lr=0.001, weight_decay=1e-4)
- **Learning Rate Scheduler**: ReduceLROnPlateau (factor=0.5, patience=5)
- **Mixed Precision Training**: Enabled for transfer learning models (2-3x speedup)

### Training Configuration
- **Batch Size**: 128
- **Maximum Epochs**: 50-100 (depending on model)
- **Early Stopping**: Patience=10-15 epochs, min_delta=0.001

### Hardware
- **Device**: CUDA (GPU-accelerated training)
- **WSL2 Compatibility**: num_workers=0 for DataLoader to avoid memory allocation issues

### Evaluation Metrics
- **Accuracy**: Overall classification accuracy
- **F1-Macro**: Unweighted average F1 across all classes (handles imbalance)
- **F1-Weighted**: Sample-weighted average F1 score
- **Precision & Recall**: Weighted averages
- **Classification Report**: Per-class precision, recall, and F1-score

### Model Selection Criterion
Models are saved based on the best **Validation F1-Weighted Score**, which better handles class imbalance than simple accuracy.

## Results

### Model Comparison on Test Set

| Model | Test Accuracy (%) | F1-Weighted | F1-Macro | Precision | Recall |
|-------|------------------|-------------|-----------|-----------|--------|
| **ConvNeXt Tiny** | **95.17** | **0.9520** | **0.9511** | **0.9556** | **0.9517** |
| **EfficientNet-B0** | **90.18** | **0.9020** | **0.9025** | **0.9099** | **0.9018** |
| **DenseNet121** | **89.72** | **0.8980** | **0.9007** | **0.9091** | **0.8972** |
| **MobileNetV3-Small** | **85.24** | **0.8518** | **0.8586** | **0.8686** | **0.8524** |
| **Custom CNN** | **68.37** | **0.6819** | **0.6961** | **0.7432** | **0.6837** |

![Model Comparison](models_comparison.png)
*Visual comparison of all models on test set metrics*

### Key Findings
1. **Transfer Learning Superiority**: Pre-trained models significantly outperform custom CNN (90%+ vs 68% accuracy)
2. **Best Model**: ConvNeXt Tiny achieves exceptional **95.17% accuracy** with balanced precision and recall
3. **EfficientNet Performance**: Strong second place at 90.18% accuracy, excellent efficiency
4. **DenseNet Reliability**: 89.72% accuracy with robust F1-Macro score (0.9007)
5. **Mobile Efficiency**: MobileNetV3-Small offers 85.24% accuracy with minimal parameters (ideal for deployment)
6. **Custom CNN Baseline**: 68.37% accuracy demonstrates the value of transfer learning

### Training Visualizations

#### ConvNeXt Tiny Training History
![ConvNeXt Training](convnext_training_history.png)

#### EfficientNet-B0 Training History
![EfficientNet Training](efficientnet-b0_training_history.png)

#### DenseNet121 Training History
![DenseNet Training](densenet121_training_history.png)

#### MobileNetV3-Small Training History
![MobileNetV3 Training](mobilenetv3-small_training_history.png)

#### Custom CNN Training History
![Custom CNN Training](training_history.png)

### Additional Visualizations
The notebook generates:
- Per-epoch training metrics (loss, accuracy, F1 scores)
- Class imbalance distribution charts
- Sample prediction visualizations with ground truth labels
- Per-class classification reports

### Performance Analysis

#### Why ConvNeXt Tiny Wins:
- **Modern Architecture**: Incorporates latest architectural innovations from 2022
- **Better Feature Extraction**: Deeper and more efficient than older architectures
- **Optimal Balance**: Small enough to train quickly, large enough to capture complex patterns
- **Strong Regularization**: Built-in techniques prevent overfitting

#### Model Selection Guidelines:
- **Highest Accuracy**: ConvNeXt Tiny (95.17%) - Best for applications where accuracy is critical
- **Best Speed/Accuracy**: EfficientNet-B0 (90.18%) - Excellent balance for production
- **Most Lightweight**: MobileNetV3-Small (85.24%) - Perfect for mobile/edge devices
- **Most Robust**: DenseNet121 (89.72%) - Strong feature reuse and gradient flow
- **From Scratch**: Custom CNN (68.37%) - Good baseline, room for architectural improvements

## Installation

### Quick Installation
```bash
pip install -r requirements.txt
```

### Manual Installation
```bash
pip install torch torchvision
pip install numpy pandas matplotlib
pip install Pillow tqdm
pip install scikit-learn
```

### Full Requirements
- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy
- pandas
- matplotlib
- Pillow (PIL)
- tqdm
- scikit-learn

> 💡 **Quick Start**: See [QUICKSTART.md](QUICKSTART.md) for a fast-track guide to loading and using the models!

## Usage

### 1. Running the Notebook
Open and run `EDA.ipynb` sequentially to:
- Perform exploratory data analysis
- Preprocess the dataset
- Train all models
- Evaluate and compare results

### 2. Training Individual Models

```python
# Load dataset
dataset_loc = "./FishImgDataset"

# Define transforms
data_transforms = {
    'train': transforms.Compose([...]),
    'val': transforms.Compose([...])
}

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=128, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

# Initialize model
model = FishClassifier(num_classes=31)  # or any transfer learning model

# Train
for epoch in range(num_epochs):
    train_loss, train_acc, train_f1_macro, train_f1_weighted = train_epoch(...)
    val_loss, val_acc, val_f1_macro, val_f1_weighted, ... = validate_epoch(...)
```

### 3. Loading Pre-trained Checkpoints

```python
# Load Custom CNN
checkpoint = torch.load('best_fish_model.pth', map_location=device)
model1 = FishClassifierOLD(num_classes=31)
model1.load_state_dict(checkpoint['model_state_dict'])
model1.eval()

# Load Transfer Learning Model
checkpoint = torch.load('best_convnext_fish_model.pth', map_location=device)
model2.load_state_dict(checkpoint['model_state_dict'])
model2.eval()
```

### 4. Making Predictions

```python
# Prepare image
img = Image.open('path/to/fish.jpg')
img_tensor = data_transforms['val'](img).unsqueeze(0).to(device)

# Predict
model.eval()
with torch.no_grad():
    output = model(img_tensor)
    _, predicted = torch.max(output, 1)
    
print(f"Predicted class: {class_names[predicted.item()]}")
```

## Model Checkpoints

The following checkpoint files are generated during training:

| Filename | Model | Description |
|----------|-------|-------------|
| `best_fish_model.pth` | Custom CNN | Best custom CNN based on validation F1 |
| `best_convnext_fish_model.pth` | ConvNeXt Tiny | Best ConvNeXt model |
| `best_efficientnet_fish_model.pth` | EfficientNet-B0 | Best EfficientNet model |
| `best_mobilenet_fish_model.pth` | MobileNetV3-Small | Best MobileNet model |
| `best_densenet_fish_model.pth` | DenseNet121 | Best DenseNet model |
| `checkpoints/model_epoch_*.pth` | Various | Periodic checkpoints during training |

Each checkpoint contains:
- `model_state_dict`: Model weights
- `optimizer_state_dict`: Optimizer state
- `epoch`: Training epoch number
- `val_f1_weighted`: Best validation F1 score
- `val_acc`: Validation accuracy
- `class_names`: List of class names

## Project Structure

```
FishClassification/
├── EDA.ipynb                           # Main notebook with EDA and training
├── README.md                           # This file (complete documentation)
├── QUICKSTART.md                       # Quick start guide for fast deployment
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Git ignore file
├── FishImgDataset/                     # Dataset directory
│   ├── train/                          # Training images (31 classes)
│   ├── val/                            # Validation images (31 classes)
│   └── test/                           # Test images (31 classes)
├── checkpoints/                        # Training checkpoints
│   └── model_epoch_10.pth
├── best_fish_model.pth                 # Best Custom CNN checkpoint (68.37%)
├── best_convnext_fish_model.pth        # Best ConvNeXt checkpoint (95.17%) ⭐
├── best_efficientnet_fish_model.pth    # Best EfficientNet checkpoint (90.18%)
├── best_mobilenet_fish_model.pth       # Best MobileNetV3 checkpoint (85.24%)
├── best_densenet_fish_model.pth        # Best DenseNet checkpoint (89.72%)
├── training_history.png                # Custom CNN training visualization
├── convnext_training_history.png       # ConvNeXt training visualization
├── efficientnet-b0_training_history.png # EfficientNet training visualization
├── mobilenetv3-small_training_history.png # MobileNet training visualization
├── densenet121_training_history.png    # DenseNet training visualization
└── models_comparison.png               # Model comparison charts ⭐
```

## Key Features

### 1. Robust Data Pipeline
- Custom `ResizePad224` transform maintains aspect ratio
- Comprehensive augmentation for better generalization
- Class-weighted sampling for imbalanced datasets

### 2. Advanced Training Techniques
- Early stopping to prevent overfitting
- Learning rate scheduling based on validation metrics
- Mixed precision training for faster convergence
- Weighted loss function for class imbalance

### 3. Comprehensive Evaluation
- Multiple metrics (accuracy, F1-macro, F1-weighted, precision, recall)
- Per-class classification reports
- Visual comparison of model predictions
- Training history visualization

### 4. Transfer Learning Optimization
- Frozen backbone for faster training
- Custom classifier heads optimized for 31-class problem
- Efficient fine-tuning with minimal trainable parameters

## Technical Notes

### WSL2 Compatibility
The code is optimized for WSL2 environments:
- `num_workers=0` in DataLoaders to avoid memory allocation issues
- Explicit CUDA memory management with `torch.cuda.empty_cache()`

### Mixed Precision Training
Transfer learning models use automatic mixed precision (AMP) for:
- 2-3x training speedup
- Reduced memory consumption
- Maintained model accuracy

### ResizePad Transform
Custom transformation that:
1. Resizes image while preserving aspect ratio
2. Pads to 224×224 with black borders
3. Prevents distortion of fish shapes

## Future Improvements

1. **Model Ensemble**: Combine predictions from top models (ConvNeXt + EfficientNet) for potentially >96% accuracy
2. **Data Augmentation**: Add advanced techniques (Mixup, CutMix, AutoAugment) to further improve generalization
3. **Architecture Search**: Experiment with Vision Transformers (ViT) and newer architectures
4. **Deployment**: Create REST API or web interface for real-time fish classification
5. **Mobile Optimization**: Quantize MobileNetV3-Small for edge deployment (further 4x speedup)
6. **Active Learning**: Identify and label challenging examples to improve model robustness
7. **Explainability**: Add Grad-CAM visualizations to understand model decision-making
8. **Multi-Task Learning**: Extend to predict fish size, health status, or habitat information
9. **Fine-Grained Classification**: Distinguish between subspecies or age groups
10. **Real-Time Video**: Adapt models for fish classification in video streams

## Citation

If you use this project, please cite:
```
Fish Classification using Deep Learning
Final Term Machine Learning Project
January 2026
```

## License

This project is for educational purposes.

## Acknowledgments

- Pre-trained models from PyTorch/torchvision
- Fish dataset contributors
- PyTorch and scikit-learn communities

## 📈 Project Summary

This project successfully demonstrates the power of transfer learning in computer vision tasks:

- **5 models trained and evaluated** on 31 fish species
- **ConvNeXt Tiny emerged as the clear winner** with 95.17% accuracy
- **Transfer learning proved highly effective**, outperforming custom CNN by 27%
- **Multiple deployment options** available based on accuracy vs efficiency trade-offs
- **Complete reproducible pipeline** from data preprocessing to model evaluation

### Key Takeaways:
1. ✅ Transfer learning is essential for achieving high accuracy with limited data
2. ✅ Modern architectures (ConvNeXt, EfficientNet) significantly outperform traditional CNNs
3. ✅ Proper data preprocessing and augmentation are critical for model performance
4. ✅ Class imbalance handling (weighted sampling + weighted loss) improves F1 scores
5. ✅ Early stopping and learning rate scheduling prevent overfitting

### Recommended Model:
**ConvNeXt Tiny** - Best overall performance with 95.17% accuracy and balanced precision/recall

### Alternative Options:
- **EfficientNet-B0** for production deployment (90.18% accuracy, fast inference)
- **MobileNetV3-Small** for mobile/edge devices (85.24% accuracy, minimal footprint)

---

**Last Updated**: January 2026  
**Author**: Muhammad Adrean Karim Syauqy  
**Course**: Final Term Machine Learning Project
