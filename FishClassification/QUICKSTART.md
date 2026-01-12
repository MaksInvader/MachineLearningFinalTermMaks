# Quick Start Guide - Fish Classification

## 🚀 Get Started in 3 Steps

### 1. Install Dependencies
```bash
pip install torch torchvision numpy pandas matplotlib Pillow tqdm scikit-learn
```

### 2. Load Pre-trained Model
```python
import torch
import torchvision.models as models

# Load best model (ConvNeXt Tiny - 95.17% accuracy)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize model
model = models.convnext_tiny(weights=None)
num_classes = 31
num_ftrs = model.classifier[2].in_features

# Replace classifier head
import torch.nn as nn
model.classifier = nn.Sequential(
    nn.Flatten(),
    nn.Linear(num_ftrs, 512),
    nn.ReLU(inplace=True),
    nn.Dropout(0.5),
    nn.Linear(512, 256),
    nn.ReLU(inplace=True),
    nn.Dropout(0.3),
    nn.Linear(256, num_classes)
)

# Load weights
checkpoint = torch.load('best_convnext_fish_model.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

print(f"✓ Model loaded! Accuracy: {checkpoint['val_acc']:.2f}%")
```

### 3. Classify Fish Image
```python
from PIL import Image
import torchvision.transforms as transforms

# Fish species names
class_names = ['Bangus', 'Big Head Carp', 'Black Spotted Barb', 'Catfish', 
               'Climbing Perch', 'Fourfinger Threadfin', 'Freshwater Eel',
               'Glass Perchlet', 'Goby', 'Gold Fish', 'Gourami', 'Grass Carp',
               'Green Spotted Puffer', 'Indian Carp', 'Indo-Pacific Tarpon',
               'Jaguar Gapote', 'Janitor Fish', 'Knifefish', 
               'Long-Snouted Pipefish', 'Mosquito Fish', 'Mudfish', 'Mullet',
               'Pangasius', 'Perch', 'Scat Fish', 'Silver Barb', 'Silver Carp',
               'Silver Perch', 'Snakehead', 'Tenpounder', 'Tilapia']

# Custom resize transform
class ResizePad224:
    def __init__(self, desired_size=224):
        self.desired_size = desired_size
    
    def __call__(self, image):
        old_size = image.size
        ratio = float(self.desired_size) / max(old_size)
        new_size = tuple([int(x * ratio) for x in old_size])
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        new_image = Image.new("RGB", (self.desired_size, self.desired_size))
        paste_position = ((self.desired_size - new_size[0]) // 2,
                          (self.desired_size - new_size[1]) // 2)
        new_image.paste(image, paste_position)
        return new_image

# Image preprocessing
transform = transforms.Compose([
    ResizePad224(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load and classify image
image_path = 'path/to/your/fish.jpg'
image = Image.open(image_path).convert('RGB')
image_tensor = transform(image).unsqueeze(0).to(device)

# Predict
with torch.no_grad():
    outputs = model(image_tensor)
    probabilities = torch.nn.functional.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

print(f"🐟 Predicted: {class_names[predicted.item()]}")
print(f"📊 Confidence: {confidence.item()*100:.2f}%")

# Top 3 predictions
top3_prob, top3_idx = torch.topk(probabilities, 3)
print("\n🏆 Top 3 Predictions:")
for i in range(3):
    print(f"{i+1}. {class_names[top3_idx[0][i]]}: {top3_prob[0][i]*100:.2f}%")
```

## 📊 Model Options

### ConvNeXt Tiny (Recommended)
- **File**: `best_convnext_fish_model.pth`
- **Accuracy**: 95.17%
- **Best for**: Highest accuracy applications

### EfficientNet-B0 (Production)
- **File**: `best_efficientnet_fish_model.pth`
- **Accuracy**: 90.18%
- **Best for**: Fast inference, production deployment

### MobileNetV3-Small (Mobile)
- **File**: `best_mobilenet_fish_model.pth`
- **Accuracy**: 85.24%
- **Best for**: Mobile apps, edge devices

### DenseNet121 (Robust)
- **File**: `best_densenet_fish_model.pth`
- **Accuracy**: 89.72%
- **Best for**: Robust feature extraction

### Custom CNN (Baseline)
- **File**: `best_fish_model.pth`
- **Accuracy**: 68.37%
- **Best for**: Educational purposes, lightweight deployment

## 🔧 Troubleshooting

### CUDA Out of Memory
```python
# Use smaller batch size
batch_size = 32  # Instead of 128

# Or use CPU
device = torch.device("cpu")
```

### Missing Dependencies
```bash
# Install all at once
pip install -r requirements.txt

# Or manually
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Image Loading Issues
```python
# Ensure RGB format
image = Image.open(path).convert('RGB')

# Check image size
print(f"Image size: {image.size}")
```

## 📚 Next Steps

1. **Explore the notebook**: Open `EDA.ipynb` to see full pipeline
2. **Test on your images**: Replace `image_path` with your fish photos
3. **Fine-tune**: Retrain on your specific fish species
4. **Deploy**: Build web app or mobile app using the models

## 💡 Tips

- Use ConvNeXt Tiny for best accuracy
- Preprocess images exactly as shown (ResizePad224 + normalization)
- Images should be clear and contain a single fish
- Model works best with images similar to training data
- Consider ensemble methods for even higher accuracy

## 📞 Support

- See full documentation in `README.md`
- Check training details in `EDA.ipynb`
- Review model architectures in notebook cells

Happy Fish Classification! 🐟🎣
