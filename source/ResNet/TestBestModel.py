import torch
from torchvision import transforms
from PIL import Image

# 1. Prepare device and model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from ResNet.ResNetTrainer import ResNetTrainer  
trainer = ResNetTrainer(num_classes=6, learning_rate=0.001, device=device)
model = trainer.model
model.load_state_dict(torch.load('best_trash_model.pth', map_location=device))
model.eval()

# 2. Transofrmations same as in validation
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 3. Load image
img_path = '.\\test_pucha.jpg'
image = Image.open(img_path).convert('RGB')
input_tensor = val_transform(image).unsqueeze(0)  # -> [1, C, H, W]

# 4. Move to 
input_tensor = input_tensor.to(device)
with torch.no_grad():
    outputs = model(input_tensor)
    probs = torch.softmax(outputs, dim=1)
    pred_idx = torch.argmax(probs, dim=1).item()
    confidence = probs[0, pred_idx].item()

# 5. Map index for category
categories = ['biological', 'glass', 'metal', 'paper', 'plastic', 'trash']
pred_category = categories[pred_idx]

print(f"Predykcja: {pred_category} (pewność: {confidence*100:.2f}%)")
