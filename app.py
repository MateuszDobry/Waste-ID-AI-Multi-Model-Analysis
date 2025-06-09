from flask import Flask, request, jsonify, render_template
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io

app = Flask(__name__)

# Konfiguracja urządzenia
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Transformacje obrazu
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])

# Mapowanie indeksów na nazwy klas dla klasyfikacji śmieci
class_names = {
    0: "biological",
    1: "glass", 
    2: "metal",
    3: "paper",
    4: "plastic",
    5: "trash"
}

# Funkcja ładująca model ResNet o zadanej ścieżce do wag
def load_resnet_model(weights_path):
    model = models.resnet18(pretrained=True)
    num_classes = len(class_names)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# Funkcje dla dodatkowych modeli (drugi i trzeci) - analogicznie do ResNet
def load_second():
    pass

def load_third():
    pass

# Słownik instancji modeli
models_dict = {
    '1': load_resnet_model('models/resnet.pth'),
    '2': load_second(),
    '3': load_third()
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Sprawdź czy przesłano plik i model
        if 'image' not in request.files:
            return jsonify({'error': 'Brak pliku w żądaniu'}), 400
        if 'model' not in request.form:
            return jsonify({'error': 'Nie wybrano modelu'}), 400

        file = request.files['image']
        model_key = request.form['model']  # będzie string '1','2' lub '3'

        if file.filename == '':
            return jsonify({'error': 'Nie wybrano pliku'}), 400
        if model_key not in models_dict:
            return jsonify({'error': f'Nieprawidłowy model: {model_key}'}), 400

        # Wczytaj i przetwórz obraz
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)

        # Predykcja przy użyciu wybranego modelu
        model = models_dict[model_key]
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        predicted_class = predicted.item()
        confidence_score = confidence.item()

        # Przygotuj wynik
        result = {
            'predicted_class': predicted_class,
            'class_name': class_names.get(predicted_class, f'unknown_class_{predicted_class}'),
            'confidence': float(confidence_score),
            'model_used': model_key,
            'all_probabilities': {
                class_names.get(i, f'class_{i}'): float(prob)
                for i, prob in enumerate(probabilities[0].tolist())
            }
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
