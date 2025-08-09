import joblib
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from Definecnnmodel2 import CattleNet  # Make sure the filename matches exactly

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define the transform (must match training time!)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485], [0.229])  # For grayscale input
])

# Load model architecture
model = CattleNet().to(device)

# Ask user for model path and image path
model_path = input("Enter the model path (e.g., best_model.pth): ")
image_path = input("Enter the image path (e.g., side_view/12.png): ")

# Load model weights
state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
model.eval()

# Prediction function
def predict(image_path, model, transform, device):
    image = Image.open(image_path).convert("L")  # Grayscale
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image_tensor)
    return output.cpu().numpy()

# Predict and print
result = predict(image_path, model, transform, device)
print(f"📷 Predicted Height: {result[0][0]:.2f}, Weight: {result[0][1]:.2f}")

# Example normalization reversal
min_h, max_h = 100, 137
min_w, max_w = 341, 644

predicted_height_real = result[0][0] * (max_h - min_h) + min_h  
predicted_weight_real = result[0][1] * (max_w - min_w) + min_w  

print(f"Weight : {predicted_weight_real}Kg, Height : {predicted_height_real}cm")
bmi= predicted_weight_real/(predicted_height_real/100)**2
print(f"BMI of the animal : {bmi}")

# # Load the scaler
# scaler = joblib.load("scaler.pkl")

# # Model prediction (normalized)
# with torch.no_grad():
#     output = model(image_tensor.to(device))
#     output = output.cpu().numpy().reshape(1, -1)  # shape (1, 2)

# # Inverse transform to get real height and weight
# real_output = scaler.inverse_transform(output)
# real_height, real_weight = real_output[0]

# print(f"Real Height: {real_height:.2f}, Real Weight: {real_weight:.2f}")

# if(bmi<300):
#     print("The cattle in the given image is undernutritional(Malnutrition)")
# elif(bmi>300 and bmi<370):
#     print("The cattle in the given image is balanced Nutrition")
# else:
#     print("The cattle in the given image is overnutritional(Malnutrition)")