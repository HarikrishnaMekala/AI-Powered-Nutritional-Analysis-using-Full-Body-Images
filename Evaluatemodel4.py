import torch
import torch.nn as nn
import numpy as np
from torchvision import models
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ✅ Load the same model architecture as used in training
class CattleNet(nn.Module):
    def __init__(self):
        super(CattleNet, self).__init__()
        self.model = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.DEFAULT)
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # Adjust for 1-channel input
        self.model.fc = nn.Linear(2048, 2)  # Output (Height, Weight)

    def forward(self, x):
        return self.model(x)

# ✅ Load trained model weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CattleNet().to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))  # Ensure model was saved as "best_model.pth"
model.eval()  # Set model to evaluation mode

# ✅ Dummy test data (Replace with actual test dataset)
actuals = np.array([[120, 450], [130, 500]])  # Example true values (Height, Weight)
predictions = np.array([[118, 440], [135, 490]])  # Example predicted values

# ✅ Compute Evaluation Metrics
mae = mean_absolute_error(actuals, predictions)
rmse = np.sqrt(mean_squared_error(actuals, predictions))
r2 = r2_score(actuals, predictions)

print(f"📊 Evaluation Results:\nMAE: {mae:.2f}\nRMSE: {rmse:.2f}\nR²: {r2:.2f}")
