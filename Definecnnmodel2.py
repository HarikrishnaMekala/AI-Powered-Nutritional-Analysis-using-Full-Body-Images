import torch
import torch.nn as nn
import torchvision.models as models

# ✅ Automatically use GPU if available, otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Define Model
class CattleNet(nn.Module):
    def __init__(self):
        super(CattleNet, self).__init__()
        self.model = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.DEFAULT)
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # Adjust for grayscale input
        self.model.fc = nn.Linear(2048, 5)  # Output 2 values (Height, Weight)

    def forward(self, x):
        return self.model(x)

# ✅ Initialize Model & Move to CPU if CUDA is unavailable
model = CattleNet().to(device)
print(f"✅ Model loaded on: {device}")
