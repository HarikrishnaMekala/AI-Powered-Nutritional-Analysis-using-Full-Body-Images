import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
import joblib

# ✅ Define your model
class CattleNet(nn.Module):
    def __init__(self):
        super(CattleNet, self).__init__()
        self.model = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.DEFAULT)
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.model.fc = nn.Linear(2048, 2)  # Output: Height, Weight

    def forward(self, x):
        return self.model(x)

# ✅ Dataset class
class CattleDataset(Dataset):
    def __init__(self, img_dir, df, transform=None):
        self.img_dir = img_dir
        self.df = df
        self.transform = transform
        # Verify image files exist
        self.valid_indices = []
        for idx in range(len(df)):
            img_name = df.iloc[idx]["filename"]
            img_path = os.path.join(img_dir, img_name)
            if os.path.exists(img_path):
                self.valid_indices.append(idx)
            else:
                print(f"Warning: Image not found: {img_path}")
        if not self.valid_indices:
            raise ValueError(f"No valid images found in {img_dir}")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        # Use valid_indices to access only valid rows
        df_idx = self.valid_indices[idx]
        img_name = self.df.iloc[df_idx]["filename"]
        img_path = os.path.join(self.img_dir, img_name)
        
        try:
            image = Image.open(img_path).convert("L")
        except FileNotFoundError:
            print(f"Error: File not found during loading: {img_path}")
            return None, None

        if self.transform:
            image = self.transform(image)

        height = self.df.iloc[df_idx]["Height"]
        weight = self.df.iloc[df_idx]["Weight"]

        return image, torch.tensor([height, weight], dtype=torch.float32)

# ✅ Paths
dataset_path = "C:\\Users\\harik\\OneDrive\\Documents\\6th sem project\\dataset\\processed_silhouettes"
excel_path = "C:\\Users\\harik\\OneDrive\\Documents\\6th sem project\\dataset\\measurements.xlsx"

# ✅ Load and normalize the dataset
df = pd.read_excel(excel_path)
df["filename"] = df["Num"].astype(str) + ".png"
df["Height"] = df["Withers height(cm)"]
df["Weight"] = df["Body weight (kg)"]

# ✅ Normalize targets
scaler = StandardScaler()
df[["Height", "Weight"]] = scaler.fit_transform(df[["Height", "Weight"]])
joblib.dump(scaler, "scaler.pkl")  # Save the scaler

# ✅ Data transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ✅ DataLoader with custom collate_fn to skip None values
def collate_fn(batch):
    batch = [b for b in batch if b[0] is not None]  # Filter out None values
    if not batch:
        return None, None
    return torch.utils.data.dataloader.default_collate(batch)

dataset = CattleDataset(dataset_path, df, transform)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

# ✅ Model, Loss, Optimizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CattleNet().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ✅ Training Loop
epochs = 10
print("🟢 Training started...")
for epoch in range(epochs):
    model.train()
    total_loss = 0
    batch_count = 0
    for images, labels in dataloader:
        if images is None:  # Skip empty batches
            continue
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batch_count += 1

    if batch_count > 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/batch_count:.4f}")
    else:
        print(f"Epoch {epoch+1}/{epochs}, No valid batches processed")

# ✅ Save the trained model
torch.save(model.state_dict(), "best_model.pth")
print("✅ Model saved as best_model.pth")
print("✅ Training complete!")