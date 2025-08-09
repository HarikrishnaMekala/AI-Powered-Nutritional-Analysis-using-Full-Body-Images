import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# Define dataset path
dataset_path = "dataset/"  # Update this with your dataset location
silhouettes_path = os.path.join(dataset_path, "processed_silhouettes")
measurements_path = os.path.join(dataset_path, "measurements.xlsx")

# Load height & weight data
df = pd.read_excel(measurements_path)

# Fix column names
df["filename"] = df["Num"].astype(str) + ".png"  # Use 'Num' as image identifier
df["Height"] = df["Withers height(cm)"]  # Correct height column
df["Weight"] = df["Body weight (kg)"]  # Correct weight column

# Custom Dataset Class
class CattleDataset(Dataset):
    def __init__(self, img_dir, df, transform=None):
        self.img_dir = img_dir
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.iloc[idx]["filename"]
        img_path = os.path.join(self.img_dir, img_name)

        # Load image
        image = Image.open(img_path).convert("L")  # Grayscale

        # Load height & weight
        height = self.df.iloc[idx]["Height"]
        weight = self.df.iloc[idx]["Weight"]

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor([height, weight], dtype=torch.float32)

# Image Transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

# Create Dataset & DataLoader
dataset = CattleDataset(silhouettes_path, df, transform=transform)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

print("✅ Dataset loaded successfully!")
