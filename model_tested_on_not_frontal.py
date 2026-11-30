import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
from model_trained_on_frontal import BaselineCNN, MERLRAVDataset, visualize_landmarks

# Load and preprocess data (right view images)
project_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(
    project_dir, "dataset extraction", "merl_rav_organized", "right"
)

train_dataset = MERLRAVDataset(
    os.path.join(dataset_dir, "trainset")
)

# Using subset of training dataset as a test
test_size = int(0.2 * len(train_dataset))

_, test = random_split(
    train_dataset,
    [len(train_dataset) - test_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

test_loader = DataLoader(
    test,
    batch_size=16,
    shuffle=True
)

print(f"Test samples: {len(test)}")

images, points = next(iter(test))

# Initialize the same model architecture
model = BaselineCNN()

# Load previously trained weights
model.load_state_dict(
    torch.load(
        "best_facial_landmark_model.pth",
        weights_only=True
    )
)

# Evaluation 
criterion = nn.MSELoss(reduction="none") 
model.eval()
val_loss = 0

sample_image, sample_points = test[2]
sample_image = sample_image.unsqueeze(0)

with torch.no_grad():

    for images, points in test_loader:

        predictions = model(images)

        valid = (points >= 0).all(dim=2)

        errors = criterion(predictions, points)

        errors = errors * valid.unsqueeze(-1)

        loss = errors.sum() / (valid.sum() * 2).clamp(min=1)

        val_loss += loss.item()

    prediction = model(sample_image)

    visualize_landmarks(
        sample_image[0],
        sample_points,
        prediction[0],
        None
    )


val_loss /= len(test_loader)
print(f"Test Loss: {val_loss:.5f}")