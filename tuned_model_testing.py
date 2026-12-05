import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
from model_trained_on_frontal import BaselineCNN, MERLRAVDataset

def visualize_landmarks(image, actual_points, predicted_points, file_name):

    # Convert image from [C, H, W] to [H, W, C]
    image = image.permute(1, 2, 0).cpu().numpy()

    # Convert tensors to NumPy
    actual_points = actual_points.cpu().numpy()
    predicted_points = predicted_points.cpu().numpy()

    plt.figure(figsize=(8, 8))

    plt.imshow(image)

    # Plot actual landmarks
    plt.scatter(
        actual_points[:, 0] * 95,
        actual_points[:, 1] * 95,
        color="lime",
        label="Actual",
        s=20
    )

    # Plot predicted landmarks
    plt.scatter(
        predicted_points[:, 0] * 95,
        predicted_points[:, 1] * 95,
        color="red",
        label="Predicted",
        s=20
    )

    # Label each landmark with its index
    for i in range(68):
        plt.text(
            actual_points[i, 0] * 95,
            actual_points[i, 1] * 95,
            str(i),
            fontsize=7
        )

    plt.title(f"Facial Landmarks - {file_name}")
    plt.legend()
    plt.axis("off")

    plt.savefig(f"model_comparison/{file_name}.png", bbox_inches="tight", dpi=300)

# Load and preprocess data (right view images)
project_dir = os.path.dirname(os.path.abspath(__file__))

dataset_dir_frontal = os.path.join(
    project_dir, "dataset extraction", "merl_rav_organized", "frontal"
)
dataset_dir_right = os.path.join(
    project_dir, "dataset extraction", "merl_rav_organized", "right"
)

train_dataset_frontal = MERLRAVDataset(
    os.path.join(dataset_dir_frontal, "trainset")
)
train_dataset_right = MERLRAVDataset(
    os.path.join(dataset_dir_right, "trainset")
)

# Using subset of training dataset as a test
test_size = int(0.2 * len(train_dataset_frontal))

_, test_frontal = random_split(
    train_dataset_frontal,
    [len(train_dataset_frontal) - test_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

_, test_right = random_split(
    train_dataset_right,
    [len(train_dataset_right) - test_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

test_loader_frontal = DataLoader(
    test_frontal,
    batch_size=16,
    shuffle=True
)
test_loader_right = DataLoader(
    test_right,
    batch_size=16,
    shuffle=True
)

print(f"Test samples (frontal): {len(test_frontal)}")
print(f"Test samples (right): {len(test_right)}")

# Initialize the same model architecture
model_original = BaselineCNN()
model_tuned = BaselineCNN()
model_partial_tuned = BaselineCNN()

# Load previously trained weights
model_original.load_state_dict(
    torch.load(
        "best_facial_landmark_model.pth",
        weights_only=True
    )
)

model_tuned.load_state_dict(
    torch.load(
        "best_facial_landmark_model_tuned.pth",
        weights_only=True
    )
)
model_partial_tuned.load_state_dict(
    torch.load(
        "best_facial_landmark_model_partial_tuned.pth",
        weights_only=True
    )
)

sample_image_frontal, sample_points_frontal = test_frontal[2]
sample_image_frontal = sample_image_frontal.unsqueeze(0)

sample_image_right, sample_points_right = test_right[2]
sample_image_right = sample_image_right.unsqueeze(0)

# Evaluation (original)
criterion = nn.MSELoss(reduction="none") 
model_original.eval()

original_val_loss_frontal = 0
original_val_loss_right = 0 

with torch.no_grad():

    for images, points in test_loader_frontal:

        predictions = model_original(images)

        valid = (points >= 0).all(dim=2)

        errors = criterion(predictions, points)

        errors = errors * valid.unsqueeze(-1)

        loss = errors.sum() / (valid.sum() * 2).clamp(min=1)

        original_val_loss_frontal += loss.item()

    prediction = model_original(sample_image_frontal)

    visualize_landmarks(
        sample_image_frontal[0],
        sample_points_frontal,
        prediction[0],
        "Orignal Model Tested on Frontal"
    )

    for images, points in test_loader_right:
    
        predictions = model_original(images)

        valid = (points >= 0).all(dim=2)

        errors = criterion(predictions, points)

        errors = errors * valid.unsqueeze(-1)

        loss = errors.sum() / (valid.sum() * 2).clamp(min=1)

        original_val_loss_right += loss.item()

    prediction = model_original(sample_image_right)

    visualize_landmarks(
        sample_image_right[0],
        sample_points_right,
        prediction[0],
        "Orignal Model Tested on Right"
    )

# Evaluation (tuned)
model_tuned.eval()

tuned_val_loss_frontal = 0
tuned_val_loss_right = 0 

with torch.no_grad():

    for images, points in test_loader_frontal:

        predictions = model_tuned(images)

        valid = (points >= 0).all(dim=2)

        errors = criterion(predictions, points)

        errors = errors * valid.unsqueeze(-1)

        loss = errors.sum() / (valid.sum() * 2).clamp(min=1)

        tuned_val_loss_frontal += loss.item()

    prediction = model_tuned(sample_image_frontal)

    visualize_landmarks(
        sample_image_frontal[0],
        sample_points_frontal,
        prediction[0],
        "Tuned Model Tested on Frontal"
    )

    for images, points in test_loader_right:
    
        predictions = model_tuned(images)

        valid = (points >= 0).all(dim=2)

        errors = criterion(predictions, points)

        errors = errors * valid.unsqueeze(-1)

        loss = errors.sum() / (valid.sum() * 2).clamp(min=1)

        tuned_val_loss_right += loss.item()

    prediction = model_tuned(sample_image_right)

    visualize_landmarks(
        sample_image_right[0],
        sample_points_right,
        prediction[0],
        "Tuned Model Tested on Right"
    )

# Evaluation (tuned)
model_partial_tuned.eval()

partial_tuned_val_loss_frontal = 0
partial_tuned_val_loss_right = 0 

with torch.no_grad():

    for images, points in test_loader_frontal:

        predictions = model_partial_tuned(images)

        valid = (points >= 0).all(dim=2)

        errors = criterion(predictions, points)

        errors = errors * valid.unsqueeze(-1)

        loss = errors.sum() / (valid.sum() * 2).clamp(min=1)

        partial_tuned_val_loss_frontal += loss.item()

    prediction = model_partial_tuned(sample_image_frontal)

    visualize_landmarks(
        sample_image_frontal[0],
        sample_points_frontal,
        prediction[0],
        "Partially Tuned Model Tested on Frontal"
    )

    for images, points in test_loader_right:
    
        predictions = model_partial_tuned(images)

        valid = (points >= 0).all(dim=2)

        errors = criterion(predictions, points)

        errors = errors * valid.unsqueeze(-1)

        loss = errors.sum() / (valid.sum() * 2).clamp(min=1)

        partial_tuned_val_loss_right += loss.item()

    prediction = model_partial_tuned(sample_image_right)

    visualize_landmarks(
        sample_image_right[0],
        sample_points_right,
        prediction[0],
        "Partially Tuned Model Tested on Right"
    )


original_val_loss_frontal /= len(test_loader_frontal)
print(f"Original Model Test Loss (Frontal): {original_val_loss_frontal:.5f}")
original_val_loss_right /= len(test_loader_right)
print(f"Original Model Test Loss (Right): {original_val_loss_right:.5f}")

tuned_val_loss_frontal /= len(test_loader_frontal)
print(f"Tuned Model Test Loss (Frontal): {tuned_val_loss_frontal:.5f}")
tuned_val_loss_right /= len(test_loader_right)
print(f"Tuned Model Test Loss (Right): {tuned_val_loss_right:.5f}")

partial_tuned_val_loss_frontal /= len(test_loader_frontal)
print(f"Partially Tuned Model Test Loss (Frontal): {partial_tuned_val_loss_frontal:.5f}")
partial_tuned_val_loss_right /= len(test_loader_right)
print(f"Partially Tuned Model Test Loss (Right): {partial_tuned_val_loss_right:.5f}")