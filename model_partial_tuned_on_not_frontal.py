import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
from model_trained_on_frontal import BaselineCNN, MERLRAVDataset, plot_losses

def visualize_landmarks(image, actual_points, predicted_points, epoch):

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

    plt.title(f"Facial Landmarks - Epoch {epoch}")
    plt.legend()
    plt.axis("off")

    plt.savefig(f"model_results_partial_tuned/facial_landmarks_epoch_{epoch}.png", bbox_inches="tight", dpi=300)

# Load and preprocess data (right view images)
project_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(
    project_dir, "dataset extraction", "merl_rav_organized", "right"
)

train_dataset = MERLRAVDataset(
    os.path.join(dataset_dir, "trainset")
)

# Split the original training dataset
train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size

train_subset, val_subset = random_split(
    train_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_subset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_subset,
    batch_size=16,
    shuffle=False
)

print(f"Training samples: {len(train_subset)}")
print(f"Validation samples: {len(val_subset)}")

images, points = next(iter(train_loader))


model = BaselineCNN()

model.load_state_dict(
    torch.load(
        "best_facial_landmark_model.pth",
        weights_only=True
    )
)

# Freeze first 2 convolutional blocks 
for param in model.features[0:6].parameters():
    param.requires_grad = False

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0001
)

criterion = nn.MSELoss(reduction ="none")

# Select one validation image
sample_image, sample_points = val_subset[4]
sample_image = sample_image.unsqueeze(0)

training_losses = []
validation_losses = []

# Number of training epochs
epochs = 30
best_val_loss = float("inf")

for epoch in range(epochs):
    
    # Training
    model.train()

    train_loss = 0

    for images, points in train_loader:

        # Forward pass
        predictions = model(images)

        # Identify valid coordinates
        valid = (points >= 0).all(dim=2)

        # Calculate squared errors
        errors = criterion(predictions, points)

        # Exclude self-occluded landmarks
        errors = errors * valid.unsqueeze(-1) # unsqueeze to match the shape of errors tensor

        loss = errors.sum() / (valid.sum() * 2).clamp(min=1) # clamping to avoid division by zero in case all landmarks are self-occluded

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)
    training_losses.append(train_loss)

    
    # Validation
    model.eval()

    val_loss = 0

    with torch.no_grad():

        for images, points in val_loader:

            predictions = model(images)

            valid = (points >= 0).all(dim=2)

            errors = criterion(predictions, points)

            errors = errors * valid.unsqueeze(-1)

            loss = errors.sum() / (valid.sum() * 2).clamp(min=1)

            val_loss += loss.item()

    val_loss /= len(val_loader)
    validation_losses.append(val_loss)

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "best_facial_landmark_model_partial_tuned.pth"
        )

        print("Best model saved!")

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Training Loss: {train_loss:.5f} "
        f"Validation Loss: {val_loss:.5f}"
    )

    # Visualize predictions
    if (epoch + 1) % 5 == 0:
        with torch.no_grad():

            prediction = model(sample_image)

            visualize_landmarks(
                sample_image[0],
                sample_points,
                prediction[0],
                epoch + 1
            )

# Plot training and validation losses
plot_losses(training_losses, validation_losses, "model_results_partial_tuned/partial_tuned_losses.png")