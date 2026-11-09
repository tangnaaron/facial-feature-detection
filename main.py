import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split

# Load and preprocess data
def load_landmarks(pts_path):

    with open(pts_path, "r") as f:
        lines = f.readlines()

    # Extract the 68 coordinate pairs between braces
    start = next(index for index, line in enumerate(lines) if line.strip() == "{") + 1
    end = next(index for index, line in enumerate(lines) if line.strip() == "}")

    points = []

    for line in lines[start:end]:
        x, y = map(float, line.split())
        points.append([x, y])

    points = np.array(points, dtype=np.float32)

     # Identify self-occluded landmarks
    self_occluded = np.all(points == -1, axis=1)

    # Restore externally occluded coordinates
    points[~self_occluded] = np.abs(points[~self_occluded])

    return points


class MERLRAVDataset(Dataset):

    def __init__(self, folder, image_size=96):

        self.folder = folder
        self.image_size = image_size

        self.pts_files = sorted(
            glob.glob(os.path.join(folder, "*.pts"))
        )

    def __len__(self):
        return len(self.pts_files)

    def __getitem__(self, idx):

        pts_path = self.pts_files[idx]

        # Corresponding image has the same filename
        image_path = os.path.splitext(pts_path)[0] + ".jpg"

        # Load image
        image = Image.open(image_path).convert("RGB")

        original_width, original_height = image.size

        # Load landmark coordinates
        points = load_landmarks(pts_path)

        # Resize image
        image = image.resize(
            (self.image_size, self.image_size)
        )

        # Convert image to tensor: [3, 96, 96]
        image = np.array(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)

        # Normalize coordinates to [0, 1]
        points[:, 0] /= (original_width - 1)
        points[:, 1] /= (original_height - 1)

        # Convert labels to tensors
        points = torch.tensor(points, dtype=torch.float32)

        return image, points


project_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(
    project_dir, "dataset extraction", "merl_rav_organized", "frontal"
)

train_dataset = MERLRAVDataset(
    os.path.join(dataset_dir, "trainset")
)

test_dataset = MERLRAVDataset(
    os.path.join(dataset_dir, "testset")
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

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)

images, points = next(iter(train_loader))

class BaselineCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 24, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.predictor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(24 * 12 * 12, 32),
            nn.ReLU(),
            nn.Linear(32, 136),
            nn.Sigmoid()
        )
    def forward(self, x):
        x = self.features(x)
        x = self.predictor(x)
        return x.reshape(-1, 68, 2)

model = BaselineCNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

losses = []

# Number of training epochs
epochs = 20

for epoch in range(epochs):

    # -------------------------
    # Training
    # -------------------------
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
        errors = errors * valid.unsqueeze(-1)

        loss = errors.sum() / (valid.sum() * 2).clamp(min=1)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # -------------------------
    # Validation
    # -------------------------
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

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Training Loss: {train_loss:.5f} "
        f"Validation Loss: {val_loss:.5f}"
    )
