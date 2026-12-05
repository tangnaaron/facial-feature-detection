import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt

# Load and preprocess data
def load_landmarks(pts_path):

    with open(pts_path, "r") as f:
        lines = f.readlines()

    # Extract the 68 coordinate pairs between braces
    # The .pts files list lines before and after the coordinates and wraps the whole thing around { }, 
    # so we need to find the lines with "{" and "}" to extract the coordinates 
    start = next(index for index, line in enumerate(lines) if line.strip() == "{") + 1
    end = next(index for index, line in enumerate(lines) if line.strip() == "}")

    points = []

    for line in lines[start:end]:
        x, y = map(float, line.split())
        points.append([x, y])

    points = np.array(points, dtype=np.float32)

     # Identify self-occluded landmarks
    self_occluded = np.all(points == -1, axis=1) # self-occluded means the facial landmark is blocked by another facial landmark
                                                 # they are labelled as [-1, -1] in the .pts files

    points[~self_occluded] = np.abs(points[~self_occluded]) # takes positive values of coordinates that are not self-occluded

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

        # Grabs image path corresponding to the .pts file. 
        # The image has the same filename as the .pts file, but with a .jpg extension
        image_path = os.path.splitext(pts_path)[0] + ".jpg"

        # Load image
        image = Image.open(image_path).convert("RGB") # convert to RGB to ensure the image has 3 channels

        original_width, original_height = image.size

        # Load landmark coordinates
        points = load_landmarks(pts_path)

        # Resize image
        image = image.resize(
            (self.image_size, self.image_size) # converts image to 96x96 pixels
        )

        # Convert image to tensor: [3, 96, 96]
        image = np.array(image, dtype=np.float32) / 255.0 # normalize pixel values to [0, 1] since the original pixel values are in [0, 255]
        image = torch.from_numpy(image).permute(2, 0, 1) # converts the image from [H, W, C] to [C, H, W] format

        # Normalize coordinates to [0, 1]
        points[:, 0] /= (original_width - 1) 
        points[:, 1] /= (original_height - 1)

        # Convert labels to tensors
        points = torch.tensor(points, dtype=torch.float32)

        return image, points

class BaselineCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1), # input is [3, 96, 96], output is [8, 96, 96]
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # input is [8, 96, 96], output is [8, 48, 48]

            nn.Conv2d(8, 16, kernel_size=3, padding=1), # input is [8, 48, 48], output is [16, 48, 48], confirm the size of the kernel 
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # input is [16, 48, 48], output is [16, 24, 24]

            nn.Conv2d(16, 24, kernel_size=3, padding=1), # input is [16, 24, 24], output is [24, 24, 24]
            nn.ReLU(),
            nn.MaxPool2d(2, 2) # input is [24, 24, 24], output is [24, 12, 12]
        )

        self.predictor = nn.Sequential(
            nn.Flatten(), # input is [24, 12, 12], output is [24 * 12 * 12], makes the output a 1D tensor
            nn.Linear(24 * 12 * 12, 32), # input is [24 * 12 * 12], output is [32]
            nn.ReLU(),
            nn.Linear(32, 136), # input is [32], output is [136] since we have 68 landmarks and each landmark has 2 coordinates (x, y)
            nn.Sigmoid()
        )
    def forward(self, x):
        x = self.features(x)
        x = self.predictor(x)
        return x.reshape(-1, 68, 2) # turns the output ([136]) into a tensor of shape [batch_size, 68, 2] where 68 is the number of landmarks and 2 is for (x, y) coordinates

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

    plt.savefig(f"model_results/facial_landmarks_epoch_{epoch}.png", bbox_inches="tight", dpi=300)

def plot_losses(train_losses, val_losses, file):

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 6))

    # Plot training loss
    plt.plot(
        epochs,
        train_losses,
        label="Training Loss",
        marker="o"
    )

    # Plot validation loss
    plt.plot(
        epochs,
        val_losses,
        label="Validation Loss",
        marker="o"
    )

    # Graph formatting
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training vs. Validation Loss")

    plt.legend()
    plt.grid(True)

    plt.xticks(epochs)

    plt.savefig(file, bbox_inches="tight", dpi=300)

if __name__ == "__main__":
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

    print(f"Training samples: {len(train_subset)}")
    print(f"Validation samples: {len(val_subset)}")

    images, points = next(iter(train_loader))

    model = BaselineCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss(reduction ="none") # will handle the reduction manually to account for self-occluded landmarks

    # Select one validation image
    sample_image, sample_points = val_subset[4]
    sample_image = sample_image.unsqueeze(0)

    training_losses = []
    validation_losses = []

    # Number of training epochs
    epochs = 20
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
                "best_facial_landmark_model.pth"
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
    plot_losses(training_losses, validation_losses, "model_results/losses.png")
