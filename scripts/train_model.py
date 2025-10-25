import os
import torch
from torch import nn, optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from models.cnn_regressor_se import CNNRegressor
from utils.dataset import ImagePoseDataset

def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNRegressor().to(device)

    train_ds = ImagePoseDataset("data/train.csv", "data/frames", transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
        transforms.RandomRotation(5),
        transforms.ToTensor()
    ]))
    val_ds = ImagePoseDataset("data/val.csv", "data/frames")

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=128, num_workers=2)

    criterion1 = nn.MSELoss()
    criterion2 = nn.SmoothL1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3)
    scaler = GradScaler()

    writer = SummaryWriter(log_dir="runs")
    for epoch in range(50):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for imgs, targets in pbar:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            with autocast():
                outputs = model(imgs)
                loss = 0.5 * criterion1(outputs, targets) + 0.5 * criterion2(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                outputs = model(imgs)
                val_loss += criterion1(outputs, targets).item()
        val_loss /= len(val_loader)
        scheduler.step(val_loss)
        writer.add_scalar("Loss/train", total_loss / len(train_loader), epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)

        print(f"Epoch {epoch+1} | Train Loss: {total_loss:.4f} | Val Loss: {val_loss:.4f}")
        torch.save(model.state_dict(), f"models/cnn_regressor_epoch{epoch+1}.pth")

if __name__ == "__main__":
    train_model()
