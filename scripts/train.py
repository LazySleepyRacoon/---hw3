import torch
from torch.utils.data import DataLoader
from datasets.mri_dataset import MRIDataset
from models.unet import UNet

device = "cuda" if torch.cuda.is_available() else "cpu"

train_set = MRIDataset("data/train")
val_set = MRIDataset("data/val")

train_loader = DataLoader(train_set, batch_size=4, shuffle=True)
val_loader = DataLoader(val_set, batch_size=1)

model = UNet().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = torch.nn.MSELoss()

for epoch in range(20):
    model.train()
    total_loss = 0
    for x, y, _ in train_loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()

    print(f"Epoch {epoch}: loss = {total_loss / len(train_loader):.4f}")

torch.save(model.state_dict(), "unet_baseline.pth")
