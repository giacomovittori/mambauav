from dataset_utils import create_aligned_datasets, label_to_index_dictionary
import torch

if __name__ == '__main__':
    DATASETS = {
        "spectrogram": "/Users/jackvittori/Desktop/uav-classification/spectrogram_images",
        "scalogram": "/Users/jackvittori/Desktop/uav-classification/scalogram_images"
    }

    spec_ds, scal_ds = create_aligned_datasets(
        spectrogram_root=DATASETS['spectrogram'],
        scalogram_root=DATASETS['scalogram'],
        train_ratio=0.8, val_ratio=0.1, test_ratio=0.1,
        resize=(224, 224), batch_size=64,
        shuffle=True,
        exclude_multiclass=False,
        seed=123,
        verbose=False,
        pytorch=True
    )

    print(type(spec_ds['train']))

    import matplotlib.pyplot as plt

    loader = spec_ds['train']
    print("DataLoader batch_size:", loader.batch_size)
    x, y = next(iter(loader))
    print("min:", x.min().item(), "max:", x.max().item())
    print("x shape:", x.shape, "y:", y, "y shape:", y.shape)

    img = x.permute(1, 2, 0).cpu().numpy() if x.ndim == 3 else x[0].permute(1, 2, 0).cpu().numpy()
    lab = y.item() if y.ndim == 0 else y[0].item()

    plt.imshow(img.astype("uint8"))
    plt.title(f"Label: {lab}")
    plt.axis("off")
    plt.show()

    device = torch.device("mps")
    import torch.nn as nn
    import torch.optim as optim

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    train_loader = spec_ds["train"]
    val_loader = spec_ds["val"]
    test_loader = spec_ds["test"]

    num_classes = len(label_to_index_dictionary(DATASETS["spectrogram"], exclude_multiple=False))
    print("num_classes:", num_classes)


    # Simple model
    class SmallCNN(nn.Module):
        def __init__(self, num_classes: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            return self.net(x)


    model = SmallCNN(num_classes).to(device)

    # loss + optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)


    # accuracy
    @torch.no_grad()
    def accuracy_from_logits(logits, y):
        preds = logits.argmax(dim=-1)
        return (preds == y).float().mean().item()

    #TRAIN LOOP
    from tqdm import tqdm
    def train_one_epoch(model, loader, optimizer, criterion, device):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        steps = 0

        pbar = tqdm(loader, desc="Train", leave=False)

        for x, y in pbar:
            if x.ndim == 3:
                x = x.unsqueeze(0)
            if y.ndim == 0:
                y = y.unsqueeze(0)

            x = x.to(device)
            y = y.to(device)

            x = x / 255.0

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            acc = (logits.argmax(dim=-1) == y).float().mean().item()

            total_loss += loss.item()
            total_acc += acc
            steps += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

        return total_loss / steps, total_acc / steps

    # Evaluation
    @torch.no_grad()
    def evaluate(model, loader, criterion, device, split_name="Val"):
        if loader is None:
            return None, None

        model.eval()
        total_loss = 0.0
        total_acc = 0.0
        steps = 0

        pbar = tqdm(loader, desc=split_name, leave=False)

        for x, y in pbar:
            if x.ndim == 3:
                x = x.unsqueeze(0)
            if y.ndim == 0:
                y = y.unsqueeze(0)

            x = x.to(device)
            y = y.to(device)
            x = x / 255.0

            logits = model(x)
            loss = criterion(logits, y)
            acc = (logits.argmax(dim=-1) == y).float().mean().item()

            total_loss += loss.item()
            total_acc += acc
            steps += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

        return total_loss / steps, total_acc / steps


    # RUN
    epochs = 5
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        va_loss, va_acc = evaluate(
            model, val_loader, criterion, device, split_name="Val"
        )

        if va_loss is None:
            print(f"Train loss {tr_loss:.4f} | Train acc {tr_acc:.4f}")
        else:
            print(
                f"Train loss {tr_loss:.4f} | Train acc {tr_acc:.4f} | "
                f"Val loss {va_loss:.4f} | Val acc {va_acc:.4f}"
            )

    # Test
    te_loss, te_acc = evaluate(
        model, test_loader, criterion, device, split_name="Test"
    )
    print(f"\nTest loss {te_loss:.4f} | Test acc {te_acc:.4f}")