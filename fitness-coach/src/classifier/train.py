import os
import sys
import pickle
import yaml
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from classifier.data.dataset import ActionRiskDataset
from classifier.model.classifier import RiskClassifier, OrdinalFocalLoss


def load_config() -> dict:
    with open("config/model_config.yaml", "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    seed = config["training"]["random_seed"]
    torch.manual_seed(seed)

    with open("data/processed/samples.pkl", "rb") as f:
        samples = pickle.load(f)

    # Subsample for faster CPU training (use ~10k samples)
    import random
    random.seed(seed)
    samples = random.sample(samples, min(10000, len(samples)))

    train_samples, test_samples = train_test_split(
        samples, test_size=config["training"]["test_split"],
        stratify=[s["label"] for s in samples], random_state=seed
    )
    train_samples, val_samples = train_test_split(
        train_samples,
        test_size=config["training"]["validation_split"] / (1 - config["training"]["test_split"]),
        stratify=[s["label"] for s in train_samples], random_state=seed
    )

    train_ds = ActionRiskDataset(train_samples, data_dir="data/exercises")
    val_ds = ActionRiskDataset(val_samples, data_dir="data/exercises")
    test_ds = ActionRiskDataset(test_samples, data_dir="data/exercises")

    train_loader = DataLoader(train_ds, batch_size=config["training"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config["training"]["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config["training"]["batch_size"], shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RiskClassifier(
        user_input_dim=12, action_input_dim=58,
        user_hidden_dims=[64, 128], action_hidden_dims=[128, 128],
        embed_dim=config["model"]["user_embed_dim"],
        num_heads=4,
        fusion_hidden_dim=config["model"]["fusion_hidden_dim"],
        num_classes=config["model"]["num_classes"],
        dropout=config["model"]["dropout"],
    ).to(device)

    criterion = OrdinalFocalLoss(
        gamma=config["training"]["focal_gamma"],
        ordinal_lambda=config["training"]["ordinal_lambda"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["training"]["epochs"],
    )

    best_val_loss = float("inf")
    patience_counter = 0
    patience = config["training"]["early_stopping_patience"]

    for epoch in range(config["training"]["epochs"]):
        model.train()
        train_loss = 0.0
        for uf, af, labels in train_loader:
            uf, af, labels = uf.to(device), af.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(uf, af)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for uf, af, labels in val_loader:
                uf, af, labels = uf.to(device), af.to(device), labels.to(device)
                logits = model(uf, af)
                val_loss += criterion(logits, labels).item()
        val_loss /= len(val_loader)

        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch+1:3d} | train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | lr: {lr:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/classifier_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(torch.load("models/classifier_best.pt"))
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for uf, af, labels in test_loader:
            uf, af = uf.to(device), af.to(device)
            logits = model(uf, af)
            preds = logits.argmax(dim=-1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    from sklearn.metrics import classification_report, confusion_matrix
    print("\nTest Set Results:")
    print(classification_report(all_labels, all_preds, target_names=["SAFE", "CAUTION", "HIGH"]))
    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    example_uf = torch.randn(1, 12).to(device)
    example_af = torch.randn(1, 58).to(device)
    traced = torch.jit.trace(model.cpu(), (example_uf.cpu(), example_af.cpu()))
    traced.save("models/classifier.pt")
    print("TorchScript model saved to models/classifier.pt")


if __name__ == "__main__":
    main()
