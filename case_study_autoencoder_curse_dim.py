import os
import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class Config:
    seed: int = 42
    n_samples: int = 1400
    dims: tuple = (20, 100, 600)
    batch_size: int = 128
    baseline_epochs: int = 24
    ae_epochs: int = 28
    latent_epochs: int = 20
    lr: float = 1e-3
    noise_std: float = 0.2
    mask_ratio: float = 0.1
    eval_noise_std: float = 0.55
    eval_mask_ratio: float = 0.35
    latent_min_dim: int = 16
    latent_max_dim: int = 48
    latent_divisor: int = 10
    out_dir: str = "results"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_data(n_samples: int, n_features: int, seed: int):
    informative = min(10, max(4, n_features // 4))
    redundant = min(8, max(2, n_features // 6))
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=informative,
        n_redundant=redundant,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        class_sep=1.2,
        flip_y=0.03,
        random_state=seed,
    )
    # Mild non-linearity to make the task realistic.
    X = X + 0.25 * np.sin(X)
    return X.astype(np.float32), y.astype(np.int64)


class BaselineMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


class DenoisingAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon

    def encode(self, x):
        return self.encoder(x)


class DenoisedFeatureClassifier(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)


def corrupt_inputs(x: torch.Tensor, noise_std: float, mask_ratio: float):
    noisy = x + torch.randn_like(x) * noise_std
    mask = (torch.rand_like(noisy) > mask_ratio).float()
    return noisy * mask


def train_classifier(model, train_loader, epochs, lr, device):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
    return model


def train_autoencoder(model, train_loader, epochs, lr, device, noise_std, mask_ratio):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for xb, _ in train_loader:
            xb = xb.to(device)
            x_corrupt = corrupt_inputs(xb, noise_std=noise_std, mask_ratio=mask_ratio)
            optimizer.zero_grad()
            recon = model(x_corrupt)
            loss = criterion(recon, xb)
            loss.backward()
            optimizer.step()
    return model


def eval_classifier(model, x_test, y_test, device):
    model.eval()
    with torch.no_grad():
        logits = model(x_test.to(device)).cpu()
    preds = logits.argmax(dim=1).numpy()
    acc = accuracy_score(y_test.numpy(), preds)
    cm = confusion_matrix(y_test.numpy(), preds)
    return acc, cm


def make_corrupted_copy(x: torch.Tensor, noise_std: float, mask_ratio: float, seed: int):
    generator = torch.Generator(device=x.device)
    generator.manual_seed(seed)
    noisy = x + torch.randn(x.shape, generator=generator, device=x.device) * noise_std
    mask = (torch.rand(x.shape, generator=generator, device=x.device) > mask_ratio).float()
    return noisy * mask


def make_loader(x, y, batch_size):
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def run_case_study(cfg: Config):
    set_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    rows = []
    last_dim = cfg.dims[-1]
    cm_baseline_last, cm_ae_last = None, None

    for dim in cfg.dims:
        X, y = build_data(cfg.n_samples, dim, seed=cfg.seed + dim)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=cfg.seed, stratify=y
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

        x_train_t = torch.tensor(X_train)
        y_train_t = torch.tensor(y_train)
        x_test_t = torch.tensor(X_test)
        y_test_t = torch.tensor(y_test)

        train_loader = make_loader(x_train_t, y_train_t, cfg.batch_size)

        baseline = BaselineMLP(input_dim=dim)
        baseline = train_classifier(
            baseline, train_loader, cfg.baseline_epochs, cfg.lr, device
        )
        base_clean_acc, _ = eval_classifier(baseline, x_test_t, y_test_t, device)

        latent_dim = min(cfg.latent_max_dim, max(cfg.latent_min_dim, dim // cfg.latent_divisor))
        ae = DenoisingAutoencoder(input_dim=dim, latent_dim=latent_dim)
        ae = train_autoencoder(
            ae,
            train_loader,
            cfg.ae_epochs,
            cfg.lr,
            device,
            cfg.noise_std,
            cfg.mask_ratio,
        )

        with torch.no_grad():
            x_train_noisy = make_corrupted_copy(
                x_train_t.to(device), cfg.noise_std, cfg.mask_ratio, seed=cfg.seed + dim
            )
            recon_train_clean = ae(x_train_t.to(device)).cpu()
            recon_train_noisy = ae(x_train_noisy).cpu()
            x_train_denoised = torch.cat([recon_train_clean, recon_train_noisy], dim=0)
            y_train_denoised = torch.cat([y_train_t, y_train_t], dim=0)

            recon_test_clean = ae(x_test_t.to(device)).cpu()

        latent_loader = make_loader(x_train_denoised, y_train_denoised, cfg.batch_size)
        latent_clf = DenoisedFeatureClassifier(input_dim=dim)
        latent_clf = train_classifier(
            latent_clf, latent_loader, cfg.latent_epochs, cfg.lr, device
        )
        ae_clean_acc, _ = eval_classifier(latent_clf, recon_test_clean, y_test_t, device)

        x_test_noisy = make_corrupted_copy(
            x_test_t.to(device),
            cfg.eval_noise_std,
            cfg.eval_mask_ratio,
            seed=cfg.seed + dim + 999,
        ).cpu()
        base_noisy_acc, base_cm = eval_classifier(
            baseline, x_test_noisy, y_test_t, device
        )

        with torch.no_grad():
            recon_test_noisy = ae(x_test_noisy.to(device)).cpu()
        ae_noisy_acc, ae_cm = eval_classifier(
            latent_clf, recon_test_noisy, y_test_t, device
        )

        rows.append(
            {
                "dimension": dim,
                "baseline_clean_accuracy": round(base_clean_acc, 4),
                "dae_clean_accuracy": round(ae_clean_acc, 4),
                "baseline_corrupted_accuracy": round(base_noisy_acc, 4),
                "dae_corrupted_accuracy": round(ae_noisy_acc, 4),
                "corrupted_improvement": round(ae_noisy_acc - base_noisy_acc, 4),
            }
        )
        print(
            f"dim={dim:>4d} | clean: baseline={base_clean_acc:.4f}, dae={ae_clean_acc:.4f} | "
            f"corrupted: baseline={base_noisy_acc:.4f}, dae={ae_noisy_acc:.4f}, "
            f"delta={ae_noisy_acc - base_noisy_acc:+.4f}"
        )

        if dim == last_dim:
            cm_baseline_last = base_cm
            cm_ae_last = ae_cm

    results_df = pd.DataFrame(rows)
    csv_path = os.path.join(cfg.out_dir, "metrics.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # Plot 1: Corrupted-test accuracy vs Dimension
    plt.figure(figsize=(8, 5))
    plt.plot(
        results_df["dimension"],
        results_df["baseline_corrupted_accuracy"],
        marker="o",
        linewidth=2,
        label="Baseline MLP (corrupted test)",
    )
    plt.plot(
        results_df["dimension"],
        results_df["dae_corrupted_accuracy"],
        marker="s",
        linewidth=2,
        label="Denoising AE + Latent Classifier (corrupted test)",
    )
    plt.xlabel("Input Dimension")
    plt.ylabel("Test Accuracy")
    plt.title("Robustness Under Corrupted Inputs")
    plt.ylim(0.4, 1.0)
    plt.grid(alpha=0.3)
    plt.legend()
    plot1_path = os.path.join(cfg.out_dir, "accuracy_vs_dimension.png")
    plt.tight_layout()
    plt.savefig(plot1_path, dpi=180)
    plt.close()
    print(f"Saved: {plot1_path}")

    # Plot 2: Confusion matrices for highest dimension
    if cm_baseline_last is not None and cm_ae_last is not None:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, cm, title in [
            (axes[0], cm_baseline_last, f"Baseline MLP, Corrupted (d={last_dim})"),
            (axes[1], cm_ae_last, f"DAE+Latent, Corrupted (d={last_dim})"),
        ]:
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title(title)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75)
        plot2_path = os.path.join(cfg.out_dir, "confusion_matrix_high_dim.png")
        plt.savefig(plot2_path, dpi=180)
        plt.close()
        print(f"Saved: {plot2_path}")

    print("\nSummary:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    run_case_study(Config())
