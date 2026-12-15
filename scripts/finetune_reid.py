"""Fine-tune ResNet50 Re-ID backbone on a custom player crop dataset.

Expected dataset directory layout:
    dataset_root/
        player_001/
            crop_01.jpg
            crop_02.jpg
        player_002/
            crop_01.jpg
            ...
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker.detector import select_device
from tracker.reid import IMAGENET_MEAN, IMAGENET_STD, build_resnet50_backbone

logger = logging.getLogger("finetune_reid")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class PlayerReIDDataset(Dataset):
    """Folder-based player Re-ID dataset with sports augmentations."""

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        input_size: Tuple[int, int] = (256, 128),
        augment: bool = True,
    ) -> None:
        self.samples = samples
        self.input_h, self.input_w = int(input_size[0]), int(input_size[1])
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = cv2.imread(str(path))
        if img is None:
            img = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)

        img = cv2.resize(img, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        if self.augment:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
            if random.random() < 0.3:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-12.0, 12.0)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(
                    np.uint8
                )
            if random.random() < 0.25:
                # Random erasing (simulates partial player occlusion)
                eh = random.randint(self.input_h // 8, self.input_h // 3)
                ew = random.randint(self.input_w // 8, self.input_w // 3)
                ey = random.randint(0, self.input_h - eh)
                ex = random.randint(0, self.input_w - ew)
                img[ey : ey + eh, ex : ex + ew] = np.random.randint(
                    0, 255, size=(eh, ew, 3), dtype=np.uint8
                )

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1)).astype(np.float32))
        return tensor, label


class PKSampler(Sampler[List[int]]):
    """Samples P player identities with K images each per mini-batch."""

    def __init__(self, samples: List[Tuple[Path, int]], p: int = 8, k: int = 4) -> None:
        self.p = p
        self.k = k
        self.label_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, (_, lbl) in enumerate(samples):
            self.label_to_indices[lbl].append(idx)
        self.labels = list(self.label_to_indices.keys())

    def __iter__(self):
        rng = random.Random()
        pids = self.labels.copy()
        rng.shuffle(pids)
        batch: List[int] = []
        for pid in pids:
            idxs = self.label_to_indices[pid]
            if len(idxs) >= self.k:
                chosen = rng.sample(idxs, self.k)
            else:
                chosen = rng.choices(idxs, k=self.k)
            batch.extend(chosen)
            if len(batch) == self.p * self.k:
                yield batch
                batch = []
        if batch:
            yield batch

    def __len__(self) -> int:
        return max(1, len(self.labels) // self.p)


def batch_hard_triplet_loss(
    embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.3
) -> torch.Tensor:
    """Compute batch-hard triplet margin loss on L2-normalised embeddings."""
    dist_mat = torch.cdist(embeddings, embeddings, p=2)
    n = labels.size(0)
    mask_pos = labels.unsqueeze(0) == labels.unsqueeze(1)
    mask_neg = ~mask_pos

    # Hardest positive: max distance among same-ID pairs
    pos_dists = dist_mat * mask_pos.float()
    hardest_pos, _ = pos_dists.max(dim=1)

    # Hardest negative: min distance among different-ID pairs
    max_val = dist_mat.max().detach() + 1e4
    neg_dists = dist_mat + mask_pos.float() * max_val
    if torch.all(~mask_neg):
        return torch.tensor(0.0, device=embeddings.device)
    hardest_neg, _ = neg_dists.min(dim=1)

    loss = F.relu(hardest_pos - hardest_neg + margin)
    return loss.mean()


class ReIDTrainModel(nn.Module):
    """ResNet50 backbone + BNNeck + ID classifier head for BoT-style training."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = build_resnet50_backbone(pretrained=pretrained)
        self.bnneck = nn.BatchNorm1d(2048)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(2048, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        bn_feat = self.bnneck(feat)
        logits = self.classifier(bn_feat)
        return F.normalize(feat, p=2, dim=1), logits


def load_split(
    data_dir: Path, val_ratio: float = 0.15, seed: int = 42
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], int]:
    """Scan `<data_dir>/<player_id>/*` and split into train and validation lists."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    rng = random.Random(seed)
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError(f"Need at least 2 player folders in {data_dir}")

    train_samples: List[Tuple[Path, int]] = []
    val_samples: List[Tuple[Path, int]] = []
    for label_id, cls_dir in enumerate(class_dirs):
        imgs = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
        if not imgs:
            continue
        rng.shuffle(imgs)
        n_val = max(1, int(len(imgs) * val_ratio)) if len(imgs) >= 4 else 0
        for p in imgs[:n_val]:
            val_samples.append((p, label_id))
        for p in imgs[n_val:]:
            train_samples.append((p, label_id))

    return train_samples, val_samples, len(class_dirs)


def train(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_samples, val_samples, num_classes = load_split(
        data_dir, val_ratio=args.val_ratio, seed=args.seed
    )
    logger.info(
        "Dataset: %d identities | %d train | %d val",
        num_classes,
        len(train_samples),
        len(val_samples),
    )

    device = select_device(args.device)
    model = ReIDTrainModel(num_classes=num_classes, pretrained=True).to(device)

    train_ds = PlayerReIDDataset(train_samples, augment=True)
    sampler = PKSampler(train_samples, p=min(args.p, num_classes), k=args.k)
    train_loader = DataLoader(
        train_ds, batch_sampler=sampler, num_workers=args.workers, pin_memory=True
    )

    ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            embs, logits = model(imgs)
            loss_id = ce_loss_fn(logits, labels)
            loss_tri = batch_hard_triplet_loss(embs, labels, margin=0.3)
            loss = loss_id + loss_tri
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(1, steps)
        logger.info(
            "Epoch %03d/%03d | loss=%.4f | lr=%.2e",
            epoch,
            args.epochs,
            avg_loss,
            scheduler.get_last_lr()[0],
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model_state_dict": model.backbone.state_dict(),
                    "epoch": epoch,
                    "loss": best_loss,
                    "num_classes": num_classes,
                },
                str(out_path),
            )

    logger.info("Saved best fine-tuned Re-ID backbone to '%s'", out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune ResNet50 Re-ID backbone.")
    parser.add_argument("--data-dir", type=str, required=True, help="Root player crop folder.")
    parser.add_argument("--output", type=str, default="weights/reid_resnet50_sports.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--p", type=int, default=8, help="Identities per batch.")
    parser.add_argument("--k", type=int, default=4, help="Images per identity per batch.")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
