"""Two resolution vector quantization for grayscale 64 x 64 images."""

import argparse
import json

import torch
from torch import nn
from torch.nn import functional as F


class VectorQuantizerEMA(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost, decay=0.95):
        super().__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = commitment_cost
        self.decay = decay
        embeddings = torch.empty(num_embeddings, embedding_dim)
        nn.init.uniform_(embeddings, -1.0 / num_embeddings, 1.0 / num_embeddings)
        self.register_buffer("embeddings", embeddings)
        self.register_buffer("ema_cluster_size", torch.ones(num_embeddings))
        self.register_buffer("ema_w", embeddings.clone())

    def forward(self, inputs):
        B, D, H, W = inputs.shape
        z = inputs.permute(0, 2, 3, 1).contiguous()
        z_flat = z.view(-1, D)
        z_sq = (z_flat**2).sum(dim=1, keepdim=True)
        e_sq = (self.embeddings**2).sum(dim=1, keepdim=True)
        distances = z_sq + e_sq.t() - 2.0 * (z_flat @ self.embeddings.t())
        indices = distances.argmin(dim=1)
        encodings = F.one_hot(indices, self.K).float()
        quantized = encodings @ self.embeddings
        quantized = quantized.view(B, H, W, D)
        if self.training:
            with torch.no_grad():
                n_k = encodings.sum(dim=0)
                self.ema_cluster_size.mul_(self.decay).add_(n_k, alpha=1.0 - self.decay)
                dw = encodings.t() @ z_flat
                self.ema_w.mul_(self.decay).add_(dw, alpha=1.0 - self.decay)
                self.embeddings.copy_(
                    self.ema_w / (self.ema_cluster_size.unsqueeze(1) + 1e-05)
                )
        loss = self.beta * F.mse_loss(quantized.detach(), z)
        quantized_st = z + (quantized - z).detach()
        quantized_st = quantized_st.permute(0, 3, 1, 2).contiguous()
        avg_probs = encodings.mean(dim=0)
        perplexity = torch.exp(-(avg_probs * torch.log(avg_probs + 1e-10)).sum())
        return (loss, quantized_st, perplexity)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.transform = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(width, width // 4, 3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(width // 4, width, 1, bias=False),
        )

    def forward(self, x):
        return x + self.transform(x)


def stack(width):
    return nn.Sequential(Residual(width), Residual(width), nn.ReLU())


class Hierarchy(nn.Module):
    def __init__(self, width=128, dim=64, size=128):
        super().__init__()
        self.bottom = nn.Sequential(
            nn.Conv2d(1, width // 2, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(width // 2, width, 4, 2, 1),
            stack(width),
        )
        self.top = nn.Sequential(nn.Conv2d(width, width, 4, 2, 1), stack(width))
        self.project = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width, dim, 1, bias=False), nn.LayerNorm([dim, s, s])
                )
                for s in (8, 16)
            ]
        )
        self.books = nn.ModuleList(
            [VectorQuantizerEMA(size, dim, 0.25) for _ in range(2)]
        )
        self.up = nn.ConvTranspose2d(dim, dim, 4, 2, 1)
        self.decoder = nn.Sequential(
            nn.Conv2d(dim * 2, width, 1),
            stack(width),
            nn.ConvTranspose2d(width, width // 2, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(width // 2, 1, 4, 2, 1),
        )

    def encode(self, x):
        low = self.bottom(x)
        return self.project[0](self.top(low)), self.project[1](low)

    @torch.no_grad()
    def initialize_books(self, x):
        if not self.training:
            raise ValueError("Initialization requires training images")
        for z, book in zip(self.encode(x), self.books, strict=True):
            pool = z.movedim(1, -1).reshape(-1, book.D)
            if len(pool) < book.K:
                raise ValueError("Insufficient initial vectors")
            book.embeddings.copy_(pool[torch.randperm(len(pool))[: book.K]])
            book.ema_w.copy_(book.embeddings)
            book.ema_cluster_size.fill_(1)

    def forward(self, x):
        top, bottom = self.encode(x)
        lt, qt, pt = self.books[0](top)
        lb, qb, pb = self.books[1](bottom)
        reconstruction = self.decoder(torch.cat([self.up(qt), qb], dim=1))
        return lt + lb, reconstruction, pt, pb


def run(root, epochs, limit, download):
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    torch.manual_seed(42)
    if epochs < 1 or limit < 0:
        raise ValueError("Check epochs and batch cap")
    process = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    def batches(background):
        from pathlib import Path
        from zipfile import ZipFile

        from PIL import Image
        from torchvision.datasets.utils import check_integrity, download_url

        name = "images_background" if background else "images_evaluation"
        file = Path(root) / "omniglot-py" / (name + ".zip")
        checksum = datasets.Omniglot.zips_md5[name]
        if download:
            download_url(
                datasets.Omniglot.download_url_prefix + "/" + file.name,
                str(file.parent),
                md5=checksum,
            )
        if not check_integrity(str(file), checksum):
            raise ValueError("Missing or invalid Omniglot archive")
        with ZipFile(file) as archive:
            names = sorted(
                k
                for k in archive.namelist()
                if k.startswith(name + "/") and k.endswith(".png")
            )

            class Images:
                def __len__(self):
                    return len(names)

                def __getitem__(self, index):
                    with (
                        archive.open(names[index]) as stream,
                        Image.open(stream) as img,
                    ):
                        return process(img.convert("L"))

            loader = DataLoader(Images(), batch_size=32, shuffle=background)
            for i, images in enumerate(loader):
                if limit and i >= limit:
                    break
                yield images

    model = Hierarchy()
    opt = torch.optim.Adam(model.parameters(), lr=0.0003)
    for epoch in range(epochs):
        for i, x in enumerate(batches(True)):
            if epoch == i == 0:
                model.initialize_books(x)
            opt.zero_grad()
            cost, recon, _, _ = model(x)
            loss = cost + F.mse_loss(recon, x)
            if not torch.isfinite(loss):
                raise ValueError("Unstable training")
            loss.backward()
            opt.step()
    model.eval()
    error = top = bottom = 0.0
    n = 0
    with torch.no_grad():
        for x in batches(False):
            _, recon, pt, pb = model(x)
            error += len(x) * F.mse_loss(recon, x).item()
            top += len(x) * pt.item()
            bottom += len(x) * pb.item()
            n += len(x)
    return {
        "epochs": epochs,
        "batch_cap": limit,
        "evaluation_images": n,
        "reconstruction_mse": error / n,
        "mean_batch_perplexity_top": top / n,
        "mean_batch_perplexity_bottom": bottom / n,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument(
        "--limit", type=int, default=2, help="batches per split, 0 for the full splits"
    )
    p.add_argument("--download", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
