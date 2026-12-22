# Hierarchical vector quantization on Omniglot

How well can two discrete grids reconstruct handwritten characters from unseen alphabets? A one-epoch CPU run reached **0.00686 pixel MSE** on 13,180 evaluation images, with intensities mapped to [−1, 1].

Based on a coursework exercise.

**My contribution.** I implemented vector quantization using exponential moving averages, a two-level autoencoder and codebook diagnostics. This revision retains my quantizer calculations and rebuilds the surrounding network, input pipeline and evaluation loop without the original scaffolding.

## Architecture

The encoder maps a 64 × 64 grayscale input to 16 × 16 and 8 × 8 feature grids. Each level assigns vectors to its own set of 128 embeddings of dimension 64. A straight-through estimator passes the reconstruction gradient to the encoder. The embeddings update from training assignments with decay 0.95. The decoder combines the upsampled top codes with the bottom codes.

Initialize the codebooks from the first training batch. Minimize reconstruction MSE plus the two commitment losses using Adam at 0.0003. At evaluation, freeze both codebooks, disable gradients and aggregate errors by image count.

## Run locally

Tested with Python 3.11. Create a fresh environment from this directory.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python model.py --download
python model.py --epochs 1 --limit 0
```

The first command fetches the [Omniglot archives](https://github.com/brendenlake/omniglot) and checks two batches per split. The second uses the complete files from the same cache. Set `--root` to change the cache location. Archives are checked against torchvision's published checksums. The upstream repository lists MIT. No images or trained weights are included.

## Interpretation

Training used 19,280 background images. Evaluation used the separate official split. Mean batch perplexities were 5.23 for the top book and 8.77 for the bottom book, weighted by batch size. These are low relative to 128 possible codes. They motivate checking code usage and collapse over a longer run. A mean of batch perplexities differs from corpus-level perplexity.

Reconstruction conditions on the target image and measures fidelity. Independent image synthesis would require a prior over the codes. The earlier training-reconstruction FID is excluded. The reported run has one seed and one epoch.
