"""Pose latents with one interface: fit(Y) on (N, 20) angles in degrees, encode(Y) -> Z (N, k), decode(Z) -> Y.

encode is the compressor (20 angles -> k numbers) and decode the decompressor (k numbers -> 20 angles). Both are
fitted on poses only, without EMG. Adding a method = adding a class with these three methods (and `linear`) to
`METHODS`.
"""

import numpy as np
import torch
from sklearn.decomposition import MiniBatchSparsePCA
from torch import nn


class PCALatent:
    """Top-k principal components. Exact linear encoder/decoder (decode(encode(y)) = projection)."""

    name = "PCA"
    linear = True      # encode/decode are linear maps (+ offset)

    def __init__(self, k, seed=0):
        self.k = k

    def fit(self, Y):
        self.mean = Y.mean(0)
        Yc = Y - self.mean
        ev, U = np.linalg.eigh(Yc.T @ Yc / len(Yc))
        self.W = np.ascontiguousarray(U[:, ::-1][:, :self.k])   # (20, k), orthonormal columns
        return self

    def encode(self, Y):
        return (Y - self.mean) @ self.W

    def decode(self, Z):
        return Z @ self.W.T + self.mean


class RandomLatent(PCALatent):
    """Control: a random k-dimensional subspace. A method that does not clearly beat it adds nothing."""

    name = "random (control)"

    def __init__(self, k, seed=0):
        self.k, self.rng = k, np.random.default_rng(seed)

    def fit(self, Y):
        self.mean = Y.mean(0)
        self.W = np.linalg.qr(self.rng.normal(size=(Y.shape[1], self.k)))[0]
        return self


class SparsePCALatent:
    """Sparse PCA: each component uses few joints (readable 'per finger'); pays some reconstruction."""

    name = "sparse PCA"
    linear = True      # encode/decode are linear maps (+ offset)

    def __init__(self, k, seed=0, alpha=1.0, max_fit_frames=50_000):
        self.k, self.seed, self.alpha, self.max_fit_frames = k, seed, alpha, max_fit_frames

    def fit(self, Y):
        rng = np.random.default_rng(self.seed)
        sub = Y[rng.choice(len(Y), min(len(Y), self.max_fit_frames), replace=False)]
        self.mean, self.scale = sub.mean(0), sub.std(0) + 1e-6
        self.model = MiniBatchSparsePCA(self.k, alpha=self.alpha, batch_size=256, max_iter=50,
                                        random_state=self.seed).fit((sub - self.mean) / self.scale)
        C = self.model.components_                # (k, 20), not orthogonal
        self.enc = np.linalg.pinv(C)              # least-squares coordinates in the sparse basis
        self.C = C
        return self

    def encode(self, Y):
        return ((Y - self.mean) / self.scale) @ self.enc

    def decode(self, Z):
        return (Z @ self.C) * self.scale + self.mean


class AELatent:
    """Small MLP autoencoder (20 -> 128 -> 64 -> k -> 64 -> 128 -> 20) on standardised angles."""

    name = "autoencoder"
    linear = False     # nonlinear: the EMG decoder must regress onto encode(y) explicitly

    def __init__(self, k, seed=0, epochs=15, batch=1024, max_fit_frames=400_000, device=None):
        self.k, self.seed, self.epochs, self.batch, self.max_fit_frames = k, seed, epochs, batch, max_fit_frames
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _build(self, d):
        self.encoder = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(),
                                     nn.Linear(64, self.k)).to(self.device)
        self.decoder = nn.Sequential(nn.Linear(self.k, 64), nn.GELU(), nn.Linear(64, 128), nn.GELU(),
                                     nn.Linear(128, d)).to(self.device)

    def _loss(self, x):
        return ((self.decoder(self.encoder(x)) - x) ** 2).mean()

    def _code(self, x):
        return self.encoder(x)

    def fit(self, Y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        sub = Y[rng.choice(len(Y), min(len(Y), self.max_fit_frames), replace=False)]
        self.mean, self.scale = sub.mean(0), sub.std(0) + 1e-6
        self._build(Y.shape[1])
        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-5)
        X = torch.tensor((sub - self.mean) / self.scale, dtype=torch.float32, device=self.device)
        n_steps = self.epochs * max(1, len(X) // self.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=n_steps)
        for _ in range(n_steps):
            loss = self._loss(X[torch.randint(len(X), (self.batch,), device=self.device)])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        self.encoder.eval()
        self.decoder.eval()
        return self

    @torch.no_grad()
    def encode(self, Y):
        x = torch.tensor((Y - self.mean) / self.scale, dtype=torch.float32, device=self.device)
        return torch.cat([self._code(c) for c in x.split(65536)]).cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def decode(self, Z):
        z = torch.tensor(Z, dtype=torch.float32, device=self.device)
        out = torch.cat([self.decoder(c) for c in z.split(65536)]).cpu().numpy()
        return out * self.scale + self.mean


class VAELatent(AELatent):
    """Variational autoencoder, same layers as AELatent. The encoder gives a mean mu and a log-variance per latent
    dimension; training samples z = mu + sigma * eps and minimises

        sum_d (x_d - x_hat_d)^2  +  beta * KL( N(mu, sigma^2) || N(0, I) )

    (per frame, standardised angles). The KL term pulls the codes towards a smooth, round cloud and switches off
    dimensions that do not pay for themselves. beta = 1 is the textbook ELBO with unit decoder variance; smaller
    beta keeps more detail. As a bottleneck we use the mean: encode(y) = mu(y).
    """

    name = "VAE"

    def __init__(self, k, seed=0, beta=0.1, **kw):
        super().__init__(k, seed=seed, **kw)
        self.beta = beta

    def _build(self, d):
        super()._build(d)
        self.encoder[-1] = nn.Linear(64, 2 * self.k).to(self.device)   # mu and log sigma^2

    def _loss(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        recon = ((self.decoder(z) - x) ** 2).sum(1)
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1)
        return (recon + self.beta * kl).mean()

    def _code(self, x):
        return self.encoder(x).chunk(2, dim=1)[0]


class FSQLatent(AELatent):
    """Finite scalar quantisation (Mentzer et al. 2023), a discrete latent: same layers as AELatent, but each of the
    k code dimensions is squashed and rounded to one of `levels` values,

        z = round(tanh(e(x)) * (levels - 1) / 2)   in {-(levels-1)/2, ..., (levels-1)/2}^k,

    so every pose maps to one of levels**k codes: a vocabulary of postures, like a VQ-VAE but without a learned
    codebook (no unused codes). Training passes gradients through the rounding unchanged (straight-through).
    decode() snaps its input to the grid first, so a continuous prediction of z (e.g. from an EMG decoder) is
    read as the nearest code.
    """

    name = "FSQ (discrete)"

    def __init__(self, k, seed=0, levels=5, **kw):
        if levels % 2 == 0:
            raise ValueError("use an odd number of levels (symmetric grid around 0)")
        super().__init__(k, seed=seed, **kw)
        self.levels = levels
        self.half = (levels - 1) / 2

    def _quantise(self, h):
        b = torch.tanh(h) * self.half
        return b + (torch.round(b) - b).detach()     # forward: round; backward: identity

    def _loss(self, x):
        return ((self.decoder(self._quantise(self.encoder(x))) - x) ** 2).mean()

    def _code(self, x):
        return self._quantise(self.encoder(x))

    def decode(self, Z):
        return super().decode(np.clip(np.round(Z), -self.half, self.half))


METHODS = {"PCA": PCALatent, "sparse PCA": SparsePCALatent, "autoencoder": AELatent, "VAE": VAELatent,
           "FSQ (discrete)": FSQLatent, "random (control)": RandomLatent}
