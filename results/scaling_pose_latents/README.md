# Results of `notebooks/scaling_pose_latents.ipynb`

Colab run of 2026-12-02 (CPU runtime, finished on 2026-12-07). Settings: 30 recordings per user, seed 0. Training sets are nested and hold N = 1…158 users. All numbers are measured on the same 20 held-out test users, as a mean ± SE over those users. CPU overrides: autoencoder/VAE/FSQ fitted on ≤100k frames, conv decoder trained for 1500 steps.

| File | Content |
|---|---|
| `pose_dim_*.csv`, `1_pose_dimensionality.png` | Participation ratio and k for 90 % variance of the joint angles, per user and pooled over N users |
| `recon_scaling.csv`, `2_latent_reconstruction.png` | Pose-only latents (fitted on N users), reconstruction RMSE in degrees on the test users |
| `ridge_decoder_scaling.csv`, `k_min_5pct.csv`, `3_ridge_decoders.png` | Lagged ridge EMG decoder, with and without a k-dim bottleneck (PCA, sparse PCA, AE, VAE, FSQ, random, RRR, PLS), MAE in degrees |
| `conv_decoder_scaling.csv`, `state_recs30_seed0/conv_runs.csv` | Causal conv decoder (0.5 s window): 20 angles, PCA k = 4 and 8, VIB k = 8 with β ∈ {0.01, 0.1, 1}. Also reports the KL in nats per frame |
| `4_summary.png` | All decoders against N |

## Main findings (N = 158 unless stated)

- **Pose structure is low-dimensional and shared.** The pooled participation ratio is about 3.2–3.7, and 90 % of the variance needs k = 9–10. The PCA reconstruction error saturates by N ≈ 8 users: at k = 4 it goes 14.3° (N=1) → 12.8° (N=8) → 12.5° (N=158).
- **PCA is the best pose compressor for k ≥ 4.** At k = 8 the RMSE is 8.9° for PCA, 9.6° for AE and VAE, 10.8° for FSQ, 10.9° for sparse PCA and 17.4° for random. AE beats PCA only at k = 2, by 0.14°.
- **The linear EMG decoder barely beats predicting the mean pose.** It reaches 17.07° against 17.94° for the mean pose, a gain of 0.88°.
  - Because of that, the "within 5 % of full" tolerance (17.92°) is almost met by the mean pose itself, so `k_min_5pct.csv` (k = 2 for every N) is not informative.
  - A better measure is the share of the EMG gain each bottleneck keeps, G_k = (MAE_mean − MAE_k) / (MAE_mean − MAE_full):

    | Bottleneck | k = 2 | k = 4 | k = 6 | k = 8 |
    |---|---|---|---|---|
    | RRR | 84 % | 93 % | 98 % | 100 % |
    | PCA | 78 % | 85 % | 90 % | 96 % |
    | PLS | 35 % | 51 % | 62 % | 72 % |

  - With a linear decoder, the AE/VAE/FSQ bottlenecks are erratic in k.
- **The conv decoder uses the EMG better.** It reaches 15.77°, a gain of 2.2° over the mean pose. Predicting 8 PCA coordinates costs nothing (15.79°). With 4 coordinates the MAE is 16.04°.
- **VIB: less information is never better once N ≥ 16.**
  - At N = 4 the plain conv decoder (18.80°) is worse than the mean pose (18.09°). There the VIB with β = 1, which passes ≈ 0.2 nats per frame, is the best decoder (17.94°).
  - From N = 16 on, β = 1 stays at the mean-pose level (17.92° at N = 158, KL 0.02 nats). β = 0.01 matches the plain conv (15.83°, 23 nats).
  - So the bottleneck helps only when nothing transfers across users and guessing the mean pose is the best option. It does not improve generalisation when there is enough data.
