# Limit Order Book Simulation with TimeGAN

This project tests whether TimeGAN can generate realistic sequences of Amazon order book snapshots. Each snapshot contains up to ten bid prices and ten ask prices, with the number of shares available at each level. I trained TimeGAN on historical AMZN data and compared the completed model with a block baseline that replays short stretches of the training session.

TimeGAN generated structurally valid books across all three runs. The block baseline matched the held-out spread and return distributions much more closely. The main failure was that different noise inputs produced almost identical price paths, even when the generated spreads and quantities looked plausible in isolation.

## Data and method

The experiment uses LOBSTER’s AMZN Level 10 sample for June 21, 2012. I paired each message timestamp with the corresponding book snapshot and sampled the latest available book at each whole second. Each model input contains six consecutive snapshots. Prices are represented by a best-bid offset, the spread, and gaps between adjacent levels. The remaining features record occupied level counts and share quantities. Scaling is fitted on training data and reused for later intervals. [LOBSTER sample files](https://php.lobsterdata.com/info/DataSamples.php) · [LOBSTER output format](https://php.lobsterdata.com/info/DataStructure.php)

| Split | Interval in exchange time | Purpose |
|---|---|---|
| Training | 09:35–10:05 | Fit the scaler and TimeGAN, and supply blocks for the baseline |
| Development | 10:05–10:07 | Diagnose failures and choose training settings |
| Held-out test | 14:00–14:10 | Run the final comparison after fixing the settings |

The TimeGAN implementation uses five small recurrent networks. The encoder and recovery network learn a compact representation of the book. The supervisor learns how that representation changes from one second to the next. During joint training, the generator learns to turn noise into sequences of representations, and the discriminator learns to distinguish generated sequences from encoded historical ones. To generate a new path, the model passes noise through the generator, supervisor, and recovery network, then decodes the result into book snapshots. [TimeGAN paper](https://papers.neurips.cc/paper_files/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html)

## Held-out results

I evaluated three TimeGAN training seeds on 594 six-snapshot test windows. All **10,692 generated snapshot occurrences** passed the structural checks for positive prices and quantities, positive spreads, and correctly ordered bid and ask levels.

| Metric | Historical test | Block baseline | TimeGAN across 3 seeds |
|---|---:|---:|---:|
| Spread KL divergence ↓ | — | **0.6174** | 6.8555 |
| Mid-price log-return KL divergence ↓ | — | **0.0465** | 0.5668–7.5422 |
| Mean absolute one-second mid-price move | 0.45¢ | 1.07¢ | 0.10–0.31¢ |
| Mid-price path dispersion | 2.386¢ | 4.715¢ | 0.001¢ |
| Absolute-return correlation at a one-second lag | 0.1844 | 0.0906 | 0.5976–0.9990 |
| Depth SSIM ↑ | — | 0.0745 | **0.1395–0.1442** |

KL divergence measures how different the distributions are in shared histogram bins fitted on training data. Path dispersion measures how much price trajectories differ once each is reset to its own starting price. TimeGAN came close to the average price move in some runs, but its near-zero dispersion showed that those moves repeated across generated paths. The high absolute-return correlations therefore give little evidence that it reproduced realistic volatility clustering.

The four preselected heatmaps showed depth shifting across price ranks in the historical windows. TimeGAN produced a similar, smooth depth pattern in all four. It had higher SSIM than the baseline, though both scored below the task’s 0.6 target. SSIM compares local patterns at corresponding positions, and the generated windows and historical windows represent independent paths. Of the KL scores, only the baseline’s return KL met the task’s 0.1 target. [SSIM paper](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf)

The model has **7,279 trainable parameters**. On an Apple Silicon Mac using one CPU thread, training took **1.43–1.67 seconds per seed**, with **311–316 MiB** peak process memory through training. Reloading each checkpoint reproduced the generated features exactly with the same noise seed.

## Reproduce the comparison

The run used Python 3.11.15, PyTorch 2.15.0, and Matplotlib 3.11.2. Extract the AMZN Level 10 message and order book CSVs into `data/`. The command below reproduces seed 42 and generates the four heatmaps. Use a fresh checkpoint path for each run. The other two runs use training seeds 43 and 44, with noise seed 42 and the same settings. [Final evaluation settings](configs/amzn_final_evaluation.json)

```zsh
python3.11 -m venv .venv
.venv/bin/python -m pip install torch==2.15.0 matplotlib==3.11.2

.venv/bin/python src/lobster_pilot.py \
  data/AMZN_2012-06-21_34200000_57600000_message_10.csv \
  data/AMZN_2012-06-21_34200000_57600000_orderbook_10.csv \
  --start 34500 --cutoff 36300 --evaluation-start 50400 --stop 51000 \
  --reference-label 'Held-out test' --length 6 \
  --seed 42 --noise-seeds 42 --batch-size 64 \
  --reconstruction-steps 80 --supervisor-steps 40 --joint-steps 100 \
  --joint-learning-rate 0.001 \
  --checkpoint artifacts/reproduction/seed_42.pt \
  --depth-dir artifacts/reproduction/depth
```

## Limitations

The results cover one held-out interval from one trading day. The windows overlap, so they share observations. Sampling once per second also discards changes within each second. The simulator models visible prices and quantities. Queue position, trade execution, and market impact fall outside that scope. For this experiment, block resampling was the stronger baseline for reproducing market movement, and the TimeGAN results do not support using it to evaluate trading strategies.

## AI assistance

OpenAI Codex assisted with implementation, debugging, running experiments, and drafting documentation. Verification included hand-calculated synthetic fixtures for resampling, encoding, and evaluation metrics, as well as checkpoint reload checks and inspection of held-out depth heatmaps.
