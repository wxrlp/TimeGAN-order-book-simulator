# Order book simulator project plan

## Goal and scope

Build a local portfolio prototype that generates short sequences of limit order book snapshots and compares their behaviour with historical examples. Start with one stock and the five best occupied price levels on each side, sampled once per second. Use a small synthetic fixture first. LOBSTER's AMZN Level 10 sample is the candidate historical source, subject to checking the applicable terms for local use and portfolio outputs. The prototype represents quoted prices and available quantities. Matching orders, modelling queues and estimating fills would require a separate event-level simulator.

The project targets the Hard experiment in [task.md](task.md), including TimeGAN on AMZN Level 10 data, subject to confirming data usage terms. Keep chronological validation, a common baseline, book validity checks, representative visual comparisons and resource profiling. Report KL and SSIM against the task's targets with their limitations. The [Rangpur guide](COMP3710-Rangpur.md) and [shell guide](shell_ssh_sftp_prerequisite_guide.md) are background references. Develop locally on the M4 Mac with 16 GB of unified memory. Access to Rangpur after the course is unverified.

## Roadmap

| Stage | Work | Done when |
| --- | --- | --- |
| 1. Local foundation | Use Homebrew Python 3.11 in an isolated `.venv`. Organise source, tests, configuration, analysis and documentation as each is needed. Ignore `.DS_Store`, environments, datasets and generated artifacts, including predictions and weights. Define a tiny hand-worked book. | The local interpreter and ignore rules are verified, and we can explain the expected output of the fixture. |
| 2. Data audit and split | Verify usage terms and record source, coverage, checksum and redistribution conditions. Inspect timestamp ordering, price units and missing-level markers. Split chronologically before building windows or fitting transforms. Use separate days where possible. For a single day, use earlier, middle and later blocks and describe the result as a feasibility study. | Resampling uses only snapshots available at or before each sampling time, windows stay within their session and split, and normalisation is fitted on training data. |
| 3. Working baseline | Sample seeded contiguous training blocks, initially around 60 seconds. Check for positive spreads, strictly ordered price ladders and positive quantities at occupied levels. Plot a depth heatmap and measure runtime and peak process memory. | A repeatable CPU run generates valid snapshot paths and compares them against validation data. This is the first working prototype. |
| 4. Validation diagnostics | Compare spread, mid-price log returns and depth distributions. Measure lag correlations of absolute returns and inspect three to five windows selected by a stated rule. | We can identify observed gaps, state what each metric measures and distinguish possible explanations from verified causes. |
| 5. TimeGAN pilot | Smoke-test reconstruction, supervision, joint training and decoding on tiny synthetic Level 10 windows. Run a short historical pilot once data is available, verify save and resume, and benchmark MPS if profiling warrants it. | The pilot produces usable samples and records configuration, seeds, dependency versions, runtime and memory. Validation results guide the larger run. |
| 6. Final comparison | Freeze preprocessing, settings and metrics before opening the final evaluation block. Compare methods on the same sampling grid and horizons across several seeds. Draft documentation and disclose sources, AI assistance and verification. | Another reader can reproduce the comparison and understand its scope, measured results and limits. |

Book validity rates measure structural failures. Distribution metrics measure how frequently values occur and discard their timing. If using KL divergence, record the binning and smoothing. Lag correlations measure persistence on the chosen time grid. Heatmaps help inspect individual periods. If using SSIM, explain how the compared windows are aligned. Snapshot metrics alone cannot establish the reliability of simulated fills or trading strategies.

## Teaching and collaboration

- Work through one manageable step at a time. Wait for “next” before advancing and answer conceptual questions first.
- Explain the purpose before commands or edits. Walk through meaningful lines, use concrete values, and explain the expected output and how it connects to the project.
- Use the VS Code integrated terminal workflow where practical. Build on experience with leakage checks, checkpoints and profiling from the FLAN-T5 project. Introduce market terminology and generative modelling from the beginning.
- Use small functional checks and a short pilot. Give occasional progress estimates, especially before training and final evaluation.
- Code edits are authorised. Propose README or report wording and wait for approval before applying it. Propose logical commit groups and messages before committing. The user normally handles pushing, external logins, transfers, remote job submissions and outputs requiring manual inspection.
- If larger training runs become necessary, explain the options and estimated costs before recommending one. Get approval before purchasing resources or launching a paid job.

## Current checkpoint

Stage 1 is complete. The project `.venv` uses Homebrew Python 3.11.15 on `arm64`. Interpreter isolation and the Git ignore rules were verified. The [hand-worked example](src/order_book_example.py) runs locally and produces the expected $0.02 spread and $100.01 mid-price. Stage 2 starts with checking the candidate data's provenance and terms. Dataset access and model training are pending. Update this checkpoint when a stage is complete or evidence changes the plan.

Stage 2 provenance review identified `LOBSTER_SampleFile_AMZN_2012-06-21_10.zip` on the provider's sample page. It is based on Nasdaq Historical TotalView-ITCH and is listed as approximately 4 MB. The sample listing describes paired message and order book files. The provider's public terms page refers to subscription contracts, and the sample-specific permissions for personal use and public derived outputs remain unverified. The archive has not been inspected or checksummed.

Synthetic examples now cover resampling, chronological splits, window boundaries, the block baseline and a full-snapshot transition sampler. The [TimeGAN smoke test](src/timegan_smoke_test.py) passed on CPU with PyTorch 2.15.0. Reconstruction MSE fell from 0.077699 to 0.029663, and all 48 decoded synthetic Level 10 snapshots passed structural checks. The decoder enforces positive gaps and quantities. Historical preparation, a pilot and final comparison are pending.

## Primary references

- [LOBSTER sample files](https://php.lobsterdata.com/info/DataSamples.php)
- [LOBSTER output format](https://php.lobsterdata.com/info/DataStructure.php)
- [LOBSTER terms page](https://php.lobsterdata.com/termsAndConditions.php)
- [TimeGAN paper](https://papers.neurips.cc/paper_files/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html)
