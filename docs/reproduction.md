# Reproducing the attention scaling experiments

Use Python 3.12 and run commands from the repository root. The [report](https://dnulab.org/student-reports/summer2026/shin.pdf) uses synthetic inputs generated locally. The [saved results](../results/attention_scaling/) are included in the repository.

- [Rebuild the tables and figures](#rebuild-the-tables-and-figures) from saved data on CPU.
- [Run the automated tests](#automated-tests).
- [Run a CPU smoke test](#cpu-smoke-test) to check training and evaluation.
- [Retrain one published seed](#retrain-one-seed-from-table-1) on CUDA and compare it with the reference.
- [Check the verification scope](#verification) or [update an older command](#command-changes).

## Rebuild the tables and figures

Both tables print Markdown using the Python standard library. Both figure scripts write PNG and vector PDF files to `results/attention_scaling/`. To regenerate the figures, install the plotting dependency in your active environment.

```shell
python -m pip install matplotlib==3.10.9
```

### Table 1

```shell
python reproduce/table1.py
```

The [seed-level CSV](../results/attention_scaling/table1_seeds.csv) contains the measurements at input length 10,000,000 for eight combinations of attention scaling and training budget, each with seeds 0–4. Each run evaluated 25 positive and 25 negative examples. The script reads these measurements directly and requires no training or GPU.

The run label gives the number of training epochs. Continuous columns show the mean ± sample standard deviation over seeds. The score margin $\Delta$ is the target score minus the non-target score, and $c$ is the learned log-scaling coefficient. The script computes $c\Delta$ for each seed before averaging. Target attention $p_t$, logit and accuracy are measured on positive examples. Positive accuracy was identical across all five seeds within each condition.

### Figure 1

```shell
python reproduce/figure1.py
```

Each curve averages seeds 0–4 at seven sequence lengths from 10 to 10 million tokens. Shading spans one sample standard deviation across seeds. Both panels use the same 25 positive examples per run and length.

[Figure PDF](../results/attention_scaling/figure1.pdf) · [Seed-level measurements](../results/attention_scaling/figure1_seeds.csv)

### Figure 2 and Appendix A

![Readout query and key vectors](../results/attention_scaling/figure2.png)

```shell
python reproduce/figure2.py
```

For learned-log scaling at 200 epochs and seed 1, the readout query gives the target a score of 4.799 and the non-target a score of −4.237. Their difference gives the margin $\Delta=9.036$. The arrows show one learned representation of that separation.

The [full-precision matrices](../results/attention_scaling/figure2_matrices.json) use the report's row convention. Transposing each PyTorch projection weight puts the target in the first row and the non-target in the second. The last token is always a non-target, so the second row of $W_Q$ supplies $q_u$. The script uses full precision for the scores and rounds the vectors to three decimals before plotting, as in the original figure.

[Figure PDF](../results/attention_scaling/figure2.pdf) · [Reproduction script](../reproduce/figure2.py)

### Table 2

```shell
python reproduce/table2.py
```

All ten learned-log runs at 50 and 100 epochs detected a single target at 10 million tokens. In each run, $c\Delta<1$, so the target's attention eventually falls below the classifier threshold $p^\ast$. Table 2 estimates the crossing length $n^\ast$. For example, the 100-epoch run at seed 4 gives a prediction near $10^{34.4}$ tokens. Direct evaluation stopped at $10^7$.

The [parameter CSV](../results/attention_scaling/table2_parameters.csv) comes from ten models retrained with the public runner. For each checkpoint, the [script](../reproduce/table2.py) computes $\Delta=q_u^\top(k_t-k_u)/\sqrt{2}$ and applies softplus to the learned scale parameter to obtain $c$, both in double precision. Table 1 uses evaluation averages, so the last digits can differ. The other three fields are the classifier weights $w_t,w_u$ and bias $\beta$. With `--run-dir`, the script compares all five values against the CSV at stored precision.

The script computes the decision threshold and the large-length approximation from [Appendix A](https://dnulab.org/student-reports/summer2026/shin.pdf).

```math
p^\ast=-\frac{w_u+\beta}{w_t-w_u},\qquad
\log_{10} n^\ast \approx
\frac{\Delta+\ln((1-p^\ast)/p^\ast)}{(1-c\Delta)\ln 10}.
```

It also solves $p_t(n)=p^\ast$ by bisection in log length using the exact attention formula. The check fails if the two exponents differ when rounded to one decimal place. All ten rows match the report at its displayed precision.

## Set up a training environment

Create and activate a virtual environment before installing the training dependencies. Choose the CPU or CUDA instructions below for your experiment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux or macOS**

```shell
python3.12 -m venv .venv
source .venv/bin/activate
```

## Automated tests

With Python 3.12 and the dependencies in `requirements.txt` installed, run the same suite as [GitHub Actions](../.github/workflows/ci.yml) from the repository root.

```shell
python -m unittest discover -s tests -v
```

On each push and pull request, CI runs on Linux with CPU PyTorch. It checks synthetic labels and all three scaling rules, trains a small model for eight updates, and checks its checkpoint and evaluation metrics.

The report tests compare both tables with [saved reference rows](../tests/expected/) at printed precision. They render both figures in temporary directories and check the output files and selected numerical values, including the Appendix A score margin. Rendering can vary across systems. The tests leave the published figures untouched.

The badge covers these checks. See [verification](#verification) for separate full training runs.

## CPU smoke test

In the [activated environment](#set-up-a-training-environment), run the following commands.

```shell
python -m pip install -r requirements.txt
python src/train.py --smoke-test --device cpu --seed 42 --alpha-mode learned_log --test-examples 12 --eval-chunk-examples 5 --output-dir runs/smoke
```

The smoke test trains on length 10 for two epochs (eight updates). Look for two rows in `runs/smoke/metrics_by_length.csv`, one for length 10 and one for length 20. The directory also contains the configuration, training history, checkpoint and diagnostic figures. For custom experiments, run `python src/train.py --help` and choose a fresh `--output-dir`.

## Retrain one seed from Table 1

The [replay script](../reproduce/replay.py) trains one of the 40 published mode, epoch and seed combinations on 10-token inputs, then evaluates at seven lengths up to 10 million tokens. The fixed-log mode corresponds to **Log (50)** in Table 1.

With a [Python 3.12 environment active](#set-up-a-training-environment) and a CUDA-capable NVIDIA GPU, install the dependencies from the repository root.

```shell
python -m pip install torch==2.12.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Choose an epoch count for the mode below and a seed from 0 through 4. The seed defaults to 0 and the mode defaults to `learned-log`. Each mode has its own default epoch count.

| Mode | Table 1 epochs | Default epochs |
|---|---|---:|
| `constant` | 50, 100, 1000 | 50 |
| `fixed-log` | 50 | 50 |
| `learned-log` | 50, 100, 200, 400 | 200 |

For example, retrain seed 4 of **Learned log (100)**.

```shell
python reproduce/replay.py --mode learned-log --epochs 100 --seed 4
```

The replay generates training data, trains a new model, and checks every field of its Table 1 seed row at stored precision. Each invocation writes to a fresh directory under `runs/`. If a value differs, the command reports the discrepancy and exits with an error. PyTorch builds and GPU models can affect the last digits.

Two selections trigger additional checks.

- **Table 2** runs for every learned-log seed at 50 or 100 epochs. It checks the five checkpoint parameters, computes the classifier threshold and compares the two failure-length estimates.
- **Figure 2** runs for learned-log at 200 epochs with seed 1. It checks all eight matrix entries, prints the matrices and scores, and saves the figure under the run's `figures/` directory.

```shell
python reproduce/replay.py --mode learned-log --epochs 200 --seed 1
```

To analyze an existing checkpoint, replace `RUN_DIR` with its run directory. Choose the command for that condition. Table 2 also accepts multiple directories after `--run-dir`.

```shell
python reproduce/table2.py --run-dir RUN_DIR
python reproduce/figure2.py --run-dir RUN_DIR
```

## Verification

We checked all 40 selections against the archived runs. We retrained 14 of the 40 combinations from initialization on CUDA, including all ten runs in Table 2. For all 14 replays, every published field matched at its stored precision, the five CSVs written by the runner matched the original files byte for byte, and all final checkpoint tensors matched exactly. The four examples below show rounded results. Attention and logit are means over the 25 positive examples at 10 million tokens.

| Mode | Epochs | Seed | Updates | Target attention | Positive logit | Positives correct | Negatives correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| `constant` | 50 | 0 | 1,600 | 0.001004 | −3.2046 | 0/25 | 25/25 |
| `fixed-log` | 50 | 0 | 1,600 | 1.000000 | 3.1749 | 25/25 | 25/25 |
| `learned-log` | 200 | 0 | 6,400 | 0.999978 | 6.3571 | 25/25 | 25/25 |
| `learned-log` | 100 | 4 | 3,200 | 0.998983 | 4.5664 | 25/25 | 25/25 |

On Windows with Python 3.12.10, PyTorch 2.12.0+cu126 and a GeForce RTX 4060 Laptop GPU (8 GB), allow about 20 seconds for either 50-epoch run and 40 seconds for the 200-epoch run. The largest evaluation chunk holds 50 ten-million-token sequences in host memory (about 4 GB for the token IDs alone).

The verified runs cover all ten Table 2 cases, learned-log at 200 epochs with seeds 0 and 1, and constant and fixed-log at 50 epochs with seed 0. Both table scripts match the report at its printed precision. On the reference setup, both regenerated PNGs match the report images byte for byte. Fonts can affect rendering on other systems.

## Command changes

If you saved commands from the [previous layout](https://github.com/aaronshin43/microLLM-length-generalization/tree/9ffdb40), update the script paths below. Command-line options are unchanged. Existing run directories still work with `--run-dir`.

| Previous path | Current path |
|---|---|
| `src/stage3_simplified_attention.py` | `src/train.py` |
| `reproduce/replay_attention_scaling_seed.py` | `reproduce/replay.py` |
| `reproduce/attention_scaling_table1.py`, `reproduce/attention_scaling_table2.py` | `reproduce/table1.py`, `reproduce/table2.py` |
| `reproduce/attention_scaling_figure1.py`, `reproduce/attention_scaling_figure2.py` | `reproduce/figure1.py`, `reproduce/figure2.py` |

For Python imports, use `src.model`, `src.data`, `src.evaluation` and `src.train`. The configuration class is now `TrainingConfig`, and the dataset constructor is `data.make_dataset_from_counts`. The trainer defaults to `runs/attention_scaling` or `runs/attention_scaling_smoke` for a smoke test. Diagnostic PNG filenames omit the old `stage3_` prefix.
