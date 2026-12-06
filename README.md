# Length generalization in micro models

Can a model trained on short sequences still detect a single target token among millions of distractors? This repository starts with a reduced attention model in which one query attends over token embeddings. The model trains on synthetic sequences generated locally.

## Attention scaling for length generalization

We test whether scaling attention scores with sequence length helps the model detect a rare target. We compare a constant scale with two logarithmic rules, one with a fixed coefficient and one with a learned coefficient. Table 1 compares the detectors at 10 million tokens. Figure 1 traces how much attention reaches the target and how the classifier responds as sequence length increases.

**Research report:** [When Does Length-Aware Attention Generalize in a Reduced Binary Classifier? (PDF, DNU Lab)](https://dnulab.org/student-reports/summer2026/shin.pdf)

[Why we studied attention scaling](docs/why-we-studied-attention-scaling.md)

### Table 1. Target detection at 10 million tokens

From the repository root, run the following command with Python 3.12. It uses only the standard library and prints the table in Markdown.

```shell
python reproduce/attention_scaling_table1.py
```

The [seed-level CSV](results/attention_scaling/table1_seeds.csv) contains the measurements at input length 10,000,000 for eight combinations of attention scaling and training budget, each with seeds 0–4. Each run evaluated 25 positive and 25 negative examples. The script reads these measurements directly and requires no training or GPU.

The run label gives the number of training epochs. Continuous columns show the mean ± sample standard deviation over seeds. The score margin $\Delta$ is the target score minus the non-target score, and $c$ is the learned log-scaling coefficient. The script computes $c\Delta$ for each seed before averaging. Target attention $p_t$, logit and accuracy are measured on positive examples. Positive accuracy was identical across all five seeds within each condition.

### Retrain one seed from Table 1

The [replay script](reproduce/replay_attention_scaling_seed.py) trains one of the 40 published mode, epoch and seed combinations on 10-token inputs, then evaluates at seven lengths up to 10 million tokens. The fixed-log mode corresponds to **Log (50)** in Table 1.

With a Python 3.12 environment active and a CUDA-capable NVIDIA GPU, install the dependencies from the repository root.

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

For example, this command retrains seed 4 of **Learned log (100)** and checks its 10-million-token result against that seed's row in the [published CSV](results/attention_scaling/table1_seeds.csv).

```shell
python reproduce/replay_attention_scaling_seed.py --mode learned-log --epochs 100 --seed 4
```

We checked all 40 selections against the archived runs. We retrained 14 of the 40 combinations from initialization on CUDA, including all ten runs in Table 2. For all 14 replays, every published field matched at its stored precision, the five CSVs written by the runner matched the original files byte for byte, and all final checkpoint tensors matched exactly. The four examples below show rounded results. Attention and logit are means over the 25 positive examples at 10 million tokens.

| Mode | Epochs | Seed | Updates | Target attention | Positive logit | Positives correct | Negatives correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| `constant` | 50 | 0 | 1,600 | 0.001004 | −3.2046 | 0/25 | 25/25 |
| `fixed-log` | 50 | 0 | 1,600 | 1.000000 | 3.1749 | 25/25 | 25/25 |
| `learned-log` | 200 | 0 | 6,400 | 0.999978 | 6.3571 | 25/25 | 25/25 |
| `learned-log` | 100 | 4 | 3,200 | 0.998983 | 4.5664 | 25/25 | 25/25 |

On Windows with Python 3.12.10, PyTorch 2.12.0+cu126 and a GeForce RTX 4060 Laptop GPU (8 GB), allow about 20 seconds for either 50-epoch run and 40 seconds for the 200-epoch run. The largest evaluation chunk holds 50 ten-million-token sequences in host memory (about 4 GB for the token IDs alone).

Each invocation writes its configuration, checkpoint and metrics to a fresh directory under `runs/`. If a field differs, the script prints its expected and observed values and exits with an error. Other PyTorch builds or GPUs may differ in the last digits.

### Figure 1. Target attention and classifier response across sequence lengths

![Mean target attention and positive-example logit by sequence length for six training conditions](results/attention_scaling/figure1.png)

Each curve averages seeds 0–4 at seven sequence lengths from 10 to 10 million tokens. Shading spans one sample standard deviation across seeds. Both panels use the same 25 positive examples per run and length.

With Matplotlib installed (see `requirements.txt`), run the following command from the repository root to regenerate the PNG and vector PDF.

```shell
python reproduce/attention_scaling_figure1.py
```

[Figure PDF](results/attention_scaling/figure1.pdf) · [Seed-level measurements](results/attention_scaling/figure1_seeds.csv)

### Figure 2 and Appendix A. Learned query and key matrices

![Readout query, target and non-target keys, and their difference](results/attention_scaling/figure2.png)

For learned-log scaling at 200 epochs and seed 1, the readout query gives the target a score of 4.799 and the non-target a score of −4.237. Their difference gives the margin $\Delta=9.036$. The arrows show one learned representation of that separation.

With the plotting dependencies installed, print both Appendix A matrices and the scores, and regenerate the PNG and vector PDF.

```shell
python reproduce/attention_scaling_figure2.py
```

The [full-precision matrices](results/attention_scaling/figure2_matrices.json) use the report's row convention. Transposing each PyTorch projection weight puts the target in the first row and the non-target in the second. The last token is always a non-target, so the second row of $W_Q$ supplies $q_u$. The script uses full precision for the scores and rounds the vectors to three decimals before plotting, as in the original figure.

To retrain this example on CUDA and compare all eight matrix entries with the published values, run

```shell
python reproduce/replay_attention_scaling_seed.py --mode learned-log --epochs 200 --seed 1
```

The replay checks Table 1 and writes Figure 2 under the new run's `figures/` directory. To check an existing replay, run `python reproduce/attention_scaling_figure2.py --run-dir RUN_DIR` with its directory. On the reference setup, the retrained matrices matched exactly, all printed values agreed with Appendix A and the mechanism section, and the PNG matched the original byte for byte.

[Figure PDF](results/attention_scaling/figure2.pdf) · [Reproduction script](reproduce/attention_scaling_figure2.py)

### Table 2. Predicted failure lengths

All ten learned-log runs at 50 and 100 epochs detected a single target at 10 million tokens. In each run, $c\Delta<1$, so the target's attention eventually falls below the classifier threshold $p^\ast$. Table 2 estimates the crossing length $n^\ast$. For example, the 100-epoch run at seed 4 gives a prediction near $10^{34.4}$ tokens. Direct evaluation stopped at $10^7$.

**Rebuild the table from saved parameters.** Run this command from the repository root with Python 3.12. It uses only the standard library.

```shell
python reproduce/attention_scaling_table2.py
```

**Check a trained model.** The CUDA replay above also checks Table 2 for learned-log runs at 50 or 100 epochs. For example, the first command below retrains one seed and checks both tables. To check an existing replay, replace `RUN_DIR` in the second command with the directory printed by the first. You can pass several directories after `--run-dir`.

```shell
python reproduce/replay_attention_scaling_seed.py --mode learned-log --epochs 50 --seed 0
python reproduce/attention_scaling_table2.py --run-dir RUN_DIR
```

The [parameter CSV](results/attention_scaling/table2_parameters.csv) comes from ten models retrained with the public runner. For each checkpoint, the [script](reproduce/attention_scaling_table2.py) computes $\Delta=q_u^\top(k_t-k_u)/\sqrt{2}$ and applies softplus to the learned scale parameter to obtain $c$, both in double precision. Table 1 uses evaluation averages, so the last digits can differ. The other three fields are the classifier weights $w_t,w_u$ and bias $\beta$. With `--run-dir`, the script compares all five values against the CSV at stored precision.

The script computes the decision threshold and the large-length approximation from [Appendix A](https://dnulab.org/student-reports/summer2026/shin.pdf).

```math
p^\ast=-\frac{w_u+\beta}{w_t-w_u},\qquad
\log_{10} n^\ast \approx
\frac{\Delta+\ln((1-p^\ast)/p^\ast)}{(1-c\Delta)\ln 10}.
```

It also solves $p_t(n)=p^\ast$ by bisection in log length using the exact attention formula. The check fails if the two exponents differ when rounded to one decimal place. All ten rows match the report at its displayed precision.

## Run a CPU smoke test

From the repository root, create a Python 3.12 environment. In PowerShell on Windows, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/stage3_simplified_attention.py --smoke-test --device cpu --seed 42 --alpha-mode learned_log --test-examples 12 --eval-chunk-examples 5 --output-dir runs/smoke
```

On Linux and macOS, use `python3.12` to create the environment and `.venv/bin/python` for the remaining commands.

The smoke run trains at input length 10 for two epochs (eight optimizer updates) and writes `runs/smoke/metrics_by_length.csv` with one row for length 10 and one for length 20. The same directory contains the configuration, training history, checkpoint and diagnostic figures. This run checks the training and evaluation pipeline. Report-scale experiments require separate settings and multiple seeds.

## Read the code

- [Model](src/stage3_model.py) shows how one query scores tokens, how the three scaling rules change attention, and how the classifier uses the resulting target attention mass.
- [Data](src/stage3_data.py) generates synthetic examples and divides the evaluation set into chunks for long sequences.
- [Evaluation](src/stage3_evaluation.py) computes accuracy and attention metrics at each input length, including breakdowns by target position and token type.
- [Experiment runner](src/stage3_simplified_attention.py) defines the command-line options, trains the model and writes the results.
