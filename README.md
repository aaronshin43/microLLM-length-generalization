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

The [replay script](reproduce/replay_attention_scaling_seed.py) trains from seed 0 on 10-token inputs, then evaluates at seven lengths from 10 to 10 million tokens. Each mode reproduces one of the five seeds in its Table 1 row. The fixed-log mode corresponds to **Log (50)** in the table.

With a Python 3.12 environment active and a CUDA-capable NVIDIA GPU, install the dependencies from the repository root.

```shell
python -m pip install torch==2.12.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Run any one of these commands. Omitting `--mode` runs `learned-log`.

```shell
python reproduce/replay_attention_scaling_seed.py --mode constant
python reproduce/replay_attention_scaling_seed.py --mode fixed-log
python reproduce/replay_attention_scaling_seed.py --mode learned-log
```

All three replays matched every field in the corresponding [published seed row](results/attention_scaling/table1_seeds.csv) at its stored precision. For each mode we also compared the five CSVs written by the runner with the original experiment outputs and found them byte-identical. All final checkpoint tensors matched exactly. The table below shows rounded results at 10 million tokens. Attention and logit are means over the 25 positive examples.

| Mode | Epochs | Updates | Target attention | Positive logit | Positives correct | Negatives correct |
|---|---:|---:|---:|---:|---:|---:|
| `constant` | 50 | 1,600 | 0.001004 | −3.2046 | 0/25 | 25/25 |
| `fixed-log` | 50 | 1,600 | 1.000000 | 3.1749 | 25/25 | 25/25 |
| `learned-log` | 200 | 6,400 | 0.999978 | 6.3571 | 25/25 | 25/25 |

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
