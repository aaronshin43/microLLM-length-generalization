# Length generalization in micro models

Can a model trained on short sequences still detect a single target token among millions of distractors? This repository starts with a reduced attention model in which one query attends over token embeddings. The model trains on synthetic sequences generated locally.

The summer study compares constant, fixed-logarithmic and learned-logarithmic attention scaling. The fall follow-up asks how input sequence length during training affects the scaling coefficient and score margin at matched optimizer update counts. The code here runs the summer binary detection experiment.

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
