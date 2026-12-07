# Length generalization in micro models

[![CPU tests](https://github.com/aaronshin43/microLLM-length-generalization/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/aaronshin43/microLLM-length-generalization/actions/workflows/ci.yml)

Can a model trained on sequences of 10 tokens still detect a single target among 10 million? We study a binary classifier in which one query attends to all tokens. This lets us compute exactly how the target's share of attention changes with sequence length.

[Research report (PDF, DNU Lab)](https://dnulab.org/student-reports/summer2026/shin.pdf) · [Why we studied attention scaling](docs/why-we-studied-attention-scaling.md) · [Reproduction guide](docs/reproduction.md)

## Attention scaling for length generalization

At 10 million tokens, every constant-scale model missed every positive example. The logarithmic models detected them all. Yet the learned-log models trained for 50 or 100 epochs are predicted to fail at longer lengths.

![Mean target attention and positive-example logit as sequence length grows](results/attention_scaling/figure1.png)

**Figure 1.** Each curve averages five seeds. Shading shows one sample standard deviation. Parentheses give training epochs. A positive logit means the detector predicts that the target is present. [Vector PDF](results/attention_scaling/figure1.pdf)

Let $\Delta$ be the target's score advantage over each identical non-target and $c$ the learned coefficient of logarithmic scaling. In this model, target attention tends to one when $c\Delta>1$ and to zero when $c\Delta<1$. At equality, the classifier threshold determines the prediction. After 200 epochs, all five learned-log runs had $c\Delta>1$.

## Reproduce the report

From the repository root, run `python reproduce/table1.py` with Python 3.12 to see the main results. Both tables use only the standard library. For the figures, install Matplotlib with `python -m pip install matplotlib==3.10.9`. All four commands use the [saved results](results/attention_scaling/).

| Report result | Command | What it shows |
|---|---|---|
| [Table 1](docs/reproduction.md#table-1) | `python reproduce/table1.py` | Detection at 10 million tokens across eight conditions |
| [Figure 1](docs/reproduction.md#figure-1) | `python reproduce/figure1.py` | Attention and classifier scores across seven lengths |
| [Figure 2 and Appendix A](docs/reproduction.md#figure-2-and-appendix-a) | `python reproduce/figure2.py` | Learned query and key matrices and their geometry |
| [Table 2](docs/reproduction.md#table-2) | `python reproduce/table2.py` | Predicted lengths at which detection fails |

To train from initialization, start with the [CPU smoke test](docs/reproduction.md#cpu-smoke-test) or [replay a published run on CUDA](docs/reproduction.md#retrain-one-seed-from-table-1). The replay accepts all 40 combinations of scaling rule, training budget and seed. We retrained 14 and verified their metrics and weights against the original runs. [Verification details](docs/reproduction.md#verification)

[Run the automated CPU tests](docs/reproduction.md#automated-tests) locally to check training and report reproduction.

## Code

- [Model](src/model.py) implements the single-query detector and the three scaling rules.
- [Data](src/data.py) generates synthetic sequences and batches locally.
- [Training](src/train.py) runs the experiment and saves weights, metrics and diagnostic plots.
- [Evaluation](src/evaluation.py) measures performance across lengths and compares attention with the theoretical prediction.

## Citation

If you use this code, data or analysis, please cite the [research report](https://dnulab.org/student-reports/summer2026/shin.pdf). For reproducibility, you can also include the commit you used. GitHub reads the citation from [CITATION.cff](CITATION.cff).

```bibtex
@techreport{shin2026length,
  author      = {Shin, Aaron},
  title       = {When Does Length-Aware Attention Generalize in a Reduced Binary Classifier?},
  institution = {Dickinson College},
  type        = {Student Research Report},
  year        = {2026},
  url         = {https://dnulab.org/student-reports/summer2026/shin.pdf}
}
```

## License

The [MIT License](LICENSE) covers the code, documentation, data and figures in this repository. The linked report is published separately and is outside the scope of this license.
