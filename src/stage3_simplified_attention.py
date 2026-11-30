"""Train Stage 3: empirical simplified length-aware attention model."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__:
    from .stage3_data import (
        NON_TARGET_TOKEN_ID,
        TARGET_POSITION,
        TARGET_TOKEN_ID,
        chunk_label_counts,
        first_non_target_token_id,
        iter_eval_batches,
        make_eval_dataset,
        make_loader,
        make_multilength_loaders,
        make_stage3_dataset_from_counts,
        make_stratified_eval_dataset,
        make_two_token_dataset,
        non_target_token_ids,
        position_bucket_values,
        repeated_balanced_values,
        sample_non_target_tokens,
        sample_position_from_bucket,
        sample_target_tokens,
        target_position_bucket,
        target_token_ids,
    )
    from .stage3_evaluation import (
        DEFAULT_EVAL_CHUNK_EXAMPLES,
        DEFAULT_EVAL_SAMPLING_MODE,
        add_train_delta_theory,
        binary_accuracy,
        evaluate_length,
        generalized_target_attention_theory,
        mean_or_nan,
        summarize_position_buckets,
        target_attention_theory,
    )
    from .stage3_model import SimplifiedLastQueryAttentionClassifier
else:
    from stage3_data import (
        NON_TARGET_TOKEN_ID,
        TARGET_POSITION,
        TARGET_TOKEN_ID,
        chunk_label_counts,
        first_non_target_token_id,
        iter_eval_batches,
        make_eval_dataset,
        make_loader,
        make_multilength_loaders,
        make_stage3_dataset_from_counts,
        make_stratified_eval_dataset,
        make_two_token_dataset,
        non_target_token_ids,
        position_bucket_values,
        repeated_balanced_values,
        sample_non_target_tokens,
        sample_position_from_bucket,
        sample_target_tokens,
        target_position_bucket,
        target_token_ids,
    )
    from stage3_evaluation import (
        DEFAULT_EVAL_CHUNK_EXAMPLES,
        DEFAULT_EVAL_SAMPLING_MODE,
        add_train_delta_theory,
        binary_accuracy,
        evaluate_length,
        generalized_target_attention_theory,
        mean_or_nan,
        summarize_position_buckets,
        target_attention_theory,
    )
    from stage3_model import SimplifiedLastQueryAttentionClassifier


@dataclass(frozen=True)
class Stage3Config:
    """Configuration for the simplified attention validation experiment."""

    seed: int = 42
    device: str = "auto"
    output_dir: str = "runs/stage3_simplified_attention"
    alpha_mode: str = "constant"
    train_length: int = 10
    train_lengths: tuple[int, ...] = ()
    target_position_mode: str = "fixed_start"
    target_token_count: int = 1
    non_target_token_count: int = 1
    non_target_sampling: str = "uniform"
    train_examples: int = 2_000
    val_examples: int = 500
    test_examples: int = 50
    eval_chunk_examples: int = DEFAULT_EVAL_CHUNK_EXAMPLES
    eval_sampling_mode: str = DEFAULT_EVAL_SAMPLING_MODE
    eval_lengths: tuple[int, ...] = (10, 100, 1000, 10000, 100000, 1000000, 5000000, 10000000)
    batch_size: int = 64
    eval_batch_size: int = 16
    epochs: int = 200
    max_train_steps: int | None = None
    learning_rate: float = 3e-3
    weight_decay: float = 0.0
    d_head: int = 2
    alpha_log_scale_init: float = -5.0


def project_dir() -> Path:
    """Return the infinite_generalization project directory."""

    return Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=Stage3Config.seed)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=Stage3Config.device)
    parser.add_argument("--output-dir", type=str, default=Stage3Config.output_dir)
    parser.add_argument(
        "--alpha-mode",
        choices=("constant", "log", "learned_log"),
        default=Stage3Config.alpha_mode,
    )
    parser.add_argument("--train-length", type=int, default=Stage3Config.train_length)
    parser.add_argument(
        "--train-lengths",
        type=int,
        nargs="+",
        default=None,
        help="Training lengths. If omitted, --train-length is used.",
    )
    parser.add_argument(
        "--target-position-mode",
        choices=("fixed_start", "nonfinal_random"),
        default=Stage3Config.target_position_mode,
        help="Positive target placement mode.",
    )
    parser.add_argument(
        "--target-token-count",
        type=int,
        default=Stage3Config.target_token_count,
        help="Number of target token types. Token ids are 0 through this value minus 1.",
    )
    parser.add_argument(
        "--non-target-token-count",
        type=int,
        default=Stage3Config.non_target_token_count,
        help="Number of non-target token types after the target token id range.",
    )
    parser.add_argument(
        "--non-target-sampling",
        choices=("uniform",),
        default=Stage3Config.non_target_sampling,
        help="Sampling distribution for non-target token positions.",
    )
    parser.add_argument("--train-examples", type=int, default=Stage3Config.train_examples)
    parser.add_argument("--val-examples", type=int, default=Stage3Config.val_examples)
    parser.add_argument("--test-examples", type=int, default=Stage3Config.test_examples)
    parser.add_argument(
        "--eval-chunk-examples",
        type=int,
        default=Stage3Config.eval_chunk_examples,
        help="Maximum number of evaluation examples generated at once.",
    )
    parser.add_argument(
        "--eval-sampling-mode",
        choices=("random", "stratified"),
        default=Stage3Config.eval_sampling_mode,
        help="Evaluation sampling mode.",
    )
    parser.add_argument(
        "--eval-lengths",
        type=int,
        nargs="+",
        default=list(Stage3Config.eval_lengths),
        help="Evaluation lengths, e.g. --eval-lengths 10 100 1000.",
    )
    parser.add_argument("--batch-size", type=int, default=Stage3Config.batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=Stage3Config.eval_batch_size)
    parser.add_argument("--epochs", type=int, default=Stage3Config.epochs)
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=Stage3Config.max_train_steps,
        help="Optional optimizer update budget. Overrides epoch-limited training when set.",
    )
    parser.add_argument("--learning-rate", type=float, default=Stage3Config.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=Stage3Config.weight_decay)
    parser.add_argument("--d-head", type=int, default=Stage3Config.d_head)
    parser.add_argument(
        "--alpha-log-scale-init",
        type=float,
        default=Stage3Config.alpha_log_scale_init,
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny fast configuration that verifies the pipeline.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Stage3Config:
    """Build the experiment config, with tiny overrides for smoke tests."""

    output_dir = args.output_dir
    if args.smoke_test and output_dir == Stage3Config.output_dir:
        output_dir = "runs/stage3_simplified_attention_smoke"

    train_lengths = tuple(args.train_lengths) if args.train_lengths else (args.train_length,)
    if not train_lengths:
        raise ValueError("At least one training length is required.")
    if any(length < 2 for length in train_lengths):
        raise ValueError("All training lengths must be at least 2.")
    if args.max_train_steps is not None and args.max_train_steps < 1:
        raise ValueError("--max-train-steps must be positive when provided.")
    if args.target_position_mode not in {"fixed_start", "nonfinal_random"}:
        raise ValueError(f"Unsupported target position mode: {args.target_position_mode}")
    if args.target_token_count < 1:
        raise ValueError("--target-token-count must be at least 1.")
    if args.non_target_token_count < 1:
        raise ValueError("--non-target-token-count must be at least 1.")
    if args.non_target_sampling != "uniform":
        raise ValueError(f"Unsupported non-target sampling: {args.non_target_sampling}")
    if args.test_examples < 1:
        raise ValueError("--test-examples must be at least 1.")
    if args.eval_chunk_examples < 1:
        raise ValueError("--eval-chunk-examples must be at least 1.")
    if args.eval_sampling_mode not in {"random", "stratified"}:
        raise ValueError(f"Unsupported eval sampling mode: {args.eval_sampling_mode}")

    config = Stage3Config(
        seed=args.seed,
        device=args.device,
        output_dir=output_dir,
        alpha_mode=args.alpha_mode,
        train_length=args.train_length,
        train_lengths=train_lengths,
        target_position_mode=args.target_position_mode,
        target_token_count=args.target_token_count,
        non_target_token_count=args.non_target_token_count,
        non_target_sampling=args.non_target_sampling,
        train_examples=args.train_examples,
        val_examples=args.val_examples,
        test_examples=args.test_examples,
        eval_chunk_examples=args.eval_chunk_examples,
        eval_sampling_mode=args.eval_sampling_mode,
        eval_lengths=tuple(args.eval_lengths),
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        max_train_steps=args.max_train_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        d_head=args.d_head,
        alpha_log_scale_init=args.alpha_log_scale_init,
    )

    if not args.smoke_test:
        return config

    return Stage3Config(
        seed=config.seed,
        device=config.device,
        output_dir=config.output_dir,
        alpha_mode=config.alpha_mode,
        train_length=10,
        train_lengths=config.train_lengths,
        target_position_mode=config.target_position_mode,
        target_token_count=config.target_token_count,
        non_target_token_count=config.non_target_token_count,
        non_target_sampling=config.non_target_sampling,
        train_examples=64,
        val_examples=32,
        test_examples=config.test_examples,
        eval_chunk_examples=config.eval_chunk_examples,
        eval_sampling_mode=config.eval_sampling_mode,
        eval_lengths=(10, 20),
        batch_size=16,
        eval_batch_size=20,
        epochs=2,
        max_train_steps=config.max_train_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        d_head=config.d_head,
        alpha_log_scale_init=config.alpha_log_scale_init,
    )


def set_reproducibility(seed: int) -> None:
    """Set deterministic seeds for Python and PyTorch."""

    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name: str) -> torch.device:
    """Resolve a user-facing device string."""

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return torch.device(name)


def unpack_batch(batch: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return tokens and labels from a Stage 3 batch."""

    return batch[0], batch[1]


def resolved_train_lengths(config: Stage3Config) -> tuple[int, ...]:
    """Return the active training lengths, preserving backward compatibility."""

    return config.train_lengths if config.train_lengths else (config.train_length,)


def run_epoch(
    model: SimplifiedLastQueryAttentionClassifier,
    loader: DataLoader,
    *,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, dict[str, float]]:
    """Run one training or evaluation epoch."""

    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_examples = 0
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch in loader:
        tokens, labels = unpack_batch(batch)
        tokens = tokens.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(is_training):
            logits = model(tokens)
            loss = criterion(logits, labels)

        if is_training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())

    logits_cpu = torch.cat(all_logits)
    labels_cpu = torch.cat(all_labels)
    return total_loss / total_examples, binary_accuracy(logits_cpu, labels_cpu)


def run_loaders_once(
    model: SimplifiedLastQueryAttentionClassifier,
    loaders: list[DataLoader],
    *,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_steps: int | None = None,
    batch_shuffle_seed: int | None = None,
    training_observer: Callable[
        [SimplifiedLastQueryAttentionClassifier, torch.Tensor | None, torch.Tensor | None], None
    ] | None = None,
    update_observer: object | None = None,
) -> tuple[float, dict[str, float], int]:
    """Run one pass over length-specific loaders.

    Returns the loss, accuracy metrics, and number of optimizer updates performed.
    A passive observer can inspect completed training updates; it must not mutate
    model state or consume RNG if identical training behavior is required.
    """

    is_training = optimizer is not None
    model.train(is_training)

    batches = [batch for loader in loaders for batch in loader]
    if batch_shuffle_seed is not None:
        random.Random(batch_shuffle_seed).shuffle(batches)

    total_loss = 0.0
    total_examples = 0
    update_count = 0
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch in batches:
        if is_training and max_steps is not None and update_count >= max_steps:
            break

        tokens, labels = unpack_batch(batch)
        tokens = tokens.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(is_training):
            logits = model(tokens)
            loss = criterion(logits, labels)

        if is_training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if update_observer is not None:
                update_observer.before_step(model, tokens, labels, loss, optimizer)
            optimizer.step()
            if update_observer is not None:
                update_observer.after_step(model, tokens, labels, loss, optimizer)
            update_count += 1

        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())

        if is_training and training_observer is not None:
            training_observer(model, tokens.detach(), labels.detach())

    if total_examples == 0:
        return float("nan"), {"accuracy": float("nan"), "positive_accuracy": float("nan"), "negative_accuracy": float("nan")}, update_count

    logits_cpu = torch.cat(all_logits)
    labels_cpu = torch.cat(all_labels)
    return total_loss / total_examples, binary_accuracy(logits_cpu, labels_cpu), update_count


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dictionaries to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON data."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as json_file:
        json.dump(data, json_file, indent=2)


def save_model_checkpoint(
    path: Path,
    *,
    model: SimplifiedLastQueryAttentionClassifier,
    config: Stage3Config,
    optimizer_updates: int,
) -> None:
    """Save a trained Stage 3 model checkpoint for mechanism analysis."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "d_head": config.d_head,
            "alpha_mode": config.alpha_mode,
            "alpha_log_scale_init": config.alpha_log_scale_init,
            "train_length": config.train_length,
            "train_lengths": list(resolved_train_lengths(config)),
            "optimizer_updates": optimizer_updates,
            "target_token_id": TARGET_TOKEN_ID,
            "target_token_count": config.target_token_count,
            "target_token_ids": target_token_ids(config.target_token_count),
            "non_target_token_id": first_non_target_token_id(config.target_token_count),
            "non_target_token_count": config.non_target_token_count,
            "non_target_token_ids": non_target_token_ids(
                config.target_token_count,
                config.non_target_token_count,
            ),
            "non_target_sampling": config.non_target_sampling,
            "target_position_mode": config.target_position_mode,
            "final_target_allowed": False,
        },
        path,
    )


def write_figures(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    """Write diagnostic figures when matplotlib is available."""

    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipped Stage 3 figures.")
        return

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    lengths = [int(row["length"]) for row in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(
        lengths,
        [float(row["mean_empirical_target_attention"]) for row in rows],
        marker="o",
        label="empirical target attention",
    )
    ax.plot(
        lengths,
        [float(row["mean_theory_target_attention_using_empirical_delta"]) for row in rows],
        marker="s",
        label="theory using empirical delta",
    )
    if "mean_generalized_theory_target_attention" in rows[0]:
        ax.plot(
            lengths,
            [float(row["mean_generalized_theory_target_attention"]) for row in rows],
            marker="D",
            label="generalized theory",
        )
    ax.plot(
        lengths,
        [float(row["mean_theory_target_attention_using_train_delta"]) for row in rows],
        marker="^",
        label="theory using train delta",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Sequence length")
    ax.set_ylabel("Target attention mass")
    ax.set_title("Stage 3 theory vs empirical attention")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(figure_dir / "stage3_theory_vs_empirical_attention.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(lengths, [float(row["mean_delta"]) for row in rows], marker="o")
    ax.set_xscale("log")
    ax.set_xlabel("Sequence length")
    ax.set_ylabel("Measured margin delta")
    ax.set_title("Stage 3 measured margin by length")
    ax.grid(True, alpha=0.25)
    fig.savefig(figure_dir / "stage3_delta_by_length.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(lengths, [float(row["std_non_target_scores"]) for row in rows], marker="o")
    ax.set_xscale("log")
    ax.set_xlabel("Sequence length")
    ax.set_ylabel("Mean non-target score std")
    ax.set_title("Stage 3 non-target score variation")
    ax.grid(True, alpha=0.25)
    fig.savefig(figure_dir / "stage3_non_target_score_std.png", bbox_inches="tight")
    plt.close(fig)

    fig, (ax_acc, ax_logit) = plt.subplots(2, 1, figsize=(7.2, 7.0), sharex=True)
    ax_acc.plot(lengths, [float(row["accuracy"]) for row in rows], marker="o", label="overall")
    ax_acc.plot(
        lengths,
        [float(row["positive_accuracy"]) for row in rows],
        marker="s",
        label="positive",
    )
    ax_acc.plot(
        lengths,
        [float(row["negative_accuracy"]) for row in rows],
        marker="^",
        label="negative",
    )
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(-0.03, 1.03)
    ax_acc.grid(True, alpha=0.25)
    ax_acc.legend()

    ax_logit.plot(
        lengths,
        [float(row["mean_logit_positive"]) for row in rows],
        marker="o",
        label="positive logit",
    )
    ax_logit.plot(
        lengths,
        [float(row["mean_logit_negative"]) for row in rows],
        marker="s",
        label="negative logit",
    )
    ax_logit.axhline(0.0, color="black", linewidth=1)
    ax_logit.set_xscale("log")
    ax_logit.set_xlabel("Sequence length")
    ax_logit.set_ylabel("Mean logit")
    ax_logit.grid(True, alpha=0.25)
    ax_logit.legend()
    fig.savefig(figure_dir / "stage3_accuracy_and_logits.png", bbox_inches="tight")
    plt.close(fig)


def train_model(
    config: Stage3Config,
    *,
    device: torch.device,
    output_dir: Path,
    training_observer: Callable[
        [SimplifiedLastQueryAttentionClassifier, torch.Tensor | None, torch.Tensor | None], None
    ] | None = None,
    update_observer: object | None = None,
    initial_state_transform: Callable[[SimplifiedLastQueryAttentionClassifier], None] | None = None,
    epoch_observer: Callable[..., None] | None = None,
) -> tuple[SimplifiedLastQueryAttentionClassifier, int]:
    """Train the model, optionally observing initialization and completed updates.

    The observer receives (model, None, None) at initialization, then the model,
    detached tokens and labels after each optimizer update. Validation does not
    notify the observer. Omitting it preserves the original training path.
    An explicit transform runs before the initial observation and optimizer creation.
    An optional epoch observer runs after validation and history recording.
    """

    train_lengths = resolved_train_lengths(config)
    train_loaders = make_multilength_loaders(
        lengths=train_lengths,
        examples_per_length=config.train_examples,
        target_position_mode=config.target_position_mode,
        target_token_count=config.target_token_count,
        non_target_token_count=config.non_target_token_count,
        non_target_sampling=config.non_target_sampling,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.seed + 1,
    )
    val_loaders = make_multilength_loaders(
        lengths=train_lengths,
        examples_per_length=config.val_examples,
        target_position_mode=config.target_position_mode,
        target_token_count=config.target_token_count,
        non_target_token_count=config.non_target_token_count,
        non_target_sampling=config.non_target_sampling,
        batch_size=config.eval_batch_size,
        shuffle=False,
        seed=config.seed + 2,
    )

    model = SimplifiedLastQueryAttentionClassifier(
        d_head=config.d_head,
        alpha_mode=config.alpha_mode,
        alpha_log_scale_init=config.alpha_log_scale_init,
        target_token_count=config.target_token_count,
        non_target_token_count=config.non_target_token_count,
    ).to(device)
    if initial_state_transform is not None:
        initial_state_transform(model)
    if training_observer is not None:
        # Observe initialization and completed updates without changing the default path.
        training_observer(model, None, None)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history_rows: list[dict[str, float | int | str]] = []
    optimizer_updates = 0
    epoch = 0
    while True:
        if config.max_train_steps is None and epoch >= config.epochs:
            break
        if config.max_train_steps is not None and optimizer_updates >= config.max_train_steps:
            break

        epoch += 1
        remaining_steps = (
            None
            if config.max_train_steps is None
            else config.max_train_steps - optimizer_updates
        )
        train_loss, train_metrics, updates_this_epoch = run_loaders_once(
            model,
            train_loaders,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            max_steps=remaining_steps,
            batch_shuffle_seed=config.seed + 20_000 + epoch,
            training_observer=training_observer,
            update_observer=update_observer,
        )
        optimizer_updates += updates_this_epoch
        val_loss, val_metrics, _ = run_loaders_once(
            model,
            val_loaders,
            criterion=criterion,
            device=device,
            optimizer=None,
        )
        history_rows.append(
            {
                "epoch": epoch,
                "optimizer_updates": optimizer_updates,
                "updates_this_epoch": updates_this_epoch,
                "train_loss": train_loss,
                "train_accuracy": train_metrics["accuracy"],
                "train_positive_accuracy": train_metrics["positive_accuracy"],
                "train_negative_accuracy": train_metrics["negative_accuracy"],
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_positive_accuracy": val_metrics["positive_accuracy"],
                "val_negative_accuracy": val_metrics["negative_accuracy"],
            }
        )

        if epoch_observer is not None:
            epoch_observer(model, optimizer, train_loaders, val_loaders,
                           epoch, optimizer_updates, history_rows)

    write_csv(output_dir / "train_history.csv", history_rows)
    return model, optimizer_updates


def main() -> None:
    """Run the Stage 3 simplified attention experiment."""

    args = parse_args()
    config = build_config(args)
    set_reproducibility(config.seed)
    device = resolve_device(config.device)
    output_dir = project_dir() / config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    train_lengths = resolved_train_lengths(config)

    model, optimizer_updates = train_model(config, device=device, output_dir=output_dir)
    save_model_checkpoint(
        output_dir / "model.pt",
        model=model,
        config=config,
        optimizer_updates=optimizer_updates,
    )
    write_json(
        output_dir / "config.json",
        {
            **asdict(config),
            "eval_lengths": list(config.eval_lengths),
            "train_lengths": list(train_lengths),
            "train_length_count": len(train_lengths),
            "examples_per_train_length": config.train_examples,
            "optimizer_updates": optimizer_updates,
            "resolved_device": str(device),
            "target_token_id": TARGET_TOKEN_ID,
            "target_token_count": config.target_token_count,
            "target_token_ids": target_token_ids(config.target_token_count),
            "non_target_token_id": first_non_target_token_id(config.target_token_count),
            "non_target_token_count": config.non_target_token_count,
            "non_target_token_ids": non_target_token_ids(
                config.target_token_count,
                config.non_target_token_count,
            ),
            "non_target_sampling": config.non_target_sampling,
            "target_position_mode": config.target_position_mode,
            "final_target_allowed": False,
        },
    )

    evaluation_results = [
        evaluate_length(
            model,
            length=length,
            examples=config.test_examples,
            eval_chunk_examples=config.eval_chunk_examples,
            eval_sampling_mode=config.eval_sampling_mode,
            batch_size=config.eval_batch_size,
            seed=config.seed + 10_000 + length,
            target_position_mode=config.target_position_mode,
            target_token_count=config.target_token_count,
            non_target_token_count=config.non_target_token_count,
            non_target_sampling=config.non_target_sampling,
            device=device,
        )
        for length in config.eval_lengths
    ]
    rows = [row for row, _, _, _ in evaluation_results]
    target_position_rows = [
        position_row
        for _, position_rows, _, _ in evaluation_results
        for position_row in position_rows
    ]
    non_target_type_rows = [
        type_row
        for _, _, type_rows, _ in evaluation_results
        for type_row in type_rows
    ]
    target_type_rows = [
        type_row
        for _, _, _, type_rows in evaluation_results
        for type_row in type_rows
    ]
    add_train_delta_theory(rows, train_length=train_lengths[0])
    for row in rows:
        row["train_lengths"] = " ".join(str(length) for length in train_lengths)
        row["train_length_count"] = len(train_lengths)
        row["optimizer_updates"] = optimizer_updates
        row["examples_per_train_length"] = config.train_examples
        row["final_target_allowed"] = False
    for row in target_position_rows:
        row["train_lengths"] = " ".join(str(length) for length in train_lengths)
        row["train_length_count"] = len(train_lengths)
        row["optimizer_updates"] = optimizer_updates
        row["examples_per_train_length"] = config.train_examples
        row["final_target_allowed"] = False
    for row in non_target_type_rows:
        row["train_lengths"] = " ".join(str(length) for length in train_lengths)
        row["train_length_count"] = len(train_lengths)
        row["optimizer_updates"] = optimizer_updates
        row["examples_per_train_length"] = config.train_examples
        row["final_target_allowed"] = False
    for row in target_type_rows:
        row["train_lengths"] = " ".join(str(length) for length in train_lengths)
        row["train_length_count"] = len(train_lengths)
        row["optimizer_updates"] = optimizer_updates
        row["examples_per_train_length"] = config.train_examples
        row["final_target_allowed"] = False
    write_csv(output_dir / "metrics_by_length.csv", rows)
    if target_position_rows:
        write_csv(output_dir / "target_position_metrics.csv", target_position_rows)
    if non_target_type_rows:
        write_csv(output_dir / "non_target_type_metrics.csv", non_target_type_rows)
    if target_type_rows:
        write_csv(output_dir / "target_type_metrics.csv", target_type_rows)
    write_figures(output_dir, rows)

    print(f"Wrote outputs to: {output_dir}")


if __name__ == "__main__":
    main()
