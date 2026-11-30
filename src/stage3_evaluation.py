"""Evaluate the Stage 3 binary detector across input lengths and diagnostic slices."""

from __future__ import annotations

import math

import torch

if __package__:
    from .stage3_data import (
        iter_eval_batches,
        non_target_token_ids,
        target_position_bucket,
        target_token_ids,
    )
    from .stage3_model import SimplifiedLastQueryAttentionClassifier
else:
    from stage3_data import (
        iter_eval_batches,
        non_target_token_ids,
        target_position_bucket,
        target_token_ids,
    )
    from stage3_model import SimplifiedLastQueryAttentionClassifier


DEFAULT_EVAL_CHUNK_EXAMPLES = 50
DEFAULT_EVAL_SAMPLING_MODE = "random"


def target_attention_theory(
    *,
    length: int,
    alpha: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    """Compute theoretical target attention mass from length, alpha, and margin."""

    log_non_target_count = math.log(length - 1)
    return torch.sigmoid(alpha * delta - log_non_target_count)


def generalized_target_attention_theory(
    *,
    alpha: torch.Tensor,
    margins: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Compute target attention with multiple non-target score margins."""

    denominator_terms = counts.to(dtype=torch.float32) * torch.exp(-alpha.unsqueeze(1) * margins)
    return 1.0 / (1.0 + denominator_terms.sum(dim=1))


def binary_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Compute overall, positive, and negative accuracy."""

    predictions = (logits >= 0).float()
    correct = predictions.eq(labels)
    positive_mask = labels.eq(1)
    negative_mask = labels.eq(0)
    return {
        "accuracy": correct.float().mean().item(),
        "positive_accuracy": (
            correct[positive_mask].float().mean().item() if positive_mask.any() else float("nan")
        ),
        "negative_accuracy": (
            correct[negative_mask].float().mean().item() if negative_mask.any() else float("nan")
        ),
    }


def mean_or_nan(values: torch.Tensor) -> float:
    """Return a tensor mean or NaN for empty tensors."""

    return values.mean().item() if values.numel() else float("nan")


def summarize_position_buckets(
    *,
    length: int,
    target_position_mode: str,
    target_positions: torch.Tensor,
    positive_correct: torch.Tensor,
    target_attentions: torch.Tensor,
    deltas: torch.Tensor,
    non_target_stds: torch.Tensor,
) -> list[dict[str, float | int | str]]:
    """Summarize positive examples by target-position bucket."""

    rows: list[dict[str, float | int | str]] = []
    buckets = [target_position_bucket(int(position), length) for position in target_positions]
    for bucket in ("beginning", "middle", "end_nonfinal"):
        mask = torch.tensor([value == bucket for value in buckets], dtype=torch.bool)
        if not mask.any():
            continue
        positions = target_positions[mask]
        rows.append(
            {
                "length": length,
                "target_position_mode": target_position_mode,
                "bucket": bucket,
                "positive_examples": int(mask.sum().item()),
                "positive_accuracy": positive_correct[mask].float().mean().item(),
                "mean_empirical_target_attention": target_attentions[mask].mean().item(),
                "mean_delta": deltas[mask].mean().item(),
                "mean_non_target_score_std": non_target_stds[mask].mean().item(),
                "min_target_position": int(positions.min().item()),
                "max_target_position": int(positions.max().item()),
                "final_target_count": int(positions.eq(length - 1).sum().item()),
            }
        )
    return rows


@torch.no_grad()
def evaluate_length(
    model: SimplifiedLastQueryAttentionClassifier,
    *,
    length: int,
    examples: int,
    batch_size: int,
    seed: int,
    target_position_mode: str,
    target_token_count: int,
    non_target_token_count: int,
    non_target_sampling: str,
    device: torch.device,
    eval_chunk_examples: int = DEFAULT_EVAL_CHUNK_EXAMPLES,
    eval_sampling_mode: str = DEFAULT_EVAL_SAMPLING_MODE,
) -> tuple[
    dict[str, float | int | str],
    list[dict[str, float | int | str]],
    list[dict[str, float | int | str]],
    list[dict[str, float | int | str]],
]:
    """Evaluate one length and collect mechanism metrics."""

    if examples < 1:
        raise ValueError("examples must be at least 1.")
    if eval_chunk_examples < 1:
        raise ValueError("eval_chunk_examples must be at least 1.")
    if eval_sampling_mode not in {"random", "stratified"}:
        raise ValueError(f"Unsupported eval_sampling_mode: {eval_sampling_mode}")

    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    positive_logits: list[torch.Tensor] = []
    positive_probabilities: list[torch.Tensor] = []
    negative_logits: list[torch.Tensor] = []
    negative_probabilities: list[torch.Tensor] = []
    target_scores: list[torch.Tensor] = []
    non_target_means: list[torch.Tensor] = []
    deltas: list[torch.Tensor] = []
    non_target_stds: list[torch.Tensor] = []
    min_margins: list[torch.Tensor] = []
    max_non_target_scores: list[torch.Tensor] = []
    non_target_type_score_stds: list[torch.Tensor] = []
    empirical_attentions: list[torch.Tensor] = []
    empirical_theory_attentions: list[torch.Tensor] = []
    generalized_theory_attentions: list[torch.Tensor] = []
    alpha_values: list[torch.Tensor] = []
    positive_target_positions: list[torch.Tensor] = []
    positive_target_ids: list[torch.Tensor] = []
    positive_final_query_ids: list[torch.Tensor] = []
    positive_correct_values: list[torch.Tensor] = []
    per_type_values: dict[int, dict[str, list[torch.Tensor]]] = {
        token_id: {
            "counts": [],
            "scores": [],
            "margins": [],
            "denominator_contributions": [],
            "denominator_fractions": [],
        }
        for token_id in non_target_token_ids(target_token_count, non_target_token_count)
    }
    per_target_type_values: dict[tuple[int, int], dict[str, list[torch.Tensor]]] = {
        (final_query_id, target_id): {
            "correct": [],
            "target_scores": [],
            "target_attentions": [],
            "min_margins": [],
        }
        for final_query_id in non_target_token_ids(target_token_count, non_target_token_count)
        for target_id in target_token_ids(target_token_count)
    }

    for tokens, batch_labels, batch_target_positions, batch_target_ids in iter_eval_batches(
        length=length,
        examples=examples,
        eval_chunk_examples=eval_chunk_examples,
        batch_size=batch_size,
        seed=seed,
        target_position_mode=target_position_mode,
        target_token_count=target_token_count,
        non_target_token_count=non_target_token_count,
        non_target_sampling=non_target_sampling,
        eval_sampling_mode=eval_sampling_mode,
    ):
        tokens = tokens.to(device)
        batch_labels = batch_labels.to(device)
        batch_target_positions = batch_target_positions.to(device)
        batch_target_ids = batch_target_ids.to(device)
        logits, details = model(tokens, return_details=True)
        probabilities = torch.sigmoid(logits)

        all_logits.append(logits.cpu())
        all_labels.append(batch_labels.cpu())

        positive_mask = batch_labels.eq(1)
        negative_mask = batch_labels.eq(0)

        positive_logits.append(logits[positive_mask].cpu())
        positive_probabilities.append(probabilities[positive_mask].cpu())
        negative_logits.append(logits[negative_mask].cpu())
        negative_probabilities.append(probabilities[negative_mask].cpu())

        if positive_mask.any():
            raw_scores = details["raw_scores"][positive_mask]
            attention_weights = details["attention_weights"][positive_mask]
            positive_tokens = tokens[positive_mask]
            alpha = details["alpha"][positive_mask]
            last_query = details["last_query"][positive_mask]
            target_position = batch_target_positions[positive_mask]
            target_id = batch_target_ids[positive_mask]
            final_query_id = positive_tokens[:, -1]
            if target_position.eq(length - 1).any():
                raise RuntimeError("Positive examples must not place the target at final position.")
            if target_id.lt(0).any() or target_id.ge(target_token_count).any():
                raise RuntimeError("Positive examples must have valid target token ids.")
            if final_query_id.lt(target_token_count).any():
                raise RuntimeError("Final query token must be non-target in Stage 3 evaluation.")
            target_score = raw_scores.gather(1, target_position.unsqueeze(1)).squeeze(1)
            non_target_mask = torch.ones_like(raw_scores, dtype=torch.bool)
            non_target_mask.scatter_(1, target_position.unsqueeze(1), False)
            non_target_scores = raw_scores[non_target_mask].view(
                raw_scores.shape[0],
                length - 1,
            )
            non_target_mean = non_target_scores.mean(dim=1)
            delta = target_score - non_target_mean
            non_target_token_id_tensor = torch.tensor(
                non_target_token_ids(target_token_count, non_target_token_count),
                device=device,
                dtype=torch.long,
            )
            non_target_type_keys = model.key_vectors_for_token_ids(non_target_token_id_tensor)
            non_target_type_scores = (
                torch.einsum("bd,kd->bk", last_query, non_target_type_keys)
                / math.sqrt(model.d_head)
            )
            non_target_type_counts = torch.stack(
                [
                    positive_tokens.eq(token_id).sum(dim=1)
                    for token_id in non_target_token_id_tensor.tolist()
                ],
                dim=1,
            )
            type_margins = target_score.unsqueeze(1) - non_target_type_scores
            denominator_contributions = non_target_type_counts.to(dtype=torch.float32) * torch.exp(
                -alpha.unsqueeze(1) * type_margins
            )
            denominator_sum = denominator_contributions.sum(dim=1)
            denominator_fractions = denominator_contributions / denominator_sum.clamp_min(
                1e-30
            ).unsqueeze(1)
            empirical_attention = attention_weights.gather(
                1,
                target_position.unsqueeze(1),
            ).squeeze(1)
            theory_attention = target_attention_theory(
                length=length,
                alpha=alpha,
                delta=delta,
            )
            generalized_theory_attention = generalized_target_attention_theory(
                alpha=alpha,
                margins=type_margins,
                counts=non_target_type_counts,
            )

            target_scores.append(target_score.cpu())
            non_target_means.append(non_target_mean.cpu())
            deltas.append(delta.cpu())
            non_target_stds.append(non_target_scores.std(dim=1, unbiased=False).cpu())
            min_margins.append(type_margins.min(dim=1).values.cpu())
            max_non_target_scores.append(non_target_type_scores.max(dim=1).values.cpu())
            non_target_type_score_stds.append(
                non_target_type_scores.std(dim=1, unbiased=False).cpu()
            )
            empirical_attentions.append(empirical_attention.cpu())
            empirical_theory_attentions.append(theory_attention.cpu())
            generalized_theory_attentions.append(generalized_theory_attention.cpu())
            alpha_values.append(alpha.cpu())
            positive_target_positions.append(target_position.cpu())
            positive_target_ids.append(target_id.cpu())
            positive_final_query_ids.append(final_query_id.cpu())
            positive_correct_values.append(logits[positive_mask].ge(0).cpu())
            positive_correct = logits[positive_mask].ge(0)
            for column_index, token_id in enumerate(non_target_token_id_tensor.tolist()):
                per_type_values[token_id]["counts"].append(
                    non_target_type_counts[:, column_index].cpu()
                )
                per_type_values[token_id]["scores"].append(
                    non_target_type_scores[:, column_index].cpu()
                )
                per_type_values[token_id]["margins"].append(type_margins[:, column_index].cpu())
                per_type_values[token_id]["denominator_contributions"].append(
                    denominator_contributions[:, column_index].cpu()
                )
                per_type_values[token_id]["denominator_fractions"].append(
                    denominator_fractions[:, column_index].cpu()
                )
            for final_query_value in non_target_token_id_tensor.tolist():
                final_query_mask = final_query_id.eq(final_query_value)
                if not final_query_mask.any():
                    continue
                for target_value in range(target_token_count):
                    group_mask = final_query_mask & target_id.eq(target_value)
                    if not group_mask.any():
                        continue
                    key = (final_query_value, target_value)
                    per_target_type_values[key]["correct"].append(
                        positive_correct[group_mask].cpu()
                    )
                    per_target_type_values[key]["target_scores"].append(
                        target_score[group_mask].cpu()
                    )
                    per_target_type_values[key]["target_attentions"].append(
                        empirical_attention[group_mask].cpu()
                    )
                    per_target_type_values[key]["min_margins"].append(
                        type_margins.min(dim=1).values[group_mask].cpu()
                    )

    logits_cpu = torch.cat(all_logits)
    labels_cpu = torch.cat(all_labels)
    metrics = binary_accuracy(logits_cpu, labels_cpu)

    positive_logits_cpu = torch.cat(positive_logits)
    positive_probabilities_cpu = torch.cat(positive_probabilities)
    negative_logits_cpu = torch.cat(negative_logits)
    negative_probabilities_cpu = torch.cat(negative_probabilities)
    target_scores_cpu = torch.cat(target_scores)
    non_target_means_cpu = torch.cat(non_target_means)
    deltas_cpu = torch.cat(deltas)
    non_target_stds_cpu = torch.cat(non_target_stds)
    min_margins_cpu = torch.cat(min_margins)
    max_non_target_scores_cpu = torch.cat(max_non_target_scores)
    non_target_type_score_stds_cpu = torch.cat(non_target_type_score_stds)
    empirical_attentions_cpu = torch.cat(empirical_attentions)
    empirical_theory_attentions_cpu = torch.cat(empirical_theory_attentions)
    generalized_theory_attentions_cpu = torch.cat(generalized_theory_attentions)
    alpha_values_cpu = torch.cat(alpha_values)
    positive_target_positions_cpu = torch.cat(positive_target_positions)
    positive_target_ids_cpu = torch.cat(positive_target_ids)
    positive_final_query_ids_cpu = torch.cat(positive_final_query_ids)
    positive_correct_cpu = torch.cat(positive_correct_values)

    attention_abs_error = (empirical_attentions_cpu - empirical_theory_attentions_cpu).abs()
    generalized_attention_abs_error = (
        empirical_attentions_cpu - generalized_theory_attentions_cpu
    ).abs()
    classifier_weight = model.classifier.weight.detach().cpu().squeeze(0)
    learned_alpha_coefficient = model.learned_alpha_coefficient()

    row = {
        "length": length,
        "split": "test",
        "alpha_mode": model.alpha_mode,
        "target_position_mode": target_position_mode,
        "target_token_count": target_token_count,
        "non_target_token_count": non_target_token_count,
        "non_target_sampling": non_target_sampling,
        "test_examples": examples,
        "eval_chunk_examples": eval_chunk_examples,
        "eval_sampling_mode": eval_sampling_mode,
        "positive_examples": int(labels_cpu.eq(1).sum().item()),
        "negative_examples": int(labels_cpu.eq(0).sum().item()),
        "alpha_value": alpha_values_cpu.mean().item(),
        "accuracy": metrics["accuracy"],
        "positive_accuracy": metrics["positive_accuracy"],
        "negative_accuracy": metrics["negative_accuracy"],
        "mean_logit_positive": mean_or_nan(positive_logits_cpu),
        "mean_logit_negative": mean_or_nan(negative_logits_cpu),
        "mean_probability_positive": mean_or_nan(positive_probabilities_cpu),
        "mean_probability_negative": mean_or_nan(negative_probabilities_cpu),
        "mean_target_score_a": mean_or_nan(target_scores_cpu),
        "mean_non_target_score_b": mean_or_nan(non_target_means_cpu),
        "mean_delta": mean_or_nan(deltas_cpu),
        "std_non_target_scores": mean_or_nan(non_target_stds_cpu),
        "mean_min_margin_delta": mean_or_nan(min_margins_cpu),
        "min_margin_delta": min_margins_cpu.min().item(),
        "mean_max_non_target_score": mean_or_nan(max_non_target_scores_cpu),
        "mean_non_target_type_score_std": mean_or_nan(non_target_type_score_stds_cpu),
        "mean_empirical_target_attention": mean_or_nan(empirical_attentions_cpu),
        "mean_theory_target_attention_using_empirical_delta": mean_or_nan(
            empirical_theory_attentions_cpu
        ),
        "mean_generalized_theory_target_attention": mean_or_nan(
            generalized_theory_attentions_cpu
        ),
        "mean_theory_target_attention_using_train_delta": float("nan"),
        "mean_attention_absolute_error_empirical_vs_theory": mean_or_nan(attention_abs_error),
        "mean_attention_absolute_error_empirical_vs_generalized_theory": mean_or_nan(
            generalized_attention_abs_error
        ),
        "learned_alpha_coefficient": learned_alpha_coefficient,
        "learned_log_c_delta_min_mean": (
            learned_alpha_coefficient * mean_or_nan(min_margins_cpu)
            if model.alpha_mode == "learned_log"
            else float("nan")
        ),
        "learned_log_c_delta_min_worst": (
            learned_alpha_coefficient * min_margins_cpu.min().item()
            if model.alpha_mode == "learned_log"
            else float("nan")
        ),
        "classifier_weight_target_coord": classifier_weight[0].item(),
        "classifier_weight_non_target_coord": classifier_weight[1].item(),
        "classifier_bias": model.classifier.bias.detach().cpu().item(),
    }
    position_rows = summarize_position_buckets(
        length=length,
        target_position_mode=target_position_mode,
        target_positions=positive_target_positions_cpu,
        positive_correct=positive_correct_cpu,
        target_attentions=empirical_attentions_cpu,
        deltas=deltas_cpu,
        non_target_stds=non_target_stds_cpu,
    )
    for position_row in position_rows:
        position_row.update(
            {
                "split": "test",
                "alpha_mode": model.alpha_mode,
                "target_token_count": target_token_count,
                "non_target_token_count": non_target_token_count,
                "non_target_sampling": non_target_sampling,
                "test_examples": examples,
                "eval_chunk_examples": eval_chunk_examples,
                "eval_sampling_mode": eval_sampling_mode,
            }
        )
    non_target_type_rows = []
    for token_id, values in per_type_values.items():
        counts = torch.cat(values["counts"])
        scores = torch.cat(values["scores"])
        margins = torch.cat(values["margins"])
        denominator_contributions = torch.cat(values["denominator_contributions"])
        denominator_fractions = torch.cat(values["denominator_fractions"])
        non_target_type_rows.append(
            {
                "length": length,
                "split": "test",
                "alpha_mode": model.alpha_mode,
                "target_position_mode": target_position_mode,
                "target_token_count": target_token_count,
                "non_target_token_count": non_target_token_count,
                "non_target_sampling": non_target_sampling,
                "test_examples": examples,
                "eval_chunk_examples": eval_chunk_examples,
                "eval_sampling_mode": eval_sampling_mode,
                "non_target_token_id": token_id,
                "mean_non_target_count_in_sequence": counts.to(dtype=torch.float32).mean().item(),
                "mean_non_target_score": mean_or_nan(scores),
                "mean_margin_from_target": mean_or_nan(margins),
                "mean_denominator_contribution": mean_or_nan(denominator_contributions),
                "mean_denominator_fraction": mean_or_nan(denominator_fractions),
            }
        )
    target_type_rows = []
    for (final_query_id_value, target_id_value), values in per_target_type_values.items():
        if not values["correct"]:
            continue
        correct = torch.cat(values["correct"])
        target_scores_for_type = torch.cat(values["target_scores"])
        target_attentions_for_type = torch.cat(values["target_attentions"])
        min_margins_for_type = torch.cat(values["min_margins"])
        target_type_rows.append(
            {
                "length": length,
                "split": "test",
                "alpha_mode": model.alpha_mode,
                "target_token_count": target_token_count,
                "non_target_token_count": non_target_token_count,
                "target_position_mode": target_position_mode,
                "test_examples": examples,
                "eval_chunk_examples": eval_chunk_examples,
                "eval_sampling_mode": eval_sampling_mode,
                "final_query_token_id": final_query_id_value,
                "target_token_id": target_id_value,
                "positive_examples": int(correct.numel()),
                "positive_accuracy": correct.to(dtype=torch.float32).mean().item(),
                "mean_target_score": mean_or_nan(target_scores_for_type),
                "mean_target_attention": mean_or_nan(target_attentions_for_type),
                "mean_min_margin": mean_or_nan(min_margins_for_type),
                "worst_observed_min_margin": min_margins_for_type.min().item(),
                "mean_c_delta_min": (
                    learned_alpha_coefficient * mean_or_nan(min_margins_for_type)
                    if model.alpha_mode == "learned_log"
                    else float("nan")
                ),
                "worst_observed_c_delta_min": (
                    learned_alpha_coefficient * min_margins_for_type.min().item()
                    if model.alpha_mode == "learned_log"
                    else float("nan")
                ),
            }
        )
    return row, position_rows, non_target_type_rows, target_type_rows


def add_train_delta_theory(
    rows: list[dict[str, float | int | str]],
    *,
    train_length: int,
) -> None:
    """Add theory predictions that reuse the measured training-length margin."""

    train_rows = [row for row in rows if int(row["length"]) == train_length]
    train_delta = float(train_rows[0]["mean_delta"] if train_rows else rows[0]["mean_delta"])

    for row in rows:
        length = int(row["length"])
        alpha = torch.tensor(float(row["alpha_value"]))
        delta = torch.tensor(train_delta)
        row["mean_theory_target_attention_using_train_delta"] = target_attention_theory(
            length=length,
            alpha=alpha,
            delta=delta,
        ).item()
