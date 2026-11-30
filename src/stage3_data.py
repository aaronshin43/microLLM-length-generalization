"""Synthetic target-token datasets and deterministic batch generation for Stage 3."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset


TARGET_TOKEN_ID = 0
NON_TARGET_TOKEN_ID = 1
TARGET_POSITION = 0


def first_non_target_token_id(target_token_count: int) -> int:
    """Return the first non-target token id under the contiguous id convention."""

    return target_token_count


def target_token_ids(target_token_count: int) -> list[int]:
    """Return all target token ids."""

    return list(range(target_token_count))


def non_target_token_ids(target_token_count: int, non_target_token_count: int) -> list[int]:
    """Return all non-target token ids."""

    start = first_non_target_token_id(target_token_count)
    return list(range(start, start + non_target_token_count))


def target_position_bucket(position: int, length: int) -> str:
    """Map a non-final target position to a coarse position bucket."""

    nonfinal_count = length - 1
    if position < 0 or position >= nonfinal_count:
        raise ValueError(f"Target position must be in [0, {nonfinal_count - 1}].")

    if position < nonfinal_count / 3:
        return "beginning"
    if position < 2 * nonfinal_count / 3:
        return "middle"
    return "end_nonfinal"


def position_bucket_values(length: int) -> list[str]:
    """Return target-position buckets that contain at least one non-final position."""

    buckets: list[str] = []
    for position in range(length - 1):
        bucket = target_position_bucket(position, length)
        if bucket not in buckets:
            buckets.append(bucket)
    return buckets


def sample_position_from_bucket(
    *,
    bucket: str,
    length: int,
    generator: torch.Generator,
) -> int:
    """Sample one non-final target position from a coarse position bucket."""

    positions = [
        position
        for position in range(length - 1)
        if target_position_bucket(position, length) == bucket
    ]
    if not positions:
        raise ValueError(f"Bucket {bucket!r} has no valid positions for length {length}.")
    index = torch.randint(
        low=0,
        high=len(positions),
        size=(),
        generator=generator,
        dtype=torch.long,
    ).item()
    return positions[int(index)]


def repeated_balanced_values(values: list[Any], count: int, *, start_index: int = 0) -> list[Any]:
    """Repeat values in deterministic round-robin order to fill a requested count."""

    if count < 0:
        raise ValueError("count must be non-negative.")
    if count and not values:
        raise ValueError("values must be non-empty when count is positive.")
    return [values[(start_index + index) % len(values)] for index in range(count)]


def make_stage3_dataset_from_counts(
    *,
    length: int,
    positive_count: int,
    negative_count: int,
    seed: int,
    target_position_mode: str,
    target_token_count: int,
    non_target_token_count: int,
    non_target_sampling: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a Stage 3 dataset with explicit positive and negative counts."""

    if length < 2:
        raise ValueError("length must be at least 2 for the exactly-one-target setup.")
    if positive_count < 0 or negative_count < 0:
        raise ValueError("positive_count and negative_count must be non-negative.")
    if positive_count + negative_count < 1:
        raise ValueError("At least one example is required.")
    if target_token_count < 1:
        raise ValueError("target_token_count must be at least 1.")
    if non_target_token_count < 1:
        raise ValueError("non_target_token_count must be at least 1.")
    if non_target_sampling != "uniform":
        raise ValueError(f"Unsupported non_target_sampling: {non_target_sampling}")

    generator = torch.Generator().manual_seed(seed)

    positive_inputs = sample_non_target_tokens(
        shape=(positive_count, length),
        target_token_count=target_token_count,
        non_target_token_count=non_target_token_count,
        generator=generator,
    )
    positive_target_token_ids = sample_target_tokens(
        shape=(positive_count,),
        target_token_count=target_token_count,
        generator=generator,
    )
    if target_position_mode == "fixed_start":
        positive_target_positions = torch.full(
            (positive_count,),
            TARGET_POSITION,
            dtype=torch.long,
        )
    elif target_position_mode == "nonfinal_random":
        positive_target_positions = torch.randint(
            low=0,
            high=length - 1,
            size=(positive_count,),
            generator=generator,
            dtype=torch.long,
        )
    else:
        raise ValueError(f"Unsupported target_position_mode: {target_position_mode}")

    if positive_count:
        positive_inputs[torch.arange(positive_count), positive_target_positions] = (
            positive_target_token_ids
        )
    positive_labels = torch.ones(positive_count, dtype=torch.float32)

    negative_inputs = sample_non_target_tokens(
        shape=(negative_count, length),
        target_token_count=target_token_count,
        non_target_token_count=non_target_token_count,
        generator=generator,
    )
    negative_labels = torch.zeros(negative_count, dtype=torch.float32)
    negative_target_positions = torch.full((negative_count,), -1, dtype=torch.long)
    negative_target_token_ids = torch.full((negative_count,), -1, dtype=torch.long)

    inputs = torch.cat([positive_inputs, negative_inputs], dim=0)
    labels = torch.cat([positive_labels, negative_labels], dim=0)
    target_positions = torch.cat([positive_target_positions, negative_target_positions], dim=0)
    target_ids = torch.cat([positive_target_token_ids, negative_target_token_ids], dim=0)

    total_examples = positive_count + negative_count
    permutation = torch.randperm(total_examples, generator=generator)
    return (
        inputs[permutation],
        labels[permutation],
        target_positions[permutation],
        target_ids[permutation],
    )


def make_two_token_dataset(
    *,
    length: int,
    examples: int,
    seed: int,
    target_position_mode: str,
    target_token_count: int,
    non_target_token_count: int,
    non_target_sampling: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a balanced target-presence dataset.

    Positive examples contain exactly one target. Negative examples are all non-target.
    The token id convention is targets 0..H-1 and non-targets H..H+M-1.
    """

    if examples < 2:
        raise ValueError("examples must be at least 2.")

    positive_count = examples // 2
    negative_count = examples - positive_count
    return make_stage3_dataset_from_counts(
        length=length,
        positive_count=positive_count,
        negative_count=negative_count,
        seed=seed,
        target_position_mode=target_position_mode,
        target_token_count=target_token_count,
        non_target_token_count=non_target_token_count,
        non_target_sampling=non_target_sampling,
    )


def make_stratified_eval_dataset(
    *,
    length: int,
    positive_count: int,
    negative_count: int,
    seed: int,
    target_position_mode: str,
    target_token_count: int,
    non_target_token_count: int,
    non_target_sampling: str,
    positive_stratum_offset: int = 0,
    negative_final_query_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a stratified Stage 3 evaluation dataset.

    Positive strata use the Cartesian product of active diagnostic dimensions:
    target-position bucket, final query non-target token id, and target token id.
    Negative examples are balanced over final query token id when that dimension exists.
    """

    if length < 2:
        raise ValueError("length must be at least 2 for the exactly-one-target setup.")
    if positive_count < 0 or negative_count < 0:
        raise ValueError("positive_count and negative_count must be non-negative.")
    if positive_count + negative_count < 1:
        raise ValueError("At least one example is required.")
    if target_token_count < 1:
        raise ValueError("target_token_count must be at least 1.")
    if non_target_token_count < 1:
        raise ValueError("non_target_token_count must be at least 1.")
    if non_target_sampling != "uniform":
        raise ValueError(f"Unsupported non_target_sampling: {non_target_sampling}")
    if target_position_mode not in {"fixed_start", "nonfinal_random"}:
        raise ValueError(f"Unsupported target_position_mode: {target_position_mode}")

    generator = torch.Generator().manual_seed(seed)
    final_query_values = non_target_token_ids(target_token_count, non_target_token_count)
    target_values = target_token_ids(target_token_count)
    if target_position_mode == "nonfinal_random":
        position_values: list[str | None] = position_bucket_values(length)
    else:
        position_values = [None]

    positive_strata = [
        (position_bucket, final_query_id, target_id)
        for position_bucket in position_values
        for final_query_id in final_query_values
        for target_id in target_values
    ]
    assigned_positive_strata = repeated_balanced_values(
        positive_strata,
        positive_count,
        start_index=positive_stratum_offset,
    )
    assigned_negative_final_ids = repeated_balanced_values(
        final_query_values,
        negative_count,
        start_index=negative_final_query_offset,
    )

    positive_inputs = sample_non_target_tokens(
        shape=(positive_count, length),
        target_token_count=target_token_count,
        non_target_token_count=non_target_token_count,
        generator=generator,
    )
    positive_target_positions = torch.empty(positive_count, dtype=torch.long)
    positive_target_token_ids = torch.empty(positive_count, dtype=torch.long)
    for row_index, (position_bucket, final_query_id, target_id) in enumerate(
        assigned_positive_strata
    ):
        if target_position_mode == "fixed_start":
            target_position = TARGET_POSITION
        else:
            if position_bucket is None:
                raise RuntimeError("Stratified random target positions require a bucket.")
            target_position = sample_position_from_bucket(
                bucket=position_bucket,
                length=length,
                generator=generator,
            )
        positive_inputs[row_index, -1] = final_query_id
        positive_inputs[row_index, target_position] = target_id
        positive_target_positions[row_index] = target_position
        positive_target_token_ids[row_index] = target_id
    positive_labels = torch.ones(positive_count, dtype=torch.float32)

    negative_inputs = sample_non_target_tokens(
        shape=(negative_count, length),
        target_token_count=target_token_count,
        non_target_token_count=non_target_token_count,
        generator=generator,
    )
    for row_index, final_query_id in enumerate(assigned_negative_final_ids):
        negative_inputs[row_index, -1] = final_query_id
    negative_labels = torch.zeros(negative_count, dtype=torch.float32)
    negative_target_positions = torch.full((negative_count,), -1, dtype=torch.long)
    negative_target_token_ids = torch.full((negative_count,), -1, dtype=torch.long)

    inputs = torch.cat([positive_inputs, negative_inputs], dim=0)
    labels = torch.cat([positive_labels, negative_labels], dim=0)
    target_positions = torch.cat([positive_target_positions, negative_target_positions], dim=0)
    target_ids = torch.cat([positive_target_token_ids, negative_target_token_ids], dim=0)

    total_examples = positive_count + negative_count
    permutation = torch.randperm(total_examples, generator=generator)
    return (
        inputs[permutation],
        labels[permutation],
        target_positions[permutation],
        target_ids[permutation],
    )


def chunk_label_counts(total_examples: int, max_chunk_examples: int) -> list[tuple[int, int]]:
    """Return positive and negative counts for each evaluation chunk."""

    if total_examples < 1:
        raise ValueError("total_examples must be at least 1.")
    if max_chunk_examples < 1:
        raise ValueError("max_chunk_examples must be at least 1.")

    positive_remaining = total_examples // 2
    negative_remaining = total_examples - positive_remaining
    label_plan: list[int] = []
    for index in range(total_examples):
        if positive_remaining and (index % 2 == 0 or not negative_remaining):
            label_plan.append(1)
            positive_remaining -= 1
        else:
            label_plan.append(0)
            negative_remaining -= 1

    chunk_counts: list[tuple[int, int]] = []
    for start in range(0, total_examples, max_chunk_examples):
        labels = label_plan[start : start + max_chunk_examples]
        positive_count = sum(labels)
        negative_count = len(labels) - positive_count
        chunk_counts.append((positive_count, negative_count))
    return chunk_counts


def make_eval_dataset(
    *,
    length: int,
    positive_count: int,
    negative_count: int,
    seed: int,
    target_position_mode: str,
    target_token_count: int,
    non_target_token_count: int,
    non_target_sampling: str,
    eval_sampling_mode: str,
    positive_stratum_offset: int = 0,
    negative_final_query_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create one evaluation chunk using the selected sampling mode."""

    if eval_sampling_mode == "random":
        return make_stage3_dataset_from_counts(
            length=length,
            positive_count=positive_count,
            negative_count=negative_count,
            seed=seed,
            target_position_mode=target_position_mode,
            target_token_count=target_token_count,
            non_target_token_count=non_target_token_count,
            non_target_sampling=non_target_sampling,
        )
    if eval_sampling_mode == "stratified":
        return make_stratified_eval_dataset(
            length=length,
            positive_count=positive_count,
            negative_count=negative_count,
            seed=seed,
            target_position_mode=target_position_mode,
            target_token_count=target_token_count,
            non_target_token_count=non_target_token_count,
            non_target_sampling=non_target_sampling,
            positive_stratum_offset=positive_stratum_offset,
            negative_final_query_offset=negative_final_query_offset,
        )
    raise ValueError(f"Unsupported eval_sampling_mode: {eval_sampling_mode}")


def sample_target_tokens(
    *,
    shape: tuple[int, ...],
    target_token_count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample target token ids from 0..H-1."""

    if target_token_count == 1:
        return torch.full(shape, TARGET_TOKEN_ID, dtype=torch.long)
    return torch.randint(
        low=TARGET_TOKEN_ID,
        high=target_token_count,
        size=shape,
        generator=generator,
        dtype=torch.long,
    )


def sample_non_target_tokens(
    *,
    shape: tuple[int, ...],
    target_token_count: int,
    non_target_token_count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample non-target token ids from H..H+M-1."""

    start = first_non_target_token_id(target_token_count)
    if non_target_token_count == 1:
        return torch.full(shape, start, dtype=torch.long)
    return torch.randint(
        low=start,
        high=start + non_target_token_count,
        size=shape,
        generator=generator,
        dtype=torch.long,
    )


def make_loader(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    target_positions: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Create a deterministic DataLoader."""

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(inputs, labels, target_positions, target_ids),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
    )


def make_multilength_loaders(
    *,
    lengths: tuple[int, ...],
    examples_per_length: int,
    target_position_mode: str,
    target_token_count: int,
    non_target_token_count: int,
    non_target_sampling: str,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> list[DataLoader]:
    """Create one loader per training length.

    Different sequence lengths cannot be placed in one TensorDataset without padding.
    Padding would change the attended length, so Stage 3B keeps each batch single-length
    and shuffles the order of length-specific batches during training.
    """

    loaders: list[DataLoader] = []
    for offset, length in enumerate(lengths):
        inputs, labels, target_positions, target_ids = make_two_token_dataset(
            length=length,
            examples=examples_per_length,
            seed=seed + offset,
            target_position_mode=target_position_mode,
            target_token_count=target_token_count,
            non_target_token_count=non_target_token_count,
            non_target_sampling=non_target_sampling,
        )
        loaders.append(
            make_loader(
                inputs,
                labels,
                target_positions,
                target_ids,
                batch_size=batch_size,
                shuffle=shuffle,
                seed=seed + 10_000 + offset,
            )
        )
    return loaders


def iter_eval_batches(
    *,
    length: int,
    examples: int,
    eval_chunk_examples: int,
    batch_size: int,
    seed: int,
    target_position_mode: str,
    target_token_count: int,
    non_target_token_count: int,
    non_target_sampling: str,
    eval_sampling_mode: str,
):
    """Yield evaluation batches while generating only one chunk at a time."""

    positive_seen = 0
    negative_seen = 0
    for chunk_index, (positive_count, negative_count) in enumerate(
        chunk_label_counts(examples, eval_chunk_examples)
    ):
        inputs, labels, target_positions, target_ids = make_eval_dataset(
            length=length,
            positive_count=positive_count,
            negative_count=negative_count,
            seed=seed + chunk_index,
            target_position_mode=target_position_mode,
            target_token_count=target_token_count,
            non_target_token_count=non_target_token_count,
            non_target_sampling=non_target_sampling,
            eval_sampling_mode=eval_sampling_mode,
            positive_stratum_offset=positive_seen,
            negative_final_query_offset=negative_seen,
        )
        loader = make_loader(
            inputs,
            labels,
            target_positions,
            target_ids,
            batch_size=batch_size,
            shuffle=False,
            seed=seed + 50_000 + chunk_index,
        )
        yield from loader
        positive_seen += positive_count
        negative_seen += negative_count
