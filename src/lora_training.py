"""Parameter-efficient fine-tuning utilities."""

import inspect
import math
import time

import torch
import torch.nn.functional as F

from peft import LoraConfig, TaskType, get_peft_model


LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_LAYERS = 4

TARGET_MODULES = ["q_proj", "v_proj"]

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
GRADIENT_ACCUMULATION = 8
MAX_GRADIENT_NORM = 1.0

IGNORE_INDEX = -100


def supports_sparse_logits(model):
    """Check support for computing selected token logits."""

    return "logits_to_keep" in inspect.signature(
        model.forward
    ).parameters


def attach_lora(model):

    total_layers = model.config.num_hidden_layers

    selected_layers = list(
        range(
            max(0, total_layers - LORA_LAYERS),
            total_layers
        )
    )

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        layers_to_transform=selected_layers,
        layers_pattern="layers",
        bias="none",
        inference_mode=False
    )

    model = get_peft_model(model, config)

    trainable_names = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    if not trainable_names:
        raise RuntimeError("No trainable parameters found.")

    if any("lora_" not in name for name in trainable_names):
        raise RuntimeError("Unexpected trainable base weights.")

    print("\nLoRA configuration")
    print(f"Selected layers: {selected_layers}")
    print(f"Target modules: {TARGET_MODULES}")
    print(f"Rank: {LORA_RANK}")
    print(f"Alpha: {LORA_ALPHA}")

    model.print_trainable_parameters()

    return model


def parameter_summary(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
        "trainable_percentage": 100 * trainable / total
    }


def create_optimizer(model):

    return torch.optim.AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )


def compute_answer_loss(
    model,
    example,
    device,
    sparse_logits
):

    input_ids = torch.tensor(
        example["input_ids"],
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    attention_mask = torch.tensor(
        example["attention_mask"],
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    labels = torch.tensor(
        example["labels"],
        dtype=torch.long,
        device=device
    )

    # Each token position predicts the following token.
    # Prompt tokens are excluded from direct supervision.
    positions = torch.where(
        labels[1:] != IGNORE_INDEX
    )[0]

    if positions.numel() == 0:
        raise ValueError("No supervised answer tokens.")

    targets = labels[positions + 1]

    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
        "return_dict": True
    }

    # Reduce vocabulary projection costs where supported.
    if sparse_logits:
        inputs["logits_to_keep"] = positions

    outputs = model(**inputs)

    if sparse_logits:
        logits = outputs.logits[0]
    else:
        logits = outputs.logits[0, positions, :]

    if logits.shape[0] != targets.shape[0]:
        raise RuntimeError("Logit and target shape mismatch.")

    loss = F.cross_entropy(
        logits.float(),
        targets,
        reduction="sum"
    )

    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss detected.")

    predictions = logits.detach().argmax(dim=-1)

    correct = (
        predictions == targets
    ).sum().item()

    return loss, int(correct), int(targets.numel())


def calculate_metrics(
    total_loss,
    total_correct,
    total_tokens
):

    if total_tokens == 0:
        raise ValueError("No supervised tokens available.")

    average_loss = total_loss / total_tokens

    return {
        "loss": average_loss,
        "perplexity": math.exp(average_loss),
        "token_accuracy": total_correct / total_tokens,
        "supervised_tokens": total_tokens
    }


@torch.no_grad()
def evaluate_model(
    model,
    examples,
    device,
    sparse_logits
):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    start = time.perf_counter()

    for index, example in enumerate(examples, start=1):

        loss, correct, tokens = compute_answer_loss(
            model,
            example,
            device,
            sparse_logits
        )

        total_loss += loss.item()
        total_correct += correct
        total_tokens += tokens

        if index % 10 == 0 or index == len(examples):

            print(
                f"Validation {index}/{len(examples)} | "
                f"Loss: {total_loss / total_tokens:.4f}",
                flush=True
            )

    metrics = calculate_metrics(
        total_loss,
        total_correct,
        total_tokens
    )

    metrics["duration_seconds"] = (
        time.perf_counter() - start
    )

    return metrics


def train_one_epoch(
    model,
    examples,
    optimizer,
    device,
    sparse_logits,
    epoch,
    accumulation_steps=GRADIENT_ACCUMULATION
):

    model.train()

    trainable_parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    accumulated_tokens = 0
    optimizer_updates = 0

    start = time.perf_counter()

    for index, example in enumerate(examples, start=1):

        loss, correct, tokens = compute_answer_loss(
            model,
            example,
            device,
            sparse_logits
        )

        # Calculate gradients of the LoRA parameters.
        loss.backward()

        total_loss += loss.detach().item()
        total_correct += correct
        total_tokens += tokens

        accumulated_tokens += tokens

        update_required = (
            index % accumulation_steps == 0
            or index == len(examples)
        )

        if update_required:

            # Normalize gradients by supervised token count.
            for parameter in trainable_parameters:

                if parameter.grad is not None:
                    parameter.grad.div_(accumulated_tokens)

            torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                MAX_GRADIENT_NORM,
                error_if_nonfinite=True
            )

            optimizer.step()

            optimizer.zero_grad(set_to_none=True)

            optimizer_updates += 1
            accumulated_tokens = 0

            elapsed = time.perf_counter() - start

            print(
                f"Epoch {epoch} | "
                f"Example {index}/{len(examples)} | "
                f"Update {optimizer_updates} | "
                f"Loss: {total_loss / total_tokens:.4f} | "
                f"Accuracy: "
                f"{total_correct / total_tokens:.2%} | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True
            )

    metrics = calculate_metrics(
        total_loss,
        total_correct,
        total_tokens
    )

    metrics["optimizer_updates"] = optimizer_updates

    metrics["duration_seconds"] = (
        time.perf_counter() - start
    )

    metrics["seconds_per_example"] = (
        metrics["duration_seconds"] / len(examples)
    )

    return metrics