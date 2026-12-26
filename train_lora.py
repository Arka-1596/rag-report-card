"""Train Qwen2.5-1.5B-Instruct with LoRA adapters."""

import argparse
import json
import random
import time

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed
)

from src.generator import MODEL_NAME

from src.training_data import (
    load_training_split,
    encode_example
)

from src.lora_training import (
    LORA_RANK,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_LAYERS,
    TARGET_MODULES,
    LEARNING_RATE,
    WEIGHT_DECAY,
    GRADIENT_ACCUMULATION,
    MAX_GRADIENT_NORM,
    attach_lora,
    supports_sparse_logits,
    parameter_summary,
    create_optimizer,
    evaluate_model,
    train_one_epoch
)


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "training"

MODELS_DIR = ROOT / "models"

RESULTS_DIR = ROOT / "results" / "training"

SEED = 42


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="RAG Report Card LoRA training"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("Epochs must be at least one.")

    return args


def get_device(requested):

    if requested == "auto":

        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    return torch.device(requested)


def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


def print_metrics(title, metrics):

    print("\n" + title)

    print("-" * 60)

    print(f"Loss: {metrics['loss']:.4f}")

    print(
        f"Perplexity: {metrics['perplexity']:.4f}"
    )

    print(
        f"Answer-token accuracy: "
        f"{metrics['token_accuracy']:.2%}"
    )

    print(
        f"Supervised tokens: "
        f"{metrics['supervised_tokens']}"
    )

    print(
        f"Duration: "
        f"{metrics['duration_seconds']:.2f} seconds"
    )


def select_smoke_examples(
    examples,
    positive_count,
    negative_count
):

    positives = [
        example
        for example in examples
        if example["answerable"]
    ]

    negatives = [
        example
        for example in examples
        if not example["answerable"]
    ]

    rng = random.Random(SEED)

    selected = (
        rng.sample(positives, positive_count)
        + rng.sample(negatives, negative_count)
    )

    rng.shuffle(selected)

    return selected


def plot_loss_curve(
    baseline,
    history,
    output_dir
):

    epochs = [
        item["epoch"]
        for item in history
    ]

    training_losses = [
        item["training"]["loss"]
        for item in history
    ]

    validation_losses = [
        baseline["loss"]
    ] + [
        item["validation"]["loss"]
        for item in history
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        epochs,
        training_losses,
        marker="o",
        color="#2563eb",
        linewidth=2,
        label="Training loss"
    )

    ax.plot(
        [0] + epochs,
        validation_losses,
        marker="s",
        color="#16a34a",
        linewidth=2,
        label="Validation loss"
    )

    ax.set_title(
        "Qwen2.5-1.5B LoRA Fine-Tuning",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel(
        "Completion-only cross-entropy loss"
    )

    ax.set_xticks([0] + epochs)

    ax.grid(alpha=0.25)

    ax.legend()

    fig.tight_layout()

    chart_path = output_dir / "loss_curve.png"

    fig.savefig(
        chart_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Loss curve saved: {chart_path}")


def main():

    args = parse_arguments()

    set_seed(SEED)

    device = get_device(args.device)

    mode = (
        "smoke"
        if args.smoke_test
        else "full"
    )

    epochs = (
        1
        if args.smoke_test
        else args.epochs
    )

    adapter_dir = MODELS_DIR / (
        "lora-smoke"
        if args.smoke_test
        else "lora-adapter"
    )

    output_dir = RESULTS_DIR / mode

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    start_time = time.perf_counter()

    print("=" * 70)
    print("RAG REPORT CARD - LoRA FINE-TUNING")
    print("=" * 70)

    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print(f"Mode: {mode}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {LEARNING_RATE}")

    metadata_path = DATA_DIR / "dataset_info.json"

    if not metadata_path.exists():

        raise FileNotFoundError(
            "Run prepare_training_data.py first."
        )

    with metadata_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if metadata.get("model", MODEL_NAME) != MODEL_NAME:
        raise ValueError("Dataset model mismatch.")

    revision = metadata.get("model_revision")

    print("\nLoading datasets...")

    train_data = load_training_split("train")

    validation_data = load_training_split("validation")

    if args.smoke_test:

        train_data = select_smoke_examples(
            train_data,
            positive_count=6,
            negative_count=2
        )

        validation_data = select_smoke_examples(
            validation_data,
            positive_count=3,
            negative_count=1
        )

    print(f"Training examples: {len(train_data)}")

    print(
        f"Validation examples: {len(validation_data)}"
    )

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=revision
    )

    if tokenizer.pad_token_id is None:

        tokenizer.pad_token = tokenizer.eos_token

    train_examples = [
        encode_example(example, tokenizer)
        for example in train_data
    ]

    validation_examples = [
        encode_example(example, tokenizer)
        for example in validation_data
    ]

    print("\nLoading pretrained Qwen model...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=revision,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model.to(device)

    model.config.use_cache = False

    model.eval()

    model_revision = (
        getattr(model.config, "_commit_hash", None)
        or revision
    )

    sparse_logits = supports_sparse_logits(model)

    base_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Base parameters: {base_parameters:,}")

    print(f"Selected-position logits: {sparse_logits}")

    print("\nEvaluating pretrained baseline...")

    baseline = evaluate_model(
        model,
        validation_examples,
        device,
        sparse_logits
    )

    print_metrics(
        "BASELINE VALIDATION RESULTS",
        baseline
    )

    print("\nAttaching LoRA adapters...")

    model = attach_lora(model)

    parameters = parameter_summary(model)

    print(
        f"Trainable parameters: "
        f"{parameters['trainable_parameters']:,}"
    )

    print(
        f"Trainable percentage: "
        f"{parameters['trainable_percentage']:.6f}%"
    )

    optimizer = create_optimizer(model)

    # Store starting adapter weights to verify fine-tuning.
    initial_adapters = {
        name: parameter.detach().cpu().clone()

        for name, parameter in model.named_parameters()

        if parameter.requires_grad
    }

    history = []

    best_loss = float("inf")

    best_epoch = None

    total_updates = 0

    for epoch in range(1, epochs + 1):

        print("\n" + "=" * 70)
        print(f"EPOCH {epoch}/{epochs}")
        print("=" * 70)

        shuffled_examples = train_examples.copy()

        random.Random(
            SEED + epoch
        ).shuffle(shuffled_examples)

        training_metrics = train_one_epoch(
            model=model,
            examples=shuffled_examples,
            optimizer=optimizer,
            device=device,
            sparse_logits=sparse_logits,
            epoch=epoch
        )

        total_updates += training_metrics[
            "optimizer_updates"
        ]

        print_metrics(
            "TRAINING RESULTS",
            training_metrics
        )

        validation_metrics = evaluate_model(
            model,
            validation_examples,
            device,
            sparse_logits
        )

        print_metrics(
            "VALIDATION RESULTS",
            validation_metrics
        )

        history.append({
            "epoch": epoch,
            "training": training_metrics,
            "validation": validation_metrics
        })

        adapter_changed = any(

            not torch.equal(
                parameter.detach().cpu(),
                initial_adapters[name]
            )

            for name, parameter in model.named_parameters()

            if parameter.requires_grad
        )

        if not adapter_changed:

            raise RuntimeError(
                "Adapter weights did not change."
            )

        print("\nAdapter weight update verified.")

        if validation_metrics["loss"] < best_loss:

            best_loss = validation_metrics["loss"]

            best_epoch = epoch

            adapter_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            model.save_pretrained(
                adapter_dir,
                safe_serialization=True
            )

            tokenizer.save_pretrained(
                adapter_dir
            )

            print(
                f"Best adapter saved: {adapter_dir}"
            )

        plot_loss_curve(
            baseline,
            history,
            output_dir
        )

        results = {
            "experiment_mode": mode,
            "model": MODEL_NAME,
            "model_revision": model_revision,
            "device": str(device),
            "precision": "float32",
            "seed": SEED,
            "training_examples": len(train_examples),
            "validation_examples": len(
                validation_examples
            ),
            "base_parameters": base_parameters,
            "parameters": parameters,
            "configuration": {
                "lora_rank": LORA_RANK,
                "lora_alpha": LORA_ALPHA,
                "lora_dropout": LORA_DROPOUT,
                "target_modules": TARGET_MODULES,
                "last_transformer_layers": LORA_LAYERS,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "batch_size": 1,
                "gradient_accumulation": (
                    GRADIENT_ACCUMULATION
                ),
                "gradient_clipping": MAX_GRADIENT_NORM,
                "optimizer": "AdamW",
                "loss": "completion_only_cross_entropy",
                "epochs": epochs
            },
            "baseline_validation": baseline,
            "history": history,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "adapter_weights_changed": adapter_changed,
            "total_optimizer_updates": total_updates,
            "elapsed_seconds": (
                time.perf_counter() - start_time
            ),
            "adapter_directory": str(
                adapter_dir.relative_to(ROOT)
            )
        }

        save_json(
            results,
            output_dir / "training_metrics.json"
        )

    elapsed = time.perf_counter() - start_time

    loss_reduction = (
        (baseline["loss"] - best_loss)
        / baseline["loss"]
        * 100
    ) if baseline["loss"] > 0 else 0.0

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(f"Mode: {mode}")

    print(f"Best epoch: {best_epoch}")

    print(
        f"Baseline validation loss: "
        f"{baseline['loss']:.4f}"
    )

    print(f"Best validation loss: {best_loss:.4f}")

    print(
        f"Validation loss reduction: "
        f"{loss_reduction:.2f}%"
    )

    print(f"Total optimizer updates: {total_updates}")

    print(
        f"Training duration: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(f"Adapter directory: {adapter_dir}")

    print(f"Results directory: {output_dir}")

    if args.smoke_test:

        seconds_per_example = history[0][
            "training"
        ]["seconds_per_example"]

        estimated_minutes = (
            seconds_per_example * 500 / 60
        )

        print("\n" + "=" * 70)
        print("SMOKE TEST COMPLETE")
        print("=" * 70)

        print(
            f"Seconds per example: "
            f"{seconds_per_example:.2f}"
        )

        print(
            f"Estimated full epoch training time: "
            f"{estimated_minutes:.2f} minutes"
        )

        print(
            "Estimate excludes loading and validation."
        )


if __name__ == "__main__":
    main()