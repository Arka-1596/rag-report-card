"""Base and LoRA inference using a shared Qwen model."""

from contextlib import nullcontext
from pathlib import Path

from peft import PeftModel

from src.generator import (
    AnswerGenerator,
    MAX_NEW_TOKENS
)

from src.lora_training import supports_sparse_logits


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ADAPTER_DIR = (
    ROOT / "models" / "lora-adapter"
)

VARIANTS = ("base", "lora")


class ComparisonGenerator(AnswerGenerator):

    def __init__(
        self,
        device="auto",
        adapter_dir=None,
        revision=None
    ):

        adapter_dir = Path(
            adapter_dir or DEFAULT_ADAPTER_DIR
        )

        if not (
            adapter_dir / "adapter_config.json"
        ).exists():

            raise FileNotFoundError(
                f"LoRA adapter not found: {adapter_dir}"
            )

        if not (
            adapter_dir / "adapter_model.safetensors"
        ).exists():

            raise FileNotFoundError(
                "Adapter weights are missing."
            )

        # Load the original pretrained model.
        super().__init__(
            device=device,
            revision=revision
        )

        self.adapter_dir = adapter_dir

        self.sparse_logits = supports_sparse_logits(
            self.model
        )

        self.base_parameter_count = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        print("\nLoading trained LoRA adapter...")

        self.model = PeftModel.from_pretrained(
            self.model,
            str(adapter_dir),
            is_trainable=False
        )

        self.model.eval()

        print(f"Adapter loaded: {adapter_dir}")

        print("Base and LoRA inference available.")

    def variant_context(self, variant):

        if variant == "base":

            # Temporarily disable all LoRA contributions.
            return self.model.disable_adapter()

        if variant == "lora":

            return nullcontext()

        raise ValueError(
            f"Unknown model variant: {variant}"
        )

    def generate_variant(
        self,
        question,
        mode,
        variant="base",
        documents=None,
        max_new_tokens=MAX_NEW_TOKENS
    ):

        with self.variant_context(variant):

            return super().generate(
                question=question,
                mode=mode,
                documents=documents,
                max_new_tokens=max_new_tokens
            )