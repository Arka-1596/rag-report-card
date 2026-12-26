import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig
)


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

MAX_NEW_TOKENS = 64

ABSTENTION = "I don't know."

CLOSED_BOOK = "closed_book"

RAG = "rag"

MODES = (CLOSED_BOOK, RAG)


SYSTEM_PROMPT = (
    "You are an institutional question-answering assistant. "
    "Answer the question accurately and concisely. "
    "If context documents are provided, use only information "
    "supported by those documents. "
    "If no context is provided, answer using your knowledge. "
    "Do not invent information or guess. "
    "If you cannot determine the answer, respond exactly with: "
    "I don't know."
)


def build_messages(
    question,
    mode,
    documents=None
):
    """Build a chat prompt for either experimental mode."""

    if mode not in MODES:
        raise ValueError(
            f"Invalid generation mode: {mode}"
        )

    if not question.strip():
        raise ValueError(
            "Question cannot be empty."
        )

    if mode == CLOSED_BOOK:

        # Prevent accidental context leakage.

        if documents:
            raise ValueError(
                "Closed-book mode must not receive documents."
            )

        user_prompt = (
            f"Question: {question}\n\n"
            "Answer:"
        )

    else:

        # Construct context using retrieved documents.

        documents = documents or []

        context = "\n".join(

            f"[{document['document_id']}] "
            f"{document['text']}"

            for document in documents
        )

        if not context:
            context = "No documents were provided."

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

    return [

        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },

        {
            "role": "user",
            "content": user_prompt
        }
    ]


class AnswerGenerator:
    """Generate closed-book and context-grounded answers."""

    def __init__(
        self,
        device="auto",
        revision=None
    ):

        if device == "auto":

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        if device not in {"cpu", "cuda"}:
            raise ValueError(
                f"Unsupported device: {device}"
            )

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available on this system."
            )

        self.device = device

        self.dtype = (
            torch.float16
            if device == "cuda"
            else torch.float32
        )

        print("\nLOADING LANGUAGE MODEL")
        print("-" * 70)

        print(f"Model: {MODEL_NAME}")
        print(f"Device: {self.device}")
        print(f"Precision: {self.dtype}")

        model_kwargs = {}

        if revision is not None:
            model_kwargs["revision"] = revision

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            **model_kwargs
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            **model_kwargs
        )

        self.model.to(self.device)

        self.model.eval()

        # Record the actual model revision when available.

        self.revision = (
            getattr(
                self.model.config,
                "_commit_hash",
                None
            )
            or revision
        )

        if self.tokenizer.pad_token_id is None:

            self.tokenizer.pad_token = (
                self.tokenizer.eos_token
            )

        self.eos_token_id = (
            self.model.generation_config.eos_token_id
        )

        if self.eos_token_id is None:

            self.eos_token_id = (
                self.tokenizer.eos_token_id
            )

        self.parameter_count = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        print(
            f"Parameters: {self.parameter_count:,}"
        )

        print(
            f"Model revision: {self.revision}"
        )

        print("MODEL LOADED SUCCESSFULLY")

    @torch.inference_mode()
    def generate(
        self,
        question,
        mode,
        documents=None,
        max_new_tokens=MAX_NEW_TOKENS
    ):
        """Generate an answer using greedy decoding."""

        messages = build_messages(
            question,
            mode,
            documents
        )

        # Apply Qwen's instruction-following chat format.

        prompt = self.tokenizer.apply_chat_template(

            messages,

            tokenize=False,

            add_generation_prompt=True
        )

        inputs = self.tokenizer(

            prompt,

            return_tensors="pt",

            add_special_tokens=False

        ).to(self.device)

        input_length = (
            inputs["input_ids"].shape[1]
        )

        # Identical generation settings across both modes.

        config = GenerationConfig(

            max_new_tokens=max_new_tokens,

            do_sample=False,

            use_cache=True,

            eos_token_id=self.eos_token_id,

            pad_token_id=self.tokenizer.pad_token_id

        )

        outputs = self.model.generate(

            **inputs,

            generation_config=config

        )

        # Remove the original prompt tokens.
        # Keep only newly generated answer tokens.

        generated_tokens = outputs[
            0, input_length:
        ]

        answer = self.tokenizer.decode(

            generated_tokens,

            skip_special_tokens=True

        ).strip()

        return answer