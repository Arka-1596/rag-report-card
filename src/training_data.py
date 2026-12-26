import json

from pathlib import Path

from src.generator import (

    build_messages,

    RAG
)


ROOT_DIR = Path(__file__).resolve().parent.parent

TRAINING_DATA_DIR = (

    ROOT_DIR

    / "data"

    / "training"
)

MAX_SEQUENCE_LENGTH = 512

IGNORE_INDEX = -100


def read_jsonl(path):
    """Read a JSON Lines dataset."""

    records = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():

                records.append(
                    json.loads(line)
                )

    return records


def write_jsonl(path, records):
    """Write one JSON record per line."""

    path = Path(path)

    path.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    with open(

        path,

        "w",

        encoding="utf-8"

    ) as file:

        for record in records:

            file.write(

                json.dumps(

                    record,

                    ensure_ascii=False
                )

                + "\n"
            )


def load_training_split(split):
    """Load one saved dataset split."""

    if split not in {

        "train",

        "validation",

        "test"
    }:

        raise ValueError(
            f"Invalid split: {split}"
        )

    path = (

        TRAINING_DATA_DIR

        / f"{split}.jsonl"
    )

    return read_jsonl(path)


def encode_example(
    example,
    tokenizer,
    max_length=MAX_SEQUENCE_LENGTH
):
    """Encode an example for completion-only training."""

    # Reuse the exact same prompt builder
    # employed during regular RAG inference.

    messages = build_messages(

        question=example["question"],

        mode=RAG,

        documents=example["documents"]
    )

    prompt_text = tokenizer.apply_chat_template(

        messages,

        tokenize=False,

        add_generation_prompt=True
    )

    # Add the reference output as an assistant message.

    full_messages = messages + [

        {
            "role": "assistant",

            "content": example["reference_answer"]
        }
    ]

    full_text = tokenizer.apply_chat_template(

        full_messages,

        tokenize=False,

        add_generation_prompt=False
    )

    prompt_ids = tokenizer.encode(

        prompt_text,

        add_special_tokens=False
    )

    full_ids = tokenizer.encode(

        full_text,

        add_special_tokens=False
    )

    # Verify that the training conversation begins
    # with exactly the same tokens as inference.

    if full_ids[:len(prompt_ids)] != prompt_ids:

        raise ValueError(

            f"Prompt token mismatch: "

            f"{example['id']}"
        )

    target_ids = full_ids[
        len(prompt_ids):
    ]

    eos_id = tokenizer.eos_token_id

    if eos_id is None:

        raise ValueError(
            "Tokenizer has no EOS token."
        )

    if eos_id not in target_ids:

        raise ValueError(

            f"Answer EOS token missing: "

            f"{example['id']}"
        )

    # Keep answer tokens and the assistant EOS token.

    eos_position = target_ids.index(eos_id)

    target_ids = target_ids[
        :eos_position + 1
    ]

    input_ids = prompt_ids + target_ids

    if len(input_ids) > max_length:

        raise ValueError(

            f"Maximum sequence length exceeded: "

            f"{example['id']}"
        )

    # Mask the entire prompt.
    # Only assistant completion tokens contribute
    # to the training objective.

    labels = (

        [IGNORE_INDEX] * len(prompt_ids)

        + target_ids
    )

    return {

        "input_ids": input_ids,

        "attention_mask": (

            [1] * len(input_ids)
        ),

        "labels": labels,

        "prompt_length": len(prompt_ids),

        "answer_length": len(target_ids),

        "sequence_length": len(input_ids)
    }