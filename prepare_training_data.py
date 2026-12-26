import json

from collections import Counter, defaultdict

from statistics import mean

from pathlib import Path

from transformers import AutoTokenizer

from src.benchmark import (

    load_benchmark,

    normalize_text
)

from src.generator import MODEL_NAME

from src.report_metrics import (

    keyword_match,

    is_abstention
)

from src.synthetic_data import (

    generate_dataset,

    SEED
)

from src.training_data import (

    TRAINING_DATA_DIR,

    MAX_SEQUENCE_LENGTH,

    IGNORE_INDEX,

    encode_example,

    write_jsonl
)


ROOT_DIR = Path(__file__).resolve().parent

BASELINE_PATH = (

    ROOT_DIR

    / "results"

    / "base_generation"

    / "full"

    / "answers.json"
)


EXPECTED_COUNTS = {

    "train": (500, 400, 100),

    "validation": (50, 40, 10),

    "test": (50, 40, 10)
}


def get_model_revision():
    """Reuse the baseline model revision if recorded."""

    if not BASELINE_PATH.exists():

        return None

    with open(

        BASELINE_PATH,

        "r",

        encoding="utf-8"

    ) as file:

        payload = json.load(file)

    metadata = payload["metadata"]

    if metadata["model"] != MODEL_NAME:

        raise ValueError(

            "Baseline model differs from "

            "fine-tuning model."
        )

    return metadata.get("model_revision")


def validate_dataset(splits):
    """Validate structure, labels and split independence."""

    benchmark_documents, benchmark_questions = (
        load_benchmark()
    )

    original_questions = {

        normalize_text(question["question"])

        for question in benchmark_questions
    }

    original_documents = {

        normalize_text(document["text"])

        for document in benchmark_documents
    }

    seen_ids = set()

    institution_splits = {}

    group_splits = {}

    all_groups = defaultdict(list)

    # Validate every split.

    for split_name, examples in splits.items():

        expected_total, expected_positive, expected_negative = (

            EXPECTED_COUNTS[split_name]
        )

        if len(examples) != expected_total:

            raise ValueError(
                f"Invalid split size: {split_name}"
            )

        positive_count = 0

        negative_count = 0

        for example in examples:

            example_id = example["id"]

            institution = example["institution"]

            group_id = example["group_id"]

            if example_id in seen_ids:

                raise ValueError(
                    f"Duplicate ID: {example_id}"
                )

            seen_ids.add(example_id)

            # Prevent institution leakage.

            previous_split = institution_splits.setdefault(

                institution,

                split_name
            )

            if previous_split != split_name:

                raise ValueError(

                    f"Institution overlap: "

                    f"{institution}"
                )

            # Prevent fact-group leakage.

            previous_group_split = group_splits.setdefault(

                group_id,

                split_name
            )

            if previous_group_split != split_name:

                raise ValueError(
                    f"Group overlap: {group_id}"
                )

            if normalize_text(

                example["question"]

            ) in original_questions:

                raise ValueError(

                    "Original benchmark question "

                    "found in synthetic data."
                )

            documents = example["documents"]

            if len(documents) != 2:

                raise ValueError(

                    f"Expected two documents: "

                    f"{example_id}"
                )

            document_lookup = {

                doc["document_id"]: doc["text"]

                for doc in documents
            }

            if len(document_lookup) != 2:

                raise ValueError(

                    f"Duplicate document ID: "

                    f"{example_id}"
                )

            for text in document_lookup.values():

                if not text.strip():

                    raise ValueError(
                        f"Empty document: {example_id}"
                    )

                if normalize_text(text) in original_documents:

                    raise ValueError(

                        "Original benchmark document "

                        "found in synthetic data."
                    )

            if example["answerable"]:

                positive_count += 1

                keyword = example["expected_keyword"]

                gold_id = example["correct_document_id"]

                if gold_id not in document_lookup:

                    raise ValueError(
                        f"Missing gold fact: {example_id}"
                    )

                if not keyword_match(

                    document_lookup[gold_id],

                    keyword
                ):

                    raise ValueError(

                        f"Incorrect gold label: "

                        f"{example_id}"
                    )

                if not keyword_match(

                    example["reference_answer"],

                    keyword
                ):

                    raise ValueError(

                        f"Incorrect reference answer: "

                        f"{example_id}"
                    )

                # Ensure that the distractor does not
                # contain the expected factual keyword.

                for doc_id, text in document_lookup.items():

                    if doc_id != gold_id and keyword_match(

                        text,

                        keyword
                    ):

                        raise ValueError(

                            f"Ambiguous distractor: "

                            f"{example_id}"
                        )

            else:

                negative_count += 1

                if example["correct_document_id"] is not None:

                    raise ValueError(
                        f"Unexpected gold label: {example_id}"
                    )

                if example["expected_keyword"] is not None:

                    raise ValueError(
                        f"Unexpected keyword: {example_id}"
                    )

                if not is_abstention(

                    example["reference_answer"]
                ):

                    raise ValueError(

                        f"Invalid abstention: "

                        f"{example_id}"
                    )

            all_groups[group_id].append(example)

        if positive_count != expected_positive:

            raise ValueError(

                f"Invalid answerable count: "

                f"{split_name}"
            )

        if negative_count != expected_negative:

            raise ValueError(

                f"Invalid unanswerable count: "

                f"{split_name}"
            )

    # Verify all counterfactual pairs.

    for group_id, examples in all_groups.items():

        positive = [

            example

            for example in examples

            if example["answerable"]
        ]

        negative = [

            example

            for example in examples

            if not example["answerable"]
        ]

        if len(positive) != 4 or len(negative) != 1:

            raise ValueError(

                f"Invalid group distribution: "

                f"{group_id}"
            )

        negative_example = negative[0]

        matching = [

            example

            for example in positive

            if example["question"]

            == negative_example["question"]
        ]

        if len(matching) != 1:

            raise ValueError(

                f"Counterfactual pair missing: "

                f"{group_id}"
            )

        expected_fact = matching[0][
            "expected_keyword"
        ]

        # The negative version must not contain
        # the positive example's correct fact.

        for document in negative_example["documents"]:

            if keyword_match(

                document["text"],

                expected_fact
            ):

                raise ValueError(

                    f"Negative evidence leakage: "

                    f"{group_id}"
                )

    print("\nDATASET VALIDATION PASSED")

    print("No institution overlap between splits.")

    print("No fact-group overlap between splits.")

    print("No exact original benchmark overlap.")

    print("All counterfactual pairs validated.")


def summarize_split(examples, tokenizer):
    """Tokenize examples and collect dataset statistics."""

    encoded_examples = [

        encode_example(

            example,

            tokenizer
        )

        for example in examples
    ]

    lengths = [

        encoded["sequence_length"]

        for encoded in encoded_examples
    ]

    supervised_lengths = [

        encoded["answer_length"]

        for encoded in encoded_examples
    ]

    answerable = sum(

        example["answerable"]

        for example in examples
    )

    correct_positions = Counter(

        example["correct_document_id"]

        for example in examples

        if example["answerable"]
    )

    return {

        "examples": len(examples),

        "answerable": answerable,

        "unanswerable": (

            len(examples) - answerable
        ),

        "institutions": sorted({

            example["institution"]

            for example in examples
        }),

        "fact_groups": len({

            example["group_id"]

            for example in examples
        }),

        "categories": dict(

            Counter(

                example["category"]

                for example in examples
            )
        ),

        "gold_document_positions": dict(

            correct_positions
        ),

        "minimum_sequence_length": min(lengths),

        "maximum_sequence_length": max(lengths),

        "mean_sequence_length": round(

            mean(lengths),

            2
        ),

        "mean_supervised_tokens": round(

            mean(supervised_lengths),

            2
        )
    }


def main():

    print("=" * 70)

    print("RAG REPORT CARD — FINE-TUNING DATASET")

    print("=" * 70)

    splits = generate_dataset(seed=SEED)

    validate_dataset(splits)

    revision = get_model_revision()

    kwargs = {}

    if revision is not None:

        kwargs["revision"] = revision

    print(f"\nLoading tokenizer: {MODEL_NAME}")

    print(f"Model revision: {revision}")

    tokenizer = AutoTokenizer.from_pretrained(

        MODEL_NAME,

        **kwargs
    )

    metadata = {

        "source": (
            "Synthetic institutional "
            "context-grounded QA dataset"
        ),

        "model": MODEL_NAME,

        "model_revision": revision,

        "seed": SEED,

        "maximum_sequence_length": (

            MAX_SEQUENCE_LENGTH
        ),

        "context_documents_per_example": 2,

        "split_strategy": (
            "Disjoint fictional institutions "
            "and fact groups"
        ),

        "total_examples": sum(

            len(records)

            for records in splits.values()
        ),

        "splits": {}
    }

    TRAINING_DATA_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    for split_name, examples in splits.items():

        summary = summarize_split(

            examples,

            tokenizer
        )

        metadata["splits"][split_name] = summary

        output_path = (

            TRAINING_DATA_DIR

            / f"{split_name}.jsonl"
        )

        write_jsonl(

            output_path,

            examples
        )

        print("\n" + "-" * 70)

        print(f"SPLIT: {split_name.upper()}")

        print(

            f"Examples: "

            f"{summary['examples']}"
        )

        print(

            f"Answerable: "

            f"{summary['answerable']}"
        )

        print(

            f"Unanswerable: "

            f"{summary['unanswerable']}"
        )

        print(

            f"Institutions: "

            f"{len(summary['institutions'])}"
        )

        print(

            f"Maximum token length: "

            f"{summary['maximum_sequence_length']}"
        )

        print(

            f"Mean supervised tokens: "

            f"{summary['mean_supervised_tokens']}"
        )

        print(f"Saved: {output_path}")

    # Inspect one positive training example.

    sample = next(

        example

        for example in splits["train"]

        if example["answerable"]
    )

    encoded = encode_example(

        sample,

        tokenizer
    )

    supervised_ids = [

        token_id

        for token_id in encoded["labels"]

        if token_id != IGNORE_INDEX
    ]

    print("\n" + "=" * 70)

    print("SAMPLE TRAINING RECORD")

    print("=" * 70)

    print(

        json.dumps(

            sample,

            indent=4,

            ensure_ascii=False
        )
    )

    print(

        f"\nPrompt tokens: "

        f"{encoded['prompt_length']}"
    )

    print(

        f"Supervised answer tokens: "

        f"{encoded['answer_length']}"
    )

    print(

        "Decoded training target:",

        repr(

            tokenizer.decode(

                supervised_ids,

                skip_special_tokens=True
            )
        )
    )

    metadata_path = (

        TRAINING_DATA_DIR

        / "dataset_info.json"
    )

    with open(

        metadata_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metadata,

            file,

            indent=4,

            ensure_ascii=False
        )

    print("\n" + "=" * 70)

    print("DATASET PREPARATION COMPLETE")

    print("=" * 70)

    print(

        f"Total examples: "

        f"{metadata['total_examples']}"
    )

    print(

        f"Dataset metadata: "

        f"{metadata_path}"
    )


if __name__ == "__main__":
    main()