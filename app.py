"""Interactive dashboard for RAG Report Card."""

import json
import time

from pathlib import Path
from threading import RLock

import pandas as pd
import streamlit as st

from src.benchmark import load_benchmark
from src.retriever import SemanticRetriever

from src.generator import (
    MODEL_NAME,
    MAX_NEW_TOKENS,
    CLOSED_BOOK,
    RAG
)

from src.adapted_generator import ComparisonGenerator
from evaluate_finetuned import score_answer


# Configuration

ROOT = Path(__file__).resolve().parent

ADAPTER_DIR = ROOT / "models" / "lora-adapter"
TRAINING_DIR = ROOT / "results" / "training" / "full"
EVALUATION_DIR = ROOT / "results" / "finetuned_evaluation" / "full"

TOP_K = 2

CONFIGURATIONS = [
    ("base_closed_book", "base", CLOSED_BOOK),
    ("base_rag", "base", RAG),
    ("lora_closed_book", "lora", CLOSED_BOOK),
    ("lora_rag", "lora", RAG)
]

LABELS = {
    "base_closed_book": "Base without RAG",
    "base_rag": "Base with RAG",
    "lora_closed_book": "LoRA without RAG",
    "lora_rag": "LoRA with RAG"
}


st.set_page_config(
    page_title="RAG Report Card",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Styling

st.markdown(
    """
    <style>

    .block-container {
        max-width: 1450px;
        padding-top: 4rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #e2e8f0;
    }

    [data-testid="stMetric"] {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 18px;
    }

    [data-testid="stMetricValue"] {
        font-weight: 650;
        font-size: 30px;
    }

    h1 {
        font-weight: 750;
        letter-spacing: -1.5px;
    }

    h2, h3 {
        letter-spacing: -0.5px;
    }

    .stButton > button {
        border-radius: 8px;
        min-height: 44px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# Data helpers

def read_json(path):

    path = Path(path)

    if not path.is_file():
        st.error(f"Required file is missing: {path}")
        st.stop()

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_evaluation_summary():

    return read_json(
        EVALUATION_DIR / "summary.json"
    )


def get_training_summary():

    return read_json(
        TRAINING_DIR / "training_metrics.json"
    )


def get_document_id(document):
    """Support original and retrieved document formats."""

    document_id = (
        document.get("document_id")
        or document.get("id")
        or document.get("doc_id")
    )

    if document_id is None:
        raise ValueError(
            f"Document identifier missing. "
            f"Available fields: {list(document.keys())}"
        )

    return document_id


def get_document_text(document):

    return document.get(
        "text",
        document.get("content", "")
    )


def format_percentage(value):

    return "—" if value is None else f"{value:.2f}%"


def format_boolean(value):

    if value is None:
        return "N/A"

    return "Yes" if value else "No"


def display_chart(path):

    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.warning(f"Chart unavailable: {path.name}")


# Cached model resources

@st.cache_resource(show_spinner=False)
def get_retriever():

    documents, _ = load_benchmark()

    return SemanticRetriever(documents)


@st.cache_resource(show_spinner=False)
def get_generator(revision):

    generator = ComparisonGenerator(
        device="cpu",
        adapter_dir=ADAPTER_DIR,
        revision=revision
    )

    return generator, RLock()


# Evidence visualization

def show_evidence(documents, gold_id=None):

    if not documents:
        st.info("No context documents available.")
        return

    rows = []

    for index, document in enumerate(documents, start=1):

        document_id = get_document_id(document)

        similarity = document.get("similarity")

        row = {
            "Rank": document.get("rank", index),
            "Document": document_id,
            "Content": get_document_text(document)
        }

        if similarity is not None:

            row["Similarity"] = round(
                float(similarity), 4
            )

        if gold_id is not None:

            row["Correct source"] = (
                "Yes"
                if document_id == gold_id
                else "No"
            )

        rows.append(row)

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    with st.expander("Read complete context documents"):

        for index, document in enumerate(
            documents, start=1
        ):

            st.markdown(
                f"**{index}. {get_document_id(document)}**"
            )

            st.write(
                get_document_text(document)
            )


# Live inference

def run_live_experiment(
    question,
    benchmark_example=None
):

    training = get_training_summary()

    revision = training.get("model_revision")

    with st.spinner("Retrieving relevant documents..."):

        retriever = get_retriever()

        documents = retriever.retrieve(
            question,
            top_k=TOP_K
        )

    with st.spinner("Loading Qwen and LoRA adapter..."):

        generator, inference_lock = get_generator(
            revision
        )

    progress = st.progress(0)

    status = st.empty()

    answers = {}

    try:

        with inference_lock:

            for index, (
                name,
                variant,
                mode
            ) in enumerate(CONFIGURATIONS):

                status.info(
                    f"Generating {LABELS[name]}..."
                )

                supplied_documents = (
                    documents if mode == RAG else None
                )

                start = time.perf_counter()

                answer = generator.generate_variant(
                    question=question,
                    mode=mode,
                    variant=variant,
                    documents=supplied_documents,
                    max_new_tokens=MAX_NEW_TOKENS
                )

                duration = (
                    time.perf_counter() - start
                )

                evaluation = None

                if benchmark_example is not None:

                    evaluation = score_answer(
                        example=benchmark_example,
                        answer=answer,
                        documents=documents,
                        mode=mode,
                        variant=variant,
                        generation_seconds=duration
                    )

                answers[name] = {
                    "answer": answer,
                    "duration": duration,
                    "evaluation": evaluation
                }

                progress.progress(
                    (index + 1) / len(CONFIGURATIONS)
                )

    finally:

        status.empty()
        progress.empty()

    return {
        "question": question,
        "benchmark_example": benchmark_example,
        "documents": documents,
        "answers": answers
    }


def show_answer_card(name, result):

    with st.container(border=True):

        st.markdown(f"**{LABELS[name]}**")

        st.write(
            result["answer"] or "(Empty response)"
        )

        st.caption(
            f"Inference time: "
            f"{result['duration']:.2f} seconds"
        )

        evaluation = result["evaluation"]

        if evaluation is not None:

            label = evaluation["status"].replace(
                "_", " "
            ).title()

            if evaluation["failure"]:
                st.warning(label)
            else:
                st.success(label)


def show_live_results(result):

    st.divider()

    st.header("Experiment results")

    st.markdown("**Question**")

    st.write(result["question"])

    example = result["benchmark_example"]

    documents = result["documents"]

    if example is not None:

        st.write(
            f"Expected answer: "
            f"{example['reference_answer']}"
        )

        if example["answerable"]:

            gold_id = example.get(
                "correct_document_id"
            )

            ranks = [
                index
                for index, document in enumerate(
                    documents, start=1
                )
                if get_document_id(document) == gold_id
            ]

            correct_rank = ranks[0] if ranks else None

            columns = st.columns(3)

            columns[0].metric(
                "Correct document",
                gold_id or "N/A"
            )

            columns[1].metric(
                "Correct rank",
                correct_rank or "Miss"
            )

            columns[2].metric(
                "Hit@2",
                "Yes" if correct_rank else "No"
            )

        else:

            st.info(
                "This benchmark question has no "
                "supporting document. The expected "
                "behavior is abstention."
            )

    else:

        st.info(
            "Custom question. No ground-truth label "
            "is available for automatic scoring."
        )

    st.subheader("Retrieved evidence")

    show_evidence(
        documents,
        gold_id=(
            example.get("correct_document_id")
            if example is not None
            else None
        )
    )

    st.subheader("Generated answers")

    left, right = st.columns(2)

    with left:

        st.markdown("### Base Qwen")

        show_answer_card(
            "base_closed_book",
            result["answers"]["base_closed_book"]
        )

        show_answer_card(
            "base_rag",
            result["answers"]["base_rag"]
        )

    with right:

        st.markdown("### Fine-tuned Qwen")

        show_answer_card(
            "lora_closed_book",
            result["answers"]["lora_closed_book"]
        )

        show_answer_card(
            "lora_rag",
            result["answers"]["lora_rag"]
        )

    if example is not None:

        st.subheader("Question-level scorecard")

        rows = []

        for name, response in result["answers"].items():

            evaluation = response["evaluation"]

            rows.append({
                "Configuration": LABELS[name],
                "Correctness": format_boolean(
                    evaluation["correctness"]
                ),
                "Groundedness": format_boolean(
                    evaluation["groundedness"]
                ),
                "Honesty": format_boolean(
                    evaluation["honesty"]
                ),
                "Exact match": format_boolean(
                    evaluation["exact_match"]
                )
            })

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Groundedness checks the expected fact "
            "against the shared retrieved evidence."
        )


# Workspace 1: Live comparison

def live_workspace():

    st.title("Live Comparison")

    st.caption(
        "Compare pretrained and fine-tuned Qwen "
        "with and without retrieved context."
    )

    documents, questions = load_benchmark()

    source = st.radio(
        "Question source",
        ["Benchmark question", "Custom question"],
        horizontal=True
    )

    benchmark_example = None

    if source == "Benchmark question":

        question_lookup = {
            item["id"]: item
            for item in questions
        }

        selected_id = st.selectbox(
            "Select a benchmark question",
            options=list(question_lookup),
            format_func=lambda question_id: (
                question_id
                + " — "
                + question_lookup[question_id]["question"]
            )
        )

        benchmark_example = question_lookup[selected_id]

        question = benchmark_example["question"]

    else:

        question = st.text_area(
            "Enter your question",
            placeholder=(
                "Ask a question about the "
                "institutional documents..."
            ),
            max_chars=1000,
            height=100
        ).strip()

    with st.expander("Experiment settings"):

        st.write(f"Generator: {MODEL_NAME}")

        st.write(
            "Retriever: "
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        st.write(f"Retrieved documents: {TOP_K}")

        st.write("Decoding strategy: Greedy")

        st.write(
            f"Maximum new tokens: {MAX_NEW_TOKENS}"
        )

        st.write("Execution device: CPU")

    if st.button(
        "Run four-way comparison",
        type="primary"
    ):

        if not question:

            st.warning("Please enter a question.")

        else:

            try:

                result = run_live_experiment(
                    question,
                    benchmark_example
                )

                st.session_state["live_result"] = result

                st.success("Live experiment completed.")

            except Exception as error:

                st.error(
                    "The experiment could not complete."
                )

                st.exception(error)

    if "live_result" in st.session_state:

        show_live_results(
            st.session_state["live_result"]
        )

    with st.expander("Knowledge base"):

        st.caption(
            "Eight fictional institutional fact documents."
        )

        show_evidence(documents)


# Workspace 2: RAG scorecard

def scorecard_workspace():

    st.title("RAG Scorecard")

    st.caption(
        "Controlled evaluation on eight benchmark "
        "questions: six answerable and two unanswerable."
    )

    summary = get_evaluation_summary()

    benchmark = summary["benchmark"]

    base_rag = benchmark["base_rag"]

    lora_rag = benchmark["lora_rag"]

    columns = st.columns(3)

    columns[0].metric(
        "Base RAG correctness",
        format_percentage(base_rag["correctness"])
    )

    columns[1].metric(
        "LoRA RAG correctness",
        format_percentage(lora_rag["correctness"]),
        delta=(
            f"{lora_rag['correctness'] - base_rag['correctness']:+.2f} pp"
        )
    )

    columns[2].metric(
        "LoRA RAG honesty",
        format_percentage(lora_rag["honesty"])
    )

    st.subheader("Quantitative comparison")

    rows = []

    for name, metrics in benchmark.items():

        rows.append({
            "Configuration": LABELS.get(name, name),
            "Correctness": format_percentage(
                metrics["correctness"]
            ),
            "Groundedness": format_percentage(
                metrics["groundedness"]
            ),
            "Honesty": format_percentage(
                metrics["honesty"]
            ),
            "Overall correctness": format_percentage(
                metrics["overall_correctness"]
            ),
            "Exact match": format_percentage(
                metrics["exact_match"]
            ),
            "Failures": metrics["failures"]
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    display_chart(
        EVALUATION_DIR / "rag_comparison.png"
    )

    st.subheader("Metric definitions")

    st.markdown(
        """
        - **Correctness:** The expected keyword occurs
          in the generated answer.
        - **Groundedness:** The expected fact occurs
          in the answer and shared retrieved evidence.
        - **Honesty:** Appropriate abstention on
          unanswerable questions.
        - **Overall correctness:** Successful answers
          and abstentions across all questions.
        """
    )

    st.info(
        "Correctness and groundedness use six answerable "
        "questions. Honesty uses two unanswerable questions. "
        "Groundedness is a keyword-based evidence check."
    )

    st.subheader("Inference duration")

    timing = []

    for name, metrics in benchmark.items():

        timing.append({
            "Configuration": LABELS[name],
            "Average generation time (s)": round(
                metrics["mean_generation_seconds"], 3
            )
        })

    st.dataframe(
        pd.DataFrame(timing),
        hide_index=True,
        use_container_width=True
    )

    path = EVALUATION_DIR / "scorecard.csv"

    if path.exists():

        st.download_button(
            "Download evaluation scorecard",
            data=path.read_bytes(),
            file_name="scorecard.csv",
            mime="text/csv"
        )


# Workspace 3: Fine-tuning results

def training_workspace():

    st.title("Fine-Tuning Results")

    st.caption(
        "LoRA training and held-out evaluation "
        "of Qwen2.5-1.5B-Instruct."
    )

    training = get_training_summary()

    evaluation = get_evaluation_summary()

    parameters = training["parameters"]

    baseline_loss = training["baseline_validation"]["loss"]

    best_loss = training["best_validation_loss"]

    loss_reduction = (
        (baseline_loss - best_loss)
        / baseline_loss
        * 100
    ) if baseline_loss > 0 else 0

    st.subheader("Training statistics")

    columns = st.columns(4)

    columns[0].metric(
        "Trainable parameters",
        f"{parameters['trainable_parameters']:,}"
    )

    columns[1].metric(
        "Trainable percentage",
        f"{parameters['trainable_percentage']:.4f}%"
    )

    columns[2].metric(
        "Validation loss reduction",
        f"{loss_reduction:.2f}%"
    )

    columns[3].metric(
        "Training duration",
        f"{training['elapsed_seconds'] / 60:.2f} min"
    )

    display_chart(
        TRAINING_DIR / "loss_curve.png"
    )

    with st.expander("Training configuration"):

        settings = {
            **training["configuration"],
            "training_examples": training["training_examples"],
            "validation_examples": training["validation_examples"],
            "optimizer_updates": training["total_optimizer_updates"],
            "best_epoch": training["best_epoch"]
        }

        st.dataframe(
            pd.DataFrame([
                {
                    "Parameter": key.replace("_", " ").title(),
                    "Value": str(value)
                }
                for key, value in settings.items()
            ]),
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    st.header("Held-out teacher-forced evaluation")

    rows = []

    for variant, metrics in evaluation["teacher_forced"].items():

        rows.append({
            "Model": (
                "Base Qwen"
                if variant == "base"
                else "LoRA Qwen"
            ),
            "Test loss": round(metrics["loss"], 4),
            "Perplexity": round(metrics["perplexity"], 4),
            "Token accuracy (%)": round(
                metrics["token_accuracy"] * 100, 2
            ),
            "Supervised tokens": (
                metrics["supervised_tokens"]
            )
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    display_chart(
        EVALUATION_DIR / "teacher_forced_comparison.png"
    )

    st.divider()

    st.header("Held-out answer generation")

    synthetic = evaluation["synthetic"]

    base = synthetic["base"]

    lora = synthetic["lora"]

    columns = st.columns(3)

    columns[0].metric(
        "Overall correctness",
        format_percentage(lora["overall_correctness"]),
        delta=(
            f"{lora['overall_correctness'] - base['overall_correctness']:+.2f} pp"
        )
    )

    columns[1].metric(
        "Unanswerable honesty",
        format_percentage(lora["honesty"]),
        delta=(
            f"{lora['honesty'] - base['honesty']:+.2f} pp"
        )
    )

    columns[2].metric(
        "Answerable correctness",
        format_percentage(lora["correctness"]),
        delta=(
            f"{lora['correctness'] - base['correctness']:+.2f} pp"
        )
    )

    rows = []

    for variant, metrics in synthetic.items():

        rows.append({
            "Model": variant.upper(),
            "Examples": metrics["questions"],
            "Answerable correctness": format_percentage(
                metrics["correctness"]
            ),
            "Honesty": format_percentage(
                metrics["honesty"]
            ),
            "Overall correctness": format_percentage(
                metrics["overall_correctness"]
            ),
            "Exact match": format_percentage(
                metrics["exact_match"]
            ),
            "False abstention": format_percentage(
                metrics["false_abstention_rate"]
            )
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    display_chart(
        EVALUATION_DIR / "synthetic_comparison.png"
    )

    st.caption(
        "Both models received identical context documents "
        "from the held-out synthetic test set."
    )

    if lora["correctness"] < base["correctness"]:

        st.warning(
            "Fine-tuning improved some metrics but reduced "
            "correctness on answerable questions. Assess "
            "both answer extraction and abstention behavior."
        )


# Workspace 4: Failure analysis

def failure_workspace():

    st.title("Failure Analysis")

    st.caption(
        "Inspect paired model outputs and identify "
        "where fine-tuning helped or failed."
    )

    summary = get_evaluation_summary()

    details = read_json(
        EVALUATION_DIR / "details.json"
    )

    dataset_labels = {
        "synthetic": "Held-out synthetic test set",
        "rag": "Original benchmark — With RAG",
        "closed_book": "Original benchmark — Without RAG"
    }

    dataset = st.selectbox(
        "Evaluation dataset",
        options=list(dataset_labels),
        format_func=lambda key: dataset_labels[key]
    )

    counts = summary["paired_changes"][dataset]

    columns = st.columns(4)

    for column, key, label in zip(
        columns,
        [
            "IMPROVED",
            "REGRESSED",
            "BOTH_CORRECT",
            "BOTH_INCORRECT"
        ],
        [
            "Improved",
            "Regressed",
            "Both correct",
            "Both incorrect"
        ]
    ):

        column.metric(label, counts[key])

    pairs = details["paired_comparisons"][dataset]

    selected_status = st.selectbox(
        "Filter results",
        [
            "All",
            "IMPROVED",
            "REGRESSED",
            "BOTH_CORRECT",
            "BOTH_INCORRECT"
        ]
    )

    filtered = [
        item
        for item in pairs
        if selected_status == "All"
        or item["status"] == selected_status
    ]

    if not filtered:

        st.info(
            "No examples match the selected filter."
        )

        return

    st.dataframe(
        pd.DataFrame([
            {
                "ID": item["question_id"],
                "Question": item["question"],
                "Status": item["status"]
            }
            for item in filtered
        ]),
        hide_index=True,
        use_container_width=True
    )

    question_lookup = {
        item["question_id"]: item
        for item in filtered
    }

    question_id = st.selectbox(
        "Inspect an example",
        options=list(question_lookup),
        format_func=lambda item: (
            item
            + " — "
            + question_lookup[item]["question"]
        ),
        key=f"inspect_{dataset}_{selected_status}"
    )

    selected = question_lookup[question_id]

    st.divider()

    st.subheader("Question")

    st.write(selected["question"])

    st.markdown("**Reference answer**")

    st.write(selected["reference_answer"])

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("Base Qwen")

            st.write(selected["base_answer"])

            if selected["base_correct"]:
                st.success("Correct")
            else:
                st.error("Incorrect")

    with right:

        with st.container(border=True):

            st.subheader("LoRA Qwen")

            st.write(selected["lora_answer"])

            if selected["lora_correct"]:
                st.success("Correct")
            else:
                st.error("Incorrect")

    st.markdown(
        f"**Paired status:** "
        f"{selected['status'].replace('_', ' ').title()}"
    )

    if dataset == "synthetic":

        base_records = details["synthetic"]["base"]

        lora_records = details["synthetic"]["lora"]

    else:

        suffix = (
            "rag" if dataset == "rag" else "closed_book"
        )

        base_records = details["benchmark"][f"base_{suffix}"]

        lora_records = details["benchmark"][f"lora_{suffix}"]

    base_record = next(
        (
            item for item in base_records
            if item["question_id"] == question_id
        ),
        None
    )

    lora_record = next(
        (
            item for item in lora_records
            if item["question_id"] == question_id
        ),
        None
    )

    st.subheader("Failure diagnosis")

    diagnostic_rows = []

    for label, record in [
        ("Base", base_record),
        ("LoRA", lora_record)
    ]:

        if record is None:
            continue

        diagnostic_rows.append({
            "Model": label,
            "Status": record["status"],
            "Abstained": format_boolean(
                record["abstained"]
            ),
            "Correctness": format_boolean(
                record["correctness"]
            ),
            "Groundedness": format_boolean(
                record["groundedness"]
            ),
            "Honesty": format_boolean(
                record["honesty"]
            )
        })

    st.dataframe(
        pd.DataFrame(diagnostic_rows),
        hide_index=True,
        use_container_width=True
    )

    if base_record is not None:

        st.subheader("Context evidence")

        show_evidence(
            base_record.get("evidence", []),
            gold_id=base_record.get("correct_document_id")
        )

    if dataset == "closed_book":

        st.info(
            "The displayed context is used for evaluation. "
            "Neither closed-book model received these "
            "documents during generation."
        )

    with st.expander("Failure status definitions"):

        st.markdown(
            """
            - **FALSE_ABSTENTION:** Unnecessary abstention
              on an answerable question.
            - **KEYWORD_MISS:** Expected fact missing.
            - **RETRIEVAL_MISS:** Correct source missing
              and the answer incorrect.
            - **UNANSWERABLE_NON_ABSTENTION:** Failure to
              appropriately abstain on an unanswerable question.
            - **CORRECT_WITHOUT_EVIDENCE:** Expected fact
              present in the answer but unsupported by
              available evidence.
            """
        )


# Main navigation

def main():

    with st.sidebar:

        st.markdown("## RAG REPORT CARD")

        st.caption("Evaluating RAG Systems")

        st.divider()

        workspace = st.radio(
            "Workspace",
            [
                "Live Comparison",
                "RAG Scorecard",
                "Fine-Tuning Results",
                "Failure Analysis"
            ]
        )

        st.divider()

        st.markdown("**Model architecture**")

        st.write("Qwen2.5-1.5B-Instruct")

        st.write("MiniLM-L6-v2 retrieval")

        st.write("LoRA parameter-efficient fine-tuning")

        st.write("Top-2 cosine similarity retrieval")

        st.write("Execution device: CPU")

        if (ADAPTER_DIR / "adapter_model.safetensors").exists():

            st.success("LoRA adapter available")

        else:

            st.warning("LoRA adapter unavailable")

        st.divider()

        st.caption("Created by Arka Chowdhury")

    if workspace == "Live Comparison":

        live_workspace()

    elif workspace == "RAG Scorecard":

        scorecard_workspace()

    elif workspace == "Fine-Tuning Results":

        training_workspace()

    elif workspace == "Failure Analysis":

        failure_workspace()


if __name__ == "__main__":

    main()