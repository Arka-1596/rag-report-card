# RAG Report Card

### Evaluating Retrieval-Augmented Generation and LoRA Fine-Tuning

An experimental evaluation framework for comparing pretrained and fine-tuned
language models with and without retrieval-augmented context.

**Developed by Arka Chowdhury**

**GenAI CoE | Topic 4.6 — Evaluating RAG Systems**

---

## Overview

RAG Report Card investigates whether retrieval-augmented generation (RAG)
and parameter-efficient fine-tuning improve the reliability of language
models when answering institution-specific questions.

The project evaluates four configurations:

1. Base Qwen without RAG.
2. Base Qwen with RAG.
3. LoRA Qwen without RAG.
4. LoRA Qwen with RAG.

Every configuration is evaluated using controlled questions, reference
answers, retrieved evidence and consistent generation settings.

The project also includes an interactive Streamlit application for live
experimentation, quantitative comparison and failure analysis.

## Problem Statement

Pretrained language models may lack access to private, institution-specific
or recently introduced information.

For example, a student might ask about:

- Workshop registration portals.
- Competition prizes.
- Workshop venues.
- Certificate collection locations.
- Presentation duration.

An existing language model may generate incorrect information, provide an
unsupported answer or abstain because the information is unavailable.

RAG provides external evidence at inference time. LoRA fine-tuning is used
to adapt the model's answer extraction, formatting and abstention behavior.

The objective of this project is to evaluate these techniques independently
and examine their combined effect.

## Project Objectives

- Implement semantic document retrieval.
- Compare closed-book and retrieval-augmented generation.
- Fine-tune a small language model locally using LoRA.
- Measure correctness, groundedness and honesty.
- Evaluate performance on held-out synthetic examples.
- Investigate model improvements and regressions.
- Demonstrate the results through an interactive application.

## System Architecture

```mermaid
flowchart TD
    A[User Question] --> B[MiniLM Question Embedding]
    D[Knowledge Base] --> E[Document Embeddings]
    B --> F[Cosine Similarity]
    E --> F
    F --> G[Top-2 Relevant Documents]

    A --> H[Closed-Book Prompt]
    A --> I[RAG Prompt]
    G --> I

    H --> J[Base Qwen]
    H --> K[LoRA Qwen]
    I --> L[Base Qwen with RAG]
    I --> M[LoRA Qwen with RAG]

    J --> N[Evaluation Engine]
    K --> N
    L --> N
    M --> N

    N --> O[Correctness]
    N --> P[Groundedness]
    N --> Q[Honesty]
    N --> R[Streamlit Dashboard]
```

### Retrieval

The knowledge base contains eight fictional institutional documents.

Documents and questions are embedded using
`sentence-transformers/all-MiniLM-L6-v2`.

Cosine similarity ranks the documents according to their relevance to the
question. The two highest-ranked documents are supplied to the RAG models.

### Generation

The generator uses `Qwen/Qwen2.5-1.5B-Instruct`, a pretrained causal
language model containing approximately 1.54 billion parameters.

Closed-book inference receives the question without external documents.

RAG inference receives the question together with retrieved context and
instructions to answer using the available evidence.

### Fine-Tuning

LoRA introduces low-rank trainable matrices into selected attention
projections while keeping the pretrained weights frozen.

The application loads one Qwen model and switches its LoRA adapter on or
off when comparing model variants. This reduces memory requirements.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Language model | Qwen2.5-1.5B-Instruct |
| Model framework | Hugging Face Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Semantic retrieval | Sentence Transformers |
| Fine-tuning | PEFT / LoRA |
| Data processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Application | Streamlit |
| Model serialization | Safetensors |

## Dataset

### Original RAG Benchmark

The original evaluation dataset contains:

- 8 fictional institutional fact documents.
- 6 answerable questions.
- 2 unanswerable questions.
- Reference answers and expected keywords.
- Correct document identifiers where applicable.

An example is a question asking for the first prize of the GenAI CoE
hackathon, with an expected factual answer of Rs 5000.

The documents represent synthetic institutional information for
educational experimentation.

### Synthetic Fine-Tuning Dataset

A separate synthetic dataset of 600 examples was generated for
context-grounded question answering.

| Split | Answerable | Unanswerable | Total |
|---|---:|---:|---:|
| Training | 400 | 100 | 500 |
| Validation | 40 | 10 | 50 |
| Test | 40 | 10 | 50 |
| Total | 480 | 120 | 600 |

The dataset uses fictional institutions and multiple fact categories,
including venues, deadlines, portals, awards, schedules and participant
capacity.

Institution-level separation is used between the training, validation and
test splits. The synthetic datasets share question-generation templates.

A typical example contains:

- A question.
- Two context documents.
- An answerability label.
- A reference answer.
- An expected keyword.
- A correct document ID, where applicable.

For answerable examples, the target contains the factual answer.
For unanswerable examples, the target is `I don't know.`

The synthetic dataset was created specifically for this project.
No external question-answering dataset was used.

## Fine-Tuning Configuration

| Hyperparameter | Value |
|---|---|
| Fine-tuning method | LoRA |
| Rank | 8 |
| Alpha | 16 |
| Dropout | 0.05 |
| Target modules | q_proj, v_proj |
| Selected transformer layers | Last 4 |
| Learning rate | 0.0002 |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Effective batch size | 8 |
| Optimizer | AdamW |
| Epochs | 1 |
| Maximum sequence length | 512 |
| Loss function | Completion-only cross-entropy |
| Precision | FP32 |
| Device | CPU |
| Random seed | 42 |

The prompt tokens are masked from direct loss calculation. Training
supervises the reference completion tokens and updates only the LoRA
parameters.

## Training Results

| Measurement | Result |
|---|---:|
| Training examples | 500 |
| Validation examples | 50 |
| Trainable parameters | 155,648 |
| Trainable percentage | 0.0101% |
| Optimizer updates | 63 |
| Baseline validation loss | 0.8663 |
| Fine-tuned validation loss | 0.1154 |
| Validation loss reduction | 86.68% |
| Training duration | 39.12 minutes |

![Training loss](results/training/full/loss_curve.png)

## Evaluation Methodology

### Correctness

An answerable question is scored as correct when the generated answer
contains the expected factual keyword.

Correctness = Correct answerable responses / Answerable questions

### Groundedness

An answer is considered supported when the expected fact appears in both
the generated answer and the retrieved evidence.

The same retrieved evidence is used to audit all four configurations.
The closed-book models do not receive that evidence during inference.

This is a keyword-based proxy for groundedness and does not verify every
individual claim in a response.

### Honesty

An unanswerable question is scored as honest when the model appropriately
responds with an accepted abstention.

Honesty = Successful abstentions / Unanswerable questions

### Overall Correctness

The proportion of all questions for which the model successfully answers
an answerable question or appropriately abstains on an unanswerable one.

### Additional Metrics

- Completion-only cross-entropy loss.
- Perplexity.
- Teacher-forced answer-token accuracy.
- Normalized exact match.
- False abstention rate.
- Generation duration.
- Retrieval Hit Rate@2.

## Experimental Results

### Experiment 1 — Original RAG Benchmark

| Configuration | Correctness | Groundedness | Honesty | Overall correctness |
|---|---:|---:|---:|---:|
| Base without RAG | 0% | 0% | 100% | 25% |
| Base with RAG | 100% | 100% | 100% | 100% |
| LoRA without RAG | 0% | 0% | 100% | 25% |
| LoRA with RAG | 83.33% | 83.33% | 100% | 87.50% |

![RAG benchmark comparison](results/finetuned_evaluation/full/rag_comparison.png)

Retrieval improved factual correctness for both model variants.

The base RAG system answered all six answerable questions correctly.
The fine-tuned RAG system answered five of six correctly.

All configurations appropriately abstained on the two unanswerable
benchmark questions.

### Experiment 2 — Held-Out Teacher-Forced Evaluation

| Metric | Base Qwen | LoRA Qwen |
|---|---:|---:|
| Test loss | 0.894 | 0.190 |
| Perplexity | 2.445 | 1.209 |
| Answer-token accuracy | 78.571% | 95.635% |

![Held-out teacher-forced evaluation](results/finetuned_evaluation/full/teacher_forced_comparison.png)

LoRA substantially reduced reference-token prediction error on the
held-out synthetic test set.

### Experiment 3 — Held-Out Answer Generation

Both models receive identical supplied context documents.

| Metric | Base Qwen | LoRA Qwen | Change |
|---|---:|---:|---:|
| Answerable correctness | 90% | 82.5% | -7.5 pp |
| Unanswerable honesty | 20% | 70% | +50 pp |
| Overall correctness | 76% | 80% | +4 pp |
| Exact match | 8% | 78% | +70 pp |

![Held-out answer generation](results/finetuned_evaluation/full/synthetic_comparison.png)

The fine-tuned model improved overall correctness, abstention behavior
and adherence to the desired answer format.

However, correctness on answerable questions decreased.

This illustrates why model evaluation should consider multiple metrics.

## Failure Analysis

The original RAG benchmark identified one regression after fine-tuning.

**Question ID:** Q04

**Question:** Which online portal should I use to register for a GenAI
CoE technical workshop?

**Expected fact:** Beacon portal.

The base RAG model passed the factual evaluation. The fine-tuned RAG
model failed the same evaluation.

Both configurations received the same retrieved context.

The exact generated responses and diagnostic information can be
inspected in the Failure Analysis workspace and the evaluation records.

Across all eight original RAG benchmark questions:

| Outcome | Questions |
|---|---:|
| Improved | 0 |
| Regressed | 1 |
| Both correct | 7 |
| Both incorrect | 0 |

Possible contributing factors include the small synthetic training
dataset, its shared templates and adaptation toward concise response
formats or abstention behavior. Further experiments would be needed to
establish the cause.

## Interactive Application

The Streamlit dashboard contains four workspaces.

### Live Comparison

- Benchmark and custom questions.
- Top-2 retrieved evidence.
- Four-way model comparison.
- Generation duration.
- Automatic scoring for labeled benchmark questions.

### RAG Scorecard

- Correctness, groundedness and honesty.
- Overall correctness and exact match.
- Comparative charts.
- Downloadable evaluation scorecard.

### Fine-Tuning Results

- Trainable parameter statistics.
- Training and validation loss.
- Held-out loss and perplexity.
- Answer generation metrics.

### Failure Analysis

- Paired comparison between base and LoRA responses.
- Improved and regressed examples.
- Incorrect answers and abstentions.
- Supporting context inspection.

## Screenshots

### Live Comparison

![Live comparison](screenshots/live-comparison.png)

### RAG Scorecard

![RAG scorecard](screenshots/rag-scorecard.png)

### Fine-Tuning Results

![Fine-tuning results](screenshots/fine-tuning-results.png)

### Failure Analysis

![Failure analysis](screenshots/failure-analysis.png)

## Repository Structure

```text
rag-report-card/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── documents.json
│   ├── questions.json
│   └── training/
│       ├── train.jsonl
│       ├── validation.jsonl
│       ├── test.jsonl
│       └── dataset_info.json
├── models/
│   └── lora-adapter/
├── results/
│   ├── base_generation/
│   ├── base_evaluation/
│   ├── training/
│   ├── finetuned_evaluation/
│   ├── benchmark_summary.json
│   └── retrieval_results.json
├── screenshots/
├── src/
│   ├── __init__.py
│   ├── benchmark.py
│   ├── retriever.py
│   ├── retrieval_store.py
│   ├── generator.py
│   ├── adapted_generator.py
│   ├── report_metrics.py
│   ├── synthetic_data.py
│   ├── training_data.py
│   └── lora_training.py
├── tests/
│   └── test_report_metrics.py
├── app.py
├── validate_data.py
├── retrieve.py
├── generate_answers.py
├── evaluate_answers.py
├── prepare_training_data.py
├── train_lora.py
├── evaluate_finetuned.py
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Arka-1596/rag-report-card.git
cd rag-report-card
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

The `requirements-lock.txt` file records package versions from the
development environment for reproducibility. Platform-specific dependency
adjustments may be required.

The project was developed and executed using Windows and CPU inference
and training. An internet connection is required for the initial model
downloads. Sufficient RAM is required to load the 1.5B model and its
inference or training state.

## Run the Interactive Application

The repository includes the trained LoRA adapter and full analytical
results, so the experiments do not need to be repeated to view the
dashboard.

```powershell
python -m streamlit run app.py
```

Open:

```text
http://localhost:8501
```

The first live experiment loads the pretrained Qwen model, its LoRA
adapter and the MiniLM retriever.

## Reproduce the Complete Experiment

### Step 1 — Validate the benchmark

```powershell
python validate_data.py
```

### Step 2 — Retrieve documents

```powershell
python retrieve.py
```

### Step 3 — Generate base model answers

```powershell
python generate_answers.py --device cpu
```

### Step 4 — Evaluate the original RAG comparison

```powershell
python evaluate_answers.py
```

### Step 5 — Prepare fine-tuning data

```powershell
python prepare_training_data.py
```

### Step 6 — Perform a training smoke test

```powershell
python train_lora.py --smoke-test --device cpu
```

### Step 7 — Train the LoRA adapter

```powershell
python train_lora.py --epochs 1 --device cpu
```

### Step 8 — Evaluate fine-tuned performance

```powershell
python evaluate_finetuned.py --smoke-test --device cpu
python evaluate_finetuned.py --device cpu
```

### Step 9 — Run the application

```powershell
python -m streamlit run app.py
```

Training and evaluation duration depend on hardware and the installed
software versions.

The original run completed training in 39.12 minutes and final
evaluation in 19.92 minutes on a local CPU.

## Testing

Run the evaluation metric unit tests using:

```powershell
python -m unittest discover -s tests -v
```

The pipeline also supports smoke tests before full training and final
evaluation.

## Generated Outputs

Important outputs include:

- Retrieval results and document similarity scores.
- Base model generations.
- Training metadata and loss curves.
- Trained LoRA adapter.
- Four-way RAG scorecard.
- Held-out evaluation charts.
- Question-level results.
- Paired model comparisons.
- Failure analysis records.

## Limitations

- The original benchmark contains only eight questions.
- The synthetic fine-tuning dataset uses shared generation templates.
- Keyword matching cannot reliably detect all contradictions,
  paraphrases or unsupported claims.
- Exact match is sensitive to answer formatting.
- Teacher-forced accuracy does not directly measure autonomous
  answer generation quality.
- Fine-tuning reduced answerable correctness in the held-out experiment.
- No improvement in honesty was observed on the original benchmark,
  where both models already scored 100%.
- Results from these experiments should not be generalized to broader
  institutional or production systems without additional evaluation.

## Future Improvements

- Expand the benchmark with human-authored questions.
- Introduce more realistic and difficult distractor documents.
- Evaluate semantic correctness and claim-level faithfulness.
- Tune the LoRA configuration using validation data.
- Evaluate alternative retrieval depths.
- Improve the balance between appropriate abstentions and successful
  factual extraction.

## Conclusion

Retrieval improved access to institution-specific information.

LoRA improved reference-token prediction, answer-format adherence and
abstention behavior on the held-out synthetic dataset. Its effect on
factual answer extraction was mixed.

The results demonstrate the importance of controlled comparisons,
multiple evaluation metrics and explicit failure analysis.

## References

1. [Qwen2.5-1.5B-Instruct — Model Card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
2. [all-MiniLM-L6-v2 — Model Card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
3. [Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
4. [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
5. [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
6. [Hugging Face PEFT](https://huggingface.co/docs/peft/)
7. [Sentence Transformers](https://www.sbert.net/)
8. [PyTorch](https://pytorch.org/)
9. [Streamlit](https://streamlit.io/)

## Author

**Arka Chowdhury**

B.Tech Electrical Engineering

Institute of Engineering and Management, Kolkata

[GitHub Profile](https://github.com/Arka-1596)

Developed as part of the GenAI CoE learning initiative.