import torch

from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 2


class SemanticRetriever:
    """Retrieve documents using semantic similarity."""

    def __init__(
        self,
        documents,
        model_name=MODEL_NAME
    ):

        if not documents:

            raise ValueError(
                "Document collection cannot be empty."
            )

        self.documents = documents

        self.model_name = model_name

        self.device = "cpu"

        print(
            f"\nLoading embedding model: "
            f"{self.model_name}"
        )

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device
        )

        document_texts = [

            document["text"]

            for document in self.documents

        ]

        # Encode all documents once.
        # Normalization makes dot product equivalent
        # to cosine similarity.

        self.document_embeddings = self.model.encode(

            document_texts,

            convert_to_tensor=True,

            normalize_embeddings=True,

            show_progress_bar=False

        )

        self.embedding_dimension = (
            self.document_embeddings.shape[1]
        )

        print(
            "Document embedding shape:",
            tuple(self.document_embeddings.shape)
        )

    @torch.inference_mode()
    def retrieve_many(
        self,
        questions,
        top_k=TOP_K
    ):
        """Retrieve top-k documents for multiple questions."""

        if not questions:

            raise ValueError(
                "Question collection cannot be empty."
            )

        if any(
            not question.strip()
            for question in questions
        ):

            raise ValueError(
                "Questions cannot be empty."
            )

        if not 1 <= top_k <= len(self.documents):

            raise ValueError(
                "Invalid retrieval depth."
            )

        # Convert all questions into normalized vectors.

        question_embeddings = self.model.encode(

            questions,

            convert_to_tensor=True,

            normalize_embeddings=True,

            show_progress_bar=False

        )

        # Matrix multiplication computes similarity
        # between every question and every document.
        #
        # Questions: (8, 384)
        # Documents: (8, 384)
        # Similarities: (8, 8)

        similarity_matrix = (

            question_embeddings

            @ self.document_embeddings.T

        )

        all_results = []

        for scores in similarity_matrix.tolist():

            # Rank by descending similarity.
            # Document IDs break exact-score ties.

            ranked_indices = sorted(

                range(len(self.documents)),

                key=lambda index: (

                    -scores[index],

                    self.documents[index]["id"]

                )

            )[:top_k]

            retrieved_documents = []

            for rank, index in enumerate(

                ranked_indices,

                start=1

            ):

                document = self.documents[index]

                retrieved_documents.append({

                    "rank": rank,

                    "document_id": document["id"],

                    "text": document["text"],

                    "similarity": float(scores[index])

                })

            all_results.append(
                retrieved_documents
            )

        return all_results

    def retrieve(
        self,
        question,
        top_k=TOP_K
    ):
        """Retrieve documents for a single live question."""

        return self.retrieve_many(

            [question],

            top_k=top_k

        )[0]