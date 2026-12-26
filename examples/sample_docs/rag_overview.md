# Retrieval-Augmented Generation (RAG) Overview

Retrieval-Augmented Generation combines information retrieval with text generation so that answers are grounded in external documents rather than relying solely on parametric model weights.

## Core Stages

1. **Ingestion**: Documents such as PDF, DOCX, TXT, and Markdown are parsed into a unified text and metadata representation.
2. **Chunking**: Long documents are split into smaller, overlapping or semantically bounded chunks while preserving source metadata such as filename and page number.
3. **Embedding & Indexing**: Each chunk is converted into a dense numerical vector and stored in a vector store.
4. **Retrieval**: A user query is embedded into the same vector space and compared against stored vectors using cosine similarity or Euclidean distance.
5. **Grounded Generation**: The top-K retrieved chunks are formatted with citation tags and passed to a language model to synthesize a grounded answer.
