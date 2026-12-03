# 🌟 Hybrid RAG system on structured PersianQuAD

Welcome to a thoughtful exploration of **Retrieval Augmented Generation (RAG)** tailored specifically for the Persian language. ✨

This project isn't just about retrieving data; it's about understanding context. By combining the precision of **hybrid search** with the creativity of **Large Language Models (LLMs)**, we’ve built a system that minimizes hallucinations and delivers accurate, evidence-based answers. 🧠💡

### 🌊 How It Works
We utilize a powerful **Hybrid Search** approach that merges semantic (dense) and lexical (sparse) retrieval using the Pincone Vector DB. The magic lies in using **BGE-M3**, a versatile embedding model that generates both dense vectors and token weights simultaneously—offering the best of both worlds without extra cost. 🚀

---

### 🛠️ Key Features
*   **🔍 Smart Retrieval:** Utilizing **Pinecone** for efficient vector storage and retrieval and **LangChain** for orchestrating the RAG pipeline.
*   **💡 Reranking Step:** Using the model, nemotron-3.5-rerank-8b, to rerank retrieved chunks again, ensuring the retrieved chunks are in correct places.
*   **🧠 Optimized LLMs:** To reduce costs and run the proposed system on a server that has limited sources, we have selected the open-source gemma-4-E2B-it for generating contex-aware responses.
*   **📊 Rigorous Evaluation:** Validated against the **PersianQuAD** dataset using metrics like Answer Correctness, Faithfulness, and Context Precision to ensure reliability.

---

### 🌱 Why This Matters
In a world where AI is growing exponentially, language barriers shouldn't limit innovation. This pipeline offers a **fast, low-cost, and reliable** way to interact with Persian knowledge bases, proving that with the right architecture, we can achieve state-of-the-art results even in resource-constrained scenarios. 🌍❤️

### 🚀 Hybrid RAG Architecture Details

```text
                    Documents
                        │
                        ▼
             ┌─────────────────────┐
             │ Document Loading     │
             │                      │
             └──────────┬──────────┘
                        │String Documents
                        ▼
             ┌─────────────────────┐
             │ Document Splitting   │
             │ (TokenTextSplitter)  │
             └──────────┬──────────┘
                        │Document Splits/Chunks
                        ▼
             ┌─────────────────────┐
             │ Batch Embedding      │
             │(BGE-M3)              │
             └──────────┬──────────┘
                        │ Emebeddings
                        ▼
                  Batch Ingestion
                        │ 
                        ▼
             ┌─────────────────────┐
             │Batch storing embeddings
             | and chunk's metadata  |
             |                       |    
             |    Pinecone Vector DB | 
             |                       │ 
             │ Parallel hybrid search|
             | in pc:                |
             | dense vector index +  |
             | sparse inverted index |
             |          '            |
             |          'relevant    | 
             |          'documents   |        (alpha)
             |          '            │ <----[Hybrid Scaling]<----[Batch Emebddings]<---Questions    
             |       reranking step  | Parallel Quering with
                                       scaled dense and sparse vectors
             └──────────┬──────────┘  
                        │
                        ▼
                  RAG contexts
                        │
                        ▼
             ┌─────────────────────┐
             │ Batched HF LLM       │
             │ GPU: Q1...Q8         │
             └──────────┬──────────┘
                        │
                        ▼
                     ANSWERS
```

To perform RAG operations parallelly, we had to pipeline retrieval and generation using a ThreadPoolExecutor.

We want:

```text
Time →

Retrieval:  [Batch 1] [Batch 2] [Batch 3] [Batch 4]
                ↓
GPU:                [Batch 1] [Batch 2] [Batch 3] [Batch 4]
```

instead of:

```text
Retrieval:  [Batch 1] [Batch 2] [Batch 3] [Batch 4]
GPU:                                      [Batch 1][Batch 2][Batch 3][Batch 4]
```
---

### 📖 References
- https://arxiv.org/abs/2202.06219
- https://link.springer.com/article/10.1007/s10462-025-11122-z
- https://github.com/Dadmatech/DadmaTools
- https://huggingface.co/BAAI/bge-m3
- https://www.pinecone.io/learn/hybrid-search-intro
- https://python.langchain.com/docs/how_to/ensemble_retriever
- https://docs.langchain.com/oss/javascript/integrations/retrievers/bm25

---

### 💬 Maintainer Contact:
<a href="https://linktr.ee/amirhoseinsedaghati">https://linktr.ee/amirhoseinsedaghati</a>