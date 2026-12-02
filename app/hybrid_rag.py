import gc
import os
from typing import List
from operator import itemgetter
import requests
import json
from uuid import uuid4
import re
from langchain_core.output_parsers import StrOutputParser
from concurrent.futures import ThreadPoolExecutor
import torch
from pinecone import Pinecone
from app.components.huggingface_components import HuggingFaceComponents
from app.components.langchain_components import LangchainComponents
from app.components.pinecone_components import PineconeComponents
from app.utils.util import (
    convert_defaultdict_to_dict,
    create_batch,
    normalize_for_matching
)

device = "cuda" if torch.cuda.is_available() else "cpu"


class HybridRAG(HuggingFaceComponents, LangchainComponents, PineconeComponents):
    def __init__(self, gen_model_name:str, embed_model_name:str, index_name:str, namespace:str, alpha:float=0.5):
        super(HybridRAG, self).__init__()

        self.GENERATION_MODEL_NAME = gen_model_name
        self.EMBEDDING_MODEL_NAME = embed_model_name
        self.PINECONE_INDEX_NAME = index_name.lower()
        self.PINECONE_NAMESPACE = namespace
        self.alpha = alpha
        self.index_obj = None
        self.all_async_results = None
        self.all_ids = None

        self.top_k = 10
        self.ingestion_batch_size = 50
        self.generation_chain_batch_size = 8
        self.retrieval_workers = 8

        self.GENERATION_KWARGS = {
            "max_new_tokens" : 512,
            "do_sample" : False,
            "num_return_sequences" : 1,
            "temperature" : 0.0,
            "top_p" : 0.0,
            "top_k" : 0,
            "num_beams" : 3,
            "no_repeat_ngram_size" : 2,
            "repetition_penalty" : 1.5,
            "early_stopping" : True,
            "use_cache" : True
        }
        self.EMBEDDING_KWARGS = {
            "encode_kwargs" : {"normalize_embeddings": False}
        }

        # 1. Initialize a Hugging Face Embedding Model, Chat Model, Tokenizer, Config, and Pipeline
        # self.hf_embedding_model, self.tokenizer, self.config, self.model, self.hf_pipe = None, None, None, None, None
        # self.hf_embedding_model, self.tokenizer, self.config, self.model, self.hf_pipe = self.init_hf_components()
        self.init_hf_components()

        # 2. Initialize a Langchain Prompt Template, Pipeline, Chat Model, HuggingFace Model, and Token Splitter
        # self.final_prompt, self.lang_hf_pipe, self.llm, self.token_splitter = None, None, None, None
        # self.final_prompt, self.lang_hf_pipe, self.llm, self.token_splitter = self.init_lang_components(hf_pipe=self.hf_pipe)
        self.init_lang_components() # hf_pipe=self.hf_pipe

        self.pc = Pinecone(
            api_key=os.environ.get("PINECONE_API_KEY"),
            pool_threads=30
        )
        # Create an index in the determined cluster
        _ = self.create_pinecone_index()

        # self.rag_chain = (
        #     {'context': RunnableLambda(self.get_k_most_relevant_documents), 'question': RunnablePassthrough()}
        #     | RunnableLambda(self.get_final_prompt)
        #     | self.llm
        #     | StrOutputParser()
        # )

        # Creating a knowledge-based RAG system by chain rule
        self.rag_chain = (
            {
                "context": itemgetter("context"),
                "question": itemgetter("question"),
            }
            | self.final_prompt
            | self.llm
            | StrOutputParser()
        )

    def split_text(self, text:str):
        return self.token_splitter.split_text(text)

    def split_documents(self, documents:list):
        return self.token_splitter.split_documents(documents)

    def embed_documents(self, documents:list):
        with torch.no_grad():
            embedded_vectors = self.hf_embedding_model.encode(
                  documents,
                  return_dense=True,
                  return_sparse=True,
                  return_colbert_vecs=False,
            )
            dense_vectors = embedded_vectors['dense_vecs']
            sparse_weights = embedded_vectors['lexical_weights']

            sparse_weights = convert_defaultdict_to_dict(sparse_weights)

        return dense_vectors, sparse_weights

    def ingest_data_to_pinecone(self, ids:list, sparse_vectors:list, dense_vectors:list, metadatas:list):
        items = []
        for chunk_id, sparse_vec, dense_vec, metadata in zip(ids, sparse_vectors, dense_vectors, metadatas):
            items.append({
                'id': chunk_id,
                'sparse_values': sparse_vec,
                'values': dense_vec,
                'metadata': metadata
            })
        # Batch the Ingestion
        # Connecting to one of Indexs in the Pinecone vector DB and then inserting 50 items into the Pinecone in each ingestion process
        with self.pc.Index(name=self.PINECONE_INDEX_NAME, pool_threads=30) as self.index_obj:
            async_results = [self.index_obj.upsert(vectors=batch, namespace=self.PINECONE_NAMESPACE, async_req=True) for batch in create_batch(items, batch_size=self.ingestion_batch_size)]
            self.all_async_results.extend(async_results)
            self.all_ids.extend(ids)

    def verify_ingestion_completion(self):
        # Wait for all async operations to complete and check results
        results = [async_result.get() for async_result in self.all_async_results]
        success_count = sum(1 for r in results if r.get('upserted_count', 0) > 0)
        print(f"Successfully upserted {success_count} the items of batches")
        print("Index Statistics:")
        print(self.get_pinecone_index_stats())

    def load_texts_to_rag(self, texts:List[str]|str,  article_ids:list=None, metadata:list=None):
        """
        Hybrid Ingester for texts
        """
        self.all_async_results = []
        self.all_ids = []

        if type(texts) == str:
            texts = [texts]

        if article_ids is None:
            article_ids = [str(uuid4()) for _ in texts]

        if metadata is None:
            metadata = [{"article_title" : "untitled"} for _ in texts]

        # Preparing each text for ingestion
        all_async_results, all_ids = [], []
        for i, text in enumerate(texts):
            each_text_chunk_contents = []
            each_text_chunk_metadatas = []
            each_text_chunk_ids = []

            # STEP 1: Document Splitting
            if len(re.split("\n\n", text)) > 1:
                paragraphs = re.split("\n\n", text)
                # Convert a list of texts --> a list of Document objects.
                text_splits = self.token_splitter.create_documents(paragraphs)
            else:
                text_splits = self.split_text(text) # out: List[str]

            # STEP 2: Adding required metadata to each chunk for using them as sources in the retrieval chain
            for split_i, text_split in enumerate(text_splits):
                try:
                    chunk_content = text_split.page_content
                except:
                    chunk_content = text_split

                each_text_chunk_contents.append(chunk_content)

                chunk_id = f"{article_ids[i]}_chunk{split_i}"
                each_text_chunk_ids.append(chunk_id)

                text_content = texts[i]
                document_paragraphs = re.split("\n\n", text_content)
                # match paragraph number with the current chunk
                match_paragraph_number = [paragraph_i + 1 for paragraph_i, paragraph in enumerate(document_paragraphs) if normalize_for_matching(chunk_content) in paragraph.strip()]

                try:
                    each_text_chunk_metadatas.append(
                        {
                            **metadata[i],
                            "article_id" : article_ids[i],
                            "chunk_content": chunk_content,
                            "chunk_number_n" : int(split_i + 1),
                            "paragraph_number_n" : int(match_paragraph_number[0])
                        }
                    )
                except IndexError: # list index out of range
                    print("="*50)
                    print(f"Chunk {split_i} from Text {i}")
                    print(f"The number of paragraphs in the text {i}: {len(document_paragraphs)}")
                    print(f"document_paragraphs:\n{document_paragraphs}")
                    print(f"chunk_content:\n{chunk_content}")
                    print("="*50)
                    raise IndexError()

            # STEP 3: Creating Embeddings for each chunk
            dense_vectors, sparse_vectors = self.embed_documents(each_text_chunk_contents)
            # print("##### Embeddings are created for each text chunk #####")

            # STEP 4: Ingest embeddings and chunk's metadata to the Pinecone vector database
            self.ingest_data_to_pinecone(
                ids=each_text_chunk_ids,
                sparse_vectors=sparse_vectors,
                dense_vectors=dense_vectors,
                metadatas=each_text_chunk_metadatas,
            )

        self.verify_ingestion_completion()
        print("##### Text Ingestion is Completed #####")

        # return self.index_obj, self.all_async_results, self.all_ids

    def load_documents_to_rag(self, knowledge_base_path:str, article_ids:list, metadata:list):
        """
        Hybrid Ingester for CSV Documents:
        Ingesting documents into Pinecone using parallel batching
        """
        self.all_async_results = []
        self.all_ids = []

        if len(knowledge_base_path.split(".")) == 2:
            file_path = knowledge_base_path
        else:
            file_path = None

        # Step1: Document Loading
        all_file_documents = []
        if file_path is None:
            for file_name in os.listdir(knowledge_base_path):
                if ".csv" in file_name:
                    break
                else:
                    pass
                    # data_loader = DocumentLoader(os.path.join(knowledge_base_path, file_name))
                    # each_file_documents = data_loader.load()
                    # all_file_documents.append(each_file_documents)
        else:
            if ".csv" not in file_path:
                pass
                # data_loader = DocumentLoader(file_path)
                # each_file_documents = data_loader.load()
                # all_file_documents.append(each_file_documents)

        # Preparing each file for ingestion
        for i, each_file_documents in enumerate(all_file_documents):
            each_file_chunk_contents = []
            each_file_chunk_metadatas = []
            each_file_chunk_ids = []

            # STEP 2: Document Splitting
            each_file_splits = self.split_documents(each_file_documents) # out: List[Document]

            # STEP 3: Adding required metadata to each chunk for using them as sources in the retrieval chain
            for split_i, document_split in enumerate(each_file_splits):
                chunk_content = document_split.page_content
                each_file_chunk_contents.append(chunk_content)

                chunk_id = f"{article_ids[i]}_chunk{split_i}"
                each_file_chunk_ids.append(chunk_id)

                file_record_n = document_split.metadata["row"]
                document_content = each_file_documents[file_record_n].page_content
                document_paragraphs = re.split("\n\n", document_content)
                # match paragraph number with the current chunk
                match_paragraph_number = [paragraph_i + 1 for paragraph_i, paragraph in enumerate(document_paragraphs) if chunk_content.strip() in paragraph]

                # print("="*50)
                # print(f"document_paragraphs:\n{document_paragraphs}")
                # print(f"chunk_content:\n{chunk_content}")
                # print("="*50)

                each_file_chunk_metadatas.append(
                    {
                        **metadata[i],
                        "article_id" : article_ids[i],
                        "chunk_content": chunk_content,
                        "chunk_number_n" : int(split_i + 1),
                        "paragraph_number_n" : int(match_paragraph_number[0]) # TODO
                    }
                )

            # STEP 4: Creating Embeddings for each chunk
            dense_vectors, sparse_vectors = self.embed_documents(each_file_chunk_contents)

            # STEP 5: Ingest embeddings and chunk's metadata to the Pinecone vector database
            self.ingest_data_to_pinecone(
                ids=each_file_chunk_ids,
                sparse_vectors=sparse_vectors,
                dense_vectors=dense_vectors,
                metadatas=each_file_chunk_metadatas
            )

        self.verify_ingestion_completion()
        print("##### Document Ingestion is Completed #####")

        # return self.index_obj, self.all_async_results, self.all_ids


    def hybrid_scaler(self, dense, sparse, alpha: float):

        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1")

        hdense = [float(v * alpha) for v in dense]

        hsparse = {
            "indices": sparse["indices"],
            "values": [
                float(v * (1 - alpha))
                for v in sparse["values"]
            ],
        }

        return hdense, hsparse

    def reranker(self, user_query, retrieved_context):
        response = requests.post(
          url="https://openrouter.ai/api/v1/rerank",
          headers={
            "Authorization": f"Bearer {os.getenv("OPENROUTER_API_KEY")}",
            "Content-Type": "application/json"
          },
          data=json.dumps({ # Reranking Payload
            "model": "nvidia/nemotron-3.5-rerank-8b:free",
            "query": user_query,
            "documents": retrieved_context,
            "top_n": len(retrieved_context)
          })
        )

        response.raise_for_status()
        results = response.json()["results"]
        reranked_context = [result["document"].get("text") for result in results]
        return reranked_context

    def get_k_most_relevant_documents_batch(
        self,
        user_queries: List[str]
    ):
        """
        Retrieve contexts for multiple queries.

        1. Embed all queries in one embedding call.
        2. Scale dense/sparse embeddings.
        3. Query Pinecone concurrently.
        """

        # STEP 1: Batch embedding
        dense_vectors, sparse_vectors = self.embed_documents(user_queries)

        # STEP 2: Hybrid scaling
        hybrid_vectors = [
            self.hybrid_scaler(
                dense_vector,
                sparse_vector,
                self.alpha
            )
            for dense_vector, sparse_vector
            in zip(dense_vectors, sparse_vectors)
        ]

        # STEP 3: Get Pinecone index once
        index = self.get_pinecone_index_object()

        # STEP 4: Query Pinecone concurrently
        def query_pinecone(hybrid_vector, user_query):
            """
            The task is defined for this function is:
            Query Pinecone concurrently to find and retrieve
            the relevant information to input questions
            """
            normalized_dense_vector, normalized_sparse_vector = hybrid_vector

            # print("type of normalized_dense_vector:", type(normalized_dense_vector))
            # print("normalized_dense_vector:", normalized_dense_vector)
            # print("type of normalized_sparse_vector:", type(normalized_sparse_vector))
            # print("normalized_sparse_vector:", normalized_sparse_vector)

            result = index.query(
                vector=normalized_dense_vector,
                sparse_vector=normalized_sparse_vector,
                top_k=self.top_k,
                namespace=self.PINECONE_NAMESPACE,
                include_metadata=True,
                include_values=False,
            )

            retrieved_context = []
            retrieved_sources = []

            for retrieved_doc in result["matches"]:
                metadata = retrieved_doc["metadata"]

                retrieved_context.append(
                    metadata["chunk_content"]
                )

                retrieved_sources.append({
                    "article_id": metadata["article_id"],
                    "article_title": metadata["article_title"],
                    "chunk_id": retrieved_doc["id"],
                    "chunk_number_n": metadata["chunk_number_n"],
                    "paragraph_number_n": metadata["paragraph_number_n"],
                    "chunk_score (before reranking)": retrieved_doc["score"],
                })

            reranked_context = self.reranker(user_query, retrieved_context)
            return reranked_context[:3], retrieved_sources[:3]

        # STEP 4: Parallel the task: Query Pinecone concurrently to find and retrieve
        # the relevant information to input questions
        with ThreadPoolExecutor(max_workers=self.retrieval_workers) as executor:
            results = list(
                executor.map(
                    query_pinecone,
                    hybrid_vectors,
                    user_queries
                )
            )

        return results


    def generate_context_aware_answers_pipeline(
        self,
        user_queries
    ):
        """
        In the pipelined RAG inference, retrieval and generation operations happens simultaneously

        While the LLM generates answers for batch N,
        Pinecone retrieves contexts for batch N+1.
        """

        # Split questions into batches
        query_batches = [
            user_queries[i:i + self.generation_chain_batch_size]
            for i in range(0, len(user_queries), self.generation_chain_batch_size)
        ]

        all_results = []

        # Retrieval worker
        def retrieve_batch(batch_queries):

            return self.get_k_most_relevant_documents_batch(
                user_queries=batch_queries
            )

        # One worker is enough here because we want
        # retrieval of the NEXT batch while the GPU
        # processes the CURRENT batch.
        with ThreadPoolExecutor(max_workers=1) as executor:
            # Start the retrieval of batch 0
            future_retrieval = executor.submit(
                retrieve_batch,
                query_batches[0]
            )

            for batch_index, batch_queries in enumerate(query_batches):
                # Wait for current batch retrieval info
                retrieval_results = future_retrieval.result()

                # Immediately start the retrieval of the NEXT batch
                if batch_index + 1 < len(query_batches):
                    future_retrieval = executor.submit(
                        retrieve_batch,
                        query_batches[batch_index + 1]
                    )

                # Instead of using a langchain chat model, we should use a hugging face pipeline to ma
                # Prepare LLM inputs
                llm_inputs = [
                    {
                        "question": question,
                        "context": context,
                    }
                    for question, (context, sources)
                    in zip(
                        batch_queries,
                        retrieval_results
                    )
                ]

                # While the LLM is generating answers for the current batch,
                # the retrieval worker starts the retrieval of the next batch
                answers = self.rag_chain.batch(
                    llm_inputs
                )

                # Store results
                for question, (context, sources), answer in zip(
                    batch_queries,
                    retrieval_results,
                    answers,
                ):
                    all_results.append({
                        "question": question,
                        "answer": answer,
                        "context": context,
                        "sources": sources,
                    })

        return all_results


    def clear_memory(self):
        del self.config
        del self.model
        del self.tokenizer
        del self.hf_pipe
        del self.lang_hf_pipe
        del self.llm
        del self.lang_embedding_model
        del self.hf_embedding_model
        del self.semantic_splitter
        del self.pc
        del self.rag_chain

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()