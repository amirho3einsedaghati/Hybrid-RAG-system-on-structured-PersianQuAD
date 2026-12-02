"""
Inference in LLM-based applications means invoking the RAG system
on train and test data to get responses for them
"""
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
# from time import sleep
from app.hybrid_rag import HybridRAG
from app.utils.util import (
    convert_qas_field_to_separate_lists,
    get_max_cols
)

BASE_PATH = Path(__file__).resolve().parent
ENV_PATH = BASE_PATH / ".env"
TRAIN_PATH = BASE_PATH / "datasets/structured/knowledge_base/train.csv"
TEST_PATH = BASE_PATH / "datasets/structured/eval_data/test.csv"

if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
else:
    print(
        "Warning: .env file not found. Falling back to global environment variables" # noqa
    )  

if __name__ == "__main__":
    # Adjust the following flag names based on your dataset names
    flags = ["train", "test"]
    ingestion_flag = flags[0]
    single_invoking : bool = True # False : invoking the RAG system multiple times

    rag = HybridRAG(
        gen_model_name="unsloth/gemma-4-E2B-it",
        embed_model_name="BAAI/bge-m3",
        index_name="hybrid-retrieval",
        namespace="PersianQUAD",
        alpha=0.3 # %30 sparse retrieval and %70 dense retrieval
    )   
    
    if ingestion_flag.lower() == "train":
        df = pd.read_csv(TRAIN_PATH)
    elif ingestion_flag.lower() == "test": 
        df = pd.read_csv(TEST_PATH)
    else:
        raise ValueError(f"Ingestion flag must be one of these: {flags}, Got {ingestion_flag}")

    all_article_questions, all_article_reference_answers = convert_qas_field_to_separate_lists(df)

    if single_invoking: 
        user_query = all_article_questions[0][2] # [0] : first article, [2] : second question
        reference_answer = all_article_reference_answers[0][2] # [2] : second reference answer
        chain_outputs = rag.generate_context_aware_answers_pipeline(user_queries=[user_query])

        for chain_output in chain_outputs:
            print(f"User Quesion:\n{chain_output["question"]}")
            print("#"*50)
            print(f"Reference Answer:\n{reference_answer}")
            print("#"*50)
            print(f"Model Answer:\n{chain_output["answer"]}")
            print("#"*50)
            print("Relevant Information:")
            for chunk in chain_output["context"]:
                print(chunk)
            print("#"*50)
            print("Sources:")
            for source in chain_output["sources"]:
                print(source)
            print("#"*50)
    else:
        # Before asking questions of each test document simultaneously,
        # we must run the data_ingestion module with the train/test flag
        # to ingesting them to the RAG system
        all_article_dataset = []

        for article_i, (each_article_questions, each_article_reference_answers) in enumerate(zip(
            all_article_questions,
            all_article_reference_answers,
        )):
            try:
                chain_outputs = rag.generate_context_aware_answers_pipeline(
                    user_queries=each_article_questions
                )
            except Exception as e:
                err_mssg = str(e)
                print("Error Message:", err_mssg)
                break
            else:
                each_article_dataset = [
                    {
                        "user_input": question,
                        "retrieved_contexts": output["context"],
                        "response": output["answer"],
                        "reference": reference_answer,
                    }
                    for question, reference_answer, output
                    in zip(
                        each_article_questions,
                        each_article_reference_answers,
                        chain_outputs,
                    )
                ]
                all_article_dataset.append(each_article_dataset)
                print(f"Answers are generated for the article {article_i + 1}")
                # sleep(60)

        max_cols = get_max_cols(all_article_dataset)
        model_answers_for_test_data = pd.DataFrame(all_article_dataset, columns=[f"question{i}" for i in range(max_cols)])

        if not os.path.exists():
            file_path = BASE_PATH / f"results/inference_results/model_answers_for_{ingestion_flag}_data.csv"
            model_answers_for_test_data.to_csv(file_path, index=False)