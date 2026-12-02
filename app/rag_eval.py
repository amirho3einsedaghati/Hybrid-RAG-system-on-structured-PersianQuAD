import os
from pathlib import Path
from dotenv import load_dotenv
from time import sleep
import pandas as pd
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI
from openevals.llm import create_llm_as_judge
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    ContextPrecision,
    Faithfulness
)
import asyncio
from app.hybrid_rag import HybridRAG
from app.utils.util import (
    convert_json_dataframe_to_dict_list,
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


async def evaluating_rag():
    # When using Openevals,the passed LLM both performs the judgment and calculates the final score
    end_to_end_evaluator = ChatOpenAI(
        model_name="openai/gpt-oss-120b",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY4"),
        base_url="https://api.groq.com/openai/v1",
    )
    CONCISENESS_PROMPT = """
    You are an expert data labeler evaluating model outputs for conciseness. Your task is to assign a score somewhere between 0 and 1 based on the following rubric:

    <Rubric>
    A perfectly concise answer:
    - Contains only the exact information requested.
    - Uses the minimum number of words necessary to convey the complete answer.
    - Omits pleasantries, hedging language, and unnecessary context.
    - Excludes meta-commentary about the answer or the model's capabilities.
    - Avoids redundant information or restatements.
    - Does not include explanations unless explicitly requested.

    When scoring, you should deduct points for:
    - Introductory phrases like "I believe," "I think," or "The answer is."
    - Hedging language like "probably," "likely," or "as far as I know."
    - Unnecessary context or background information.
    - Explanations when not requested.
    - Follow-up questions or offers for more information.
    - Redundant information or restatements.
    - Polite phrases like "hope this helps" or "let me know if you need anything else."
    </Rubric>

    <Instructions>
    - Carefully read the input and output.
    - Check for any unnecessary elements, particularly those mentioned in the <Rubric> above.
    - The score should reflect how close the response comes to containing only the essential information requested based on the rubric above.
    </Instructions>

    <Reminder>
    The goal is to reward responses that provide complete answers with absolutely no extraneous information like attached reference answers.
    </Reminder>

    <input>
    {inputs}
    </input>

    <output>
    {outputs}
    </output>

    <reference_outputs>
    {reference_outputs}
    </reference_outputs>
    """
    conciseness_scorer = create_llm_as_judge(
        prompt=CONCISENESS_PROMPT,
        judge=end_to_end_evaluator,
        continuous=True
    )

    # When using Openevals,the passed LLM both performs the judgment and
    # Ragas performs the final numerical calculation using its fixed formula
    client = AsyncOpenAI(
        api_key=os.getenv("GROQ_API_KEY4"),
        base_url="https://api.groq.com/openai/v1",
    )
    component_level_evaluator = llm_factory("openai/gpt-oss-120b", client=client)

    faithfulness_scorer = Faithfulness(llm=component_level_evaluator)
    adapted_prompt = await faithfulness_scorer.statement_generator_prompt.adapt(
        target_language="persian",
        llm=component_level_evaluator,
        adapt_instruction=False,  
    )
    faithfulness_scorer.statement_generator_prompt = adapted_prompt

    context_precision_scorer = ContextPrecision(llm=component_level_evaluator)


    all_article_answer_correctness_score = []
    all_article_faithfulness_score = []
    all_article_context_precision_score = []

    for article_i, each_article_dataset in enumerate(all_article_dataset):
        print(f"Evaluation of Article {article_i + 1} is started")

        each_article_answer_correctness_score = []
        each_article_faithfulness_score = []
        each_article_context_precision_score = []

        for qa_i, qa_info in enumerate(each_article_dataset):
            if qa_i > 21 and qa_i < 33:
                # 1. End-to-End Evaluation (Measuring Answer Correctness Score)
                # When calling an LLM-as-judge evaluator, input parameters are formatted directly into the prompt
                answer_correctness_score = conciseness_scorer(
                    inputs=qa_info["user_input"],
                    outputs=qa_info["response"],
                    reference_outputs=qa_info["reference"]

                ).get("score")
                each_article_answer_correctness_score.append(float(answer_correctness_score))
                sleep(10)

                # # 2. Component-level Evaluation
                # # Generation Evaluation (Measuring Faithfulness Score)
                faithfulness_score = await faithfulness_scorer.ascore(
                    user_input=qa_info["user_input"],
                    response=qa_info["response"],
                    retrieved_contexts=qa_info["retrieved_contexts"]
                )
                each_article_faithfulness_score.append(float(faithfulness_score.value))
                sleep(10)

                # # Retrieval Evaluation (Measuring Context Precision Score)
                context_precision_score = await context_precision_scorer.ascore(
                    user_input=qa_info["user_input"],
                    reference=qa_info["response"],
                    retrieved_contexts=qa_info["retrieved_contexts"]
                )
                each_article_context_precision_score.append(float(context_precision_score.value))
                sleep(10)

        all_article_answer_correctness_score.append(each_article_answer_correctness_score)
        all_article_faithfulness_score.append(each_article_faithfulness_score)
        all_article_context_precision_score.append(each_article_context_precision_score)

        print(f"Evaluation of Article {article_i + 1} is ended")
        print("#"*50)

    return (
        all_article_answer_correctness_score,
        all_article_faithfulness_score,
        all_article_context_precision_score
    )


if __name__ == "__main__":
    # Adjust the following flag names based on your dataset names
    flags = ["train", "test"]
    ingestion_flag = flags[0]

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

    file_path = BASE_PATH / f"results/inference_results/model_answers_for_{ingestion_flag}_data.csv"
    model_answers_for_test_data = pd.read_csv(file_path)

    all_article_dataset = convert_json_dataframe_to_dict_list(model_answers_for_test_data)

    all_article_answer_correctness_score, all_article_faithfulness_score, all_article_context_precision_score = asyncio.run(evaluating_rag())

    max_cols_for_answer_correctness_scores = get_max_cols(all_article_answer_correctness_score)
    answer_correctness_scores_df = pd.DataFrame(all_article_answer_correctness_score, columns=[f"question{i}" for i in range(max_cols_for_answer_correctness_scores)])
    answer_correctness_scores_path = BASE_PATH / "results/evaluation_results/answer_correctness_scores.csv"
    if not os.path.exists(answer_correctness_scores_path):
        answer_correctness_scores_df.to_csv(answer_correctness_scores_path, index=False)

    max_cols_for_faithfulness_scores = get_max_cols(all_article_faithfulness_score)
    faithfulness_scores_df = pd.DataFrame(all_article_faithfulness_score, columns=[f"question{i}" for i in range(max_cols_for_faithfulness_scores)])
    faithfulness_scores_path = BASE_PATH / "results/evaluation_results/faithfulness_scores.csv"
    if not os.path.exists(faithfulness_scores_path):
        faithfulness_scores_df.to_csv(faithfulness_scores_path, index=False)

    max_cols_for_context_precision_scores = get_max_cols(all_article_context_precision_score)
    context_precision_scores_df = pd.DataFrame(all_article_context_precision_score, columns=[f"question{i}" for i in range(max_cols_for_context_precision_scores)])
    context_precision_scores_path = BASE_PATH / "results/evaluation_results/context_precision_scores.csv"
    if not os.path.exists(context_precision_scores_path):
        context_precision_scores_df.to_csv(context_precision_scores_path, index=False)        

    mean_answer_correctness_scores = answer_correctness_scores_df.T.mean().T
    mean_faithfulness_scores = faithfulness_scores_df.T.mean().T
    mean_context_precision_scores = context_precision_scores_df.T.mean().T
    each_article_metrics = pd.concat(
        [
            mean_answer_correctness_scores,
            mean_faithfulness_scores,
            mean_context_precision_scores,
        ],
        axis=1
    )
    each_article_metrics.columns = [
        "mean_answer_correctness_scores",
        "mean_faithfulness_scores",
        "mean_context_precision_scores",
    ]
    each_article_metrics_path = BASE_PATH / "results/evaluation_results/each_article_metrics.csv"
    if not os.path.exists(each_article_metrics_path):
        each_article_metrics.to_csv(each_article_metrics_path, index=True)

    all_article_metrics = each_article_metrics.mean()
    all_article_metrics_path = BASE_PATH / "results/evaluation_results/all_article_metrics.csv"
    if not os.path.exists(all_article_metrics_path):
        all_article_metrics.to_csv(all_article_metrics_path, index=True)     