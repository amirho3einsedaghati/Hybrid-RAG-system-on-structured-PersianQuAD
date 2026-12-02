import os
import getpass
from huggingface_hub import login
import torch
from packaging import version
import itertools
import re
import ast
import pandas as pd
from transformers import BitsAndBytesConfig
try:
    from google.colab import userdata
except:
    pass


def set_env(var:str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


def login_to_hf(colab:bool):
    env_variable_name = "HF_TOKEN"

    if not colab:
       set_env(env_variable_name)
       HF_TOKEN = os.environ.get(env_variable_name)
    else:
       HF_TOKEN = userdata.get(env_variable_name)

    if HF_TOKEN:
        login(token=HF_TOKEN)


def is_ampere_or_newer_supported():
    if not torch.cuda.is_available():
        return False

    major, minor = torch.cuda.get_device_capability(0)
    return major >= 8   # Ampere = 8.x, Hopper = 9.x, etc.


def is_torch_ge_211_supported():
    return version.parse(torch.__version__) >= version.parse("2.1.1")


def is_bfloat16_supported():
    ampere_or_newer = is_ampere_or_newer_supported()
    if ampere_or_newer:
        return True
    else:
        return False


def get_dtype():
    bfloat16_supported = is_bfloat16_supported()
    if bfloat16_supported:
        return torch.bfloat16
    else:
        return torch.float16


def get_attention_backend():
    ampere_plus = is_ampere_or_newer_supported()
    torch_ok = is_torch_ge_211_supported()

    if ampere_plus and torch_ok:
        # Fastest option (FlashAttention 2)
        attn_implementation = "flash_attention_2"
    elif torch_ok:
        # Fallback to SDPA (safe & optimized in PyTorch 2.x)
        attn_implementation = "sdpa"
    else:
        # Old fallback (always works)
        attn_implementation = "eager"

    return attn_implementation


def get_4bit_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=get_dtype(),
    )

def create_batch(iterable, batch_size:int=100):
    """
    This generator function returns batches containing 50 items in each
    if the number of non-inserted items in each file is more than 50
    otherwise it returns a batch with the size of non-inserted items.
    """
    it = iter(iterable)
    batch = tuple(itertools.islice(it, batch_size))
    while batch:
      yield batch
      batch = tuple(itertools.islice(it, batch_size))

def convert_defaultdict_to_dict(defaultdict_objects:list):
    dict_objects = []
    for defaultdict_object in defaultdict_objects:
        dict_object = {
        'indices': [int(i) for i in defaultdict_object.keys()],
        'values': [float(v) for v in defaultdict_object.values()]
        }
        dict_objects.append(dict_object)
    # return sparse_emb list
    return dict_objects

def normalize_for_matching(text: str) -> str:
    # # Normalize Special Characters seen in different runs like �
    text = re.sub("�", "", text)
    return text.strip()

def convert_qas_field_to_separate_lists(df:pd.DataFrame):
    qas_list = df["qas"].tolist()

    pattern = re.compile(
        r"Question\s+\d+:\s*(.*?)\s*"
        r"Answers for Question\s+\d+:\s*(.*?)(?=\s*Question\s+\d+:|\Z)",
        re.DOTALL
    )

    all_article_questions = []
    all_article_reference_answers = []

    for qa_text in qas_list:
        each_article_questions = []
        each_article_reference_answers = []

        for match in pattern.finditer(qa_text):
            question = match.group(1).strip()

            answers_text = match.group(2).strip()

            # Find the actual answer list
            start = answers_text.find("[")
            end = answers_text.rfind("]")

            if start == -1 or end == -1:
                print("Could not find answer list:", repr(answers_text))
                continue

            answers_text = answers_text[start:end + 1]

            # Replace [] occurring inside quoted strings
            answers_text = re.sub(
                r"'([^']*)'",
                lambda m: "'" + m.group(1)
                .replace("[", "(")
                .replace("]", ")") + "'",
                answers_text
            )

            answers = ast.literal_eval(answers_text)

            each_article_questions.append(question)
            each_article_reference_answers.append(answers[-1])

        all_article_questions.append(each_article_questions)
        all_article_reference_answers.append(each_article_reference_answers)

    return all_article_questions, all_article_reference_answers


def convert_json_dataframe_to_dict_list(df:pd.DataFrame):
    model_answers_articles = df.values.tolist()

    model_answers_to_all_articles = []

    for model_answers_article in model_answers_articles:
        model_answers_to_each_article = []

        for qa_info in model_answers_article:
            if type(qa_info) == str:
                qa_info_dict = ast.literal_eval(qa_info) # json string --> dict
                model_answers_to_each_article.append(qa_info_dict)

        model_answers_to_all_articles.append(model_answers_to_each_article)

    return model_answers_to_all_articles

def get_max_cols(dataset:list):
    each_article_calls = []
    for each_article in dataset:
        each_article_calls.append(len(each_article))
    print("The number of calls:", sum(each_article_calls))

    max_cols = max(each_article_calls)
    print("The number of max columns:", max_cols)

    return max_cols