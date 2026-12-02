from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from app.hybrid_rag import HybridRAG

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

    try:
        article_ids = df['article_id'].tolist()
        texts = df['context'].tolist()
        metadata = [{'article_title': row['title']} for _, row in df.iterrows()]
        
        rag.load_texts_to_rag(
            texts=texts,
            article_ids=article_ids,
            metadata=metadata
        )
    except Exception as e:
        err_msg = str(e)
        print("Error Message:", e)