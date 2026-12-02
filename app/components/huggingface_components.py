import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    pipeline,
)
from FlagEmbedding import BGEM3FlagModel
import torch
from utils.util import (
    get_4bit_config,
    get_attention_backend,
    get_dtype
)

device = "cuda" if torch.cuda.is_available() else "cpu"


class HuggingFaceComponents(object):
    def __init__(self, gen_model_name:str=None, embed_model_name:str=None):
        self.GENERATION_MODEL_NAME = gen_model_name
        self.EMBEDDING_MODEL_NAME = embed_model_name
        self.generation_chain_batch_size = 8

    def init_hf_components(self):
        if self.EMBEDDING_MODEL_NAME:
            ## Instead of using the HuggingFaceEmbeddings class to use the BGE-M3 embedding model, we use the BGEM3FlagModel class because
            ## Langchain Embedding Models just support dense retrieval but we want sparse retrieval too for a hybrid RAG
            # Pulling and loading a HuggingFace Embedding Model
            self.hf_embedding_model = BGEM3FlagModel(
                self.EMBEDDING_MODEL_NAME,
                use_fp16=True if device == "cuda" else False
            )

        if self.GENERATION_MODEL_NAME:
            # Pulling and loading the tokenizer of a model from HuggingFace
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.GENERATION_MODEL_NAME,
                use_fast=True,
                trust_remote_code=True,
            )
            # Pulling and loading its configs and weights too, from HuggingFace
            self.config = AutoConfig.from_pretrained(self.GENERATION_MODEL_NAME)
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.GENERATION_MODEL_NAME,
                    device_map="auto",
                    quantization_config=get_4bit_config(),
                    config=self.config,
                    dtype=get_dtype(),
                    attn_implementation=get_attention_backend(),
                    trust_remote_code=True,
                )
            except ValueError as e:
                error_msg = str(e)
                match_msg = "does not support an attention implementation through torch.nn.functional.scaled_dot_product_attention"
                if match_msg in error_msg:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.GENERATION_MODEL_NAME,
                        device_map="auto",
                        quantization_config=get_4bit_config(),
                        config=self.config,
                        dtype=get_dtype(),
                        attn_implementation="eager",
                        trust_remote_code=True,
                    )

            # Create a HuggingFace text-generation pipeline using the loaded model and tokenizer
            self.hf_pipe = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                return_full_text=False,
                batch_size=self.generation_chain_batch_size
            )