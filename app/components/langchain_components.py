import tiktoken
from langchain_huggingface import ChatHuggingFace
from langchain_huggingface.llms import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import TokenTextSplitter

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"


class LangchainComponents(object):
    def __init__(self, embed_model_name:str=None):
        self.EMBEDDING_MODEL_NAME = embed_model_name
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

    def init_lang_components(self): # hf_pipe
        self.final_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a helpful assistant that always answers questions in Persian. "
                "Your responses comes to containing only the essential information requested."
            ),
            (
                "human",
                """Answer the user question in Persian based on the context
        delimited by triple backticks.

        A perfectly concise answer:
        - Uses the attached context to avoid hallucinations.
        - Contains only the exact information requested.
        - Uses the minimum number of words necessary to convey the complete answer.
        - Omits pleasantries, hedging language, and unnecessary context.
        - Excludes meta-commentary about the answer or the model's capabilities.
        - Avoids redundant information or restatements.
        - Does not include explanations unless explicitly requested.

        DO NOT USE the following cases in your responses:
        - Introductory phrases like "I believe," "I think," or "The answer is."
        - Hedging language like "probably," "likely," or "as far as I know."
        - Unnecessary context or background information.
        - Explanations when not requested.
        - Follow-up questions or offers for more information.
        - Redundant information or restatements.
        - Polite phrases like "hope this helps" or "let me know if you need anything else."

        Examples:
        Context:
        ```['مرحله ShiftRows روی سطرهای state عمل می\u200cکند. در این مرحله بایت\u200cهای هر سطر به وسیله یک آفست (Offset) معین به صورت چرخشی شیفت می\u200cیابد. برای AES، نخستین سطر بدون تغییر باقی می\u200cماند. هر بایت از سطر دوم یکی به سمت چپ شیفت می\u200cیابد. به صورت مشابه، سطرهای سوم و چهارم به ترتیب با آفست\u200cهای دو و سه شیفت می\u200cیابند. برای بلاک\u200cهای با اندازه ۱۲۸ و ۱۹۲ بیتی، الگوی شیفت دادن یکسان است',
   '، هر ستون از state خروجی در این مرحله ترکیب شده بایت\u200cهای هر ستون از state ورودی است. (انواع Rijndael با اندازه بلاک بزرگتر، آفست\u200cهایی اندکی متفاوت دارند) برای یک بلاک ۲۵۶ بیتی، نخستین سطر بدون تغییر باقی می\u200cماند و سطرهای دوم و سوم و چهارم به ترتیب یک، دو و سه بایت شیفت می\u200cیابد. این تغییر تنها برای رمز Rijndael با بلاک ۲۵۶ بیتی اعمال می\u200cشود چون AES بلاک\u200cهای ۲۵۶ بیتی استفاده نمی\u200cکند.',
   ' صورت مشابه، سطرهای سوم و چهارم به ترتیب با آفست\u200cهای دو و سه شیفت می\u200cیابند. برای بلاک\u200cهای با اندازه ۱۲۸ و ۱۹۲ بیتی، الگوی شیفت دادن یکسان است. سطر n به تعداد n-1 بایت به صورت چرخشی به چپ شیفت می\u200cیابد. بدین صورت، هر ستون از state خروجی در این مرحله ترکیب شده بایت\u200cهای هر ستون از state ورودی است. (انواع Rijndael با اندازه بلاک بزرگتر، آفست\u200cهایی اندکی متفاوت دارند) برای یک بلاک ']```

        Question:
        'در مرحله shiftRows شیفت با چه وسیله\u200cای انجام می\u200cشود؟'

        Answer:
        'آفست'

        Context:
        ```{context}```

        Question:
        {question}

        Answer:
        """
            )
        ])

        # Convert: HuggingFace Pipeline --> Langchain Pipeline
        self.lang_hf_pipe = HuggingFacePipeline(
            pipeline=self.hf_pipe,
            pipeline_kwargs=self.GENERATION_KWARGS
        )

        try:
            # Convert: Langchain HuggingFace Pipeline --> Langchain Chat Model
            self.llm = ChatHuggingFace(llm=self.lang_hf_pipe)
        except:
            raise ValueError(f"The selected LLM is not a chat model: {self.GENERATION_MODEL_NAME}")
        
        # Token Splitting
        # We have to use the free tokenizer of the model gpt-4o-mini when we want to have token splitting on texts or documents
        encoding = tiktoken.encoding_for_model('gpt-4o-mini')
        self.token_splitter = TokenTextSplitter(
            encoding_name=encoding.name,
            chunk_size=128,
            chunk_overlap=50
        )
