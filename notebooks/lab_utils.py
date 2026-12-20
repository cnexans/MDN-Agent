import boto3
import json
import numpy as np
import openai
import os
from dotenv import load_dotenv
from openai import OpenAI
import glob
import frontmatter
import pandas as pd


# Singleton Configuration class
class Config:
    instance = None
    embeddings_model: str
    reasoning_model: str
    lighter_reasoning_model: str
    bedrock_token: str
    openai_api_key: str

    def __new__(cls) -> Config:
        if cls.instance is not None:
            return cls.instance
        cls.instance = super().__new__(cls)
        cls.instance.bedrock_embeddings_model = "cohere.embed-english-v3"
        cls.instance.reasoning_model = ""
        cls.instance.lighter_reasoning_model = ""
        cls.instance.bedrock_token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        cls.instance.region_name = os.environ.get("AWS_REGION", "us-east-1")
        cls.instance.openai_api_key = os.environ.get("OPENAI_API_KEY")
        cls.instance.openai_embeddings_model = "text-embedding-3-small"
        return cls.instance


class BedrockInference:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.bedrock = boto3.client("bedrock-runtime", cfg.region_name)

    def get_embeddings(self, input: list[str], input_type="search_document") -> list[list[float]]:
        req = json.dumps({"texts": input, "input_type": input_type, "embedding_types": ["float"]})
        resp = self.bedrock.invoke_model(
            modelId=self.cfg.bedrock_embeddings_model,
            body=req,
            accept="*/*",
            contentType="application/json")
        resp_body = json.loads(resp["body"].read())
        return resp_body["embeddings"]["float"]

class OpenAIInference:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = OpenAI(api_key=cfg.openai_api_key)


    def get_embeddings(self, input: list[str], input_type="search_document") -> list[list[float]]:
        resp = self.client.embeddings.create(
            input=input,
            model=self.cfg.openai_embeddings_model,
        )
        return [data.embedding for data in resp.data]

class Metrics:
    @staticmethod
    def cosine(a, b):
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    @staticmethod
    def sparse_cosine(a, b):
        """Cosine entre dos vectores sparse de 1 fila (ej. filas de TfidfVectorizer)."""
        dot = a.multiply(b).sum()
        norm_a = np.sqrt(a.multiply(a).sum())
        norm_b = np.sqrt(b.multiply(b).sum())
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

class Ingestor:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def load_dataset(self, pattern: str = './files/**/*.md'):
        files = glob.glob(pattern, recursive=True)
        documents = []
        columns = ['file', 'content', 'metadata']
        for file in files:
            with open(file, "r") as f:
                post = frontmatter.load(f)
                documents.append({'file': file, 'content': post.content, 'metadata': post.metadata})
        return pd.DataFrame(documents, range(len(documents)), columns)

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    load_dotenv(override=True)
    cfg = Config()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
