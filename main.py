import json
import os
import numpy as np

import boto3
from dotenv import load_dotenv


# Singleton Configuration class
class Config:
    instance = None
    embeddings_model: str
    reasoning_model: str
    lighter_reasoning_model: str
    bedrock_token: str

    def __new__(cls) -> Config:
        if cls.instance is not None:
            return cls.instance
        cls.instance = super().__new__(cls)
        cls.instance.embeddings_model = "cohere.embed-english-v3"
        cls.instance.reasoning_model = ""
        cls.instance.lighter_reasoning_model = ""
        cls.instance.bedrock_token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        cls.instance.region_name = os.environ.get("AWS_REGION", "us-east-1")
        return cls.instance


class BedrockInference:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.bedrock = boto3.client("bedrock-runtime", cfg.region_name)

    def get_embeddings(self, input: list[str], input_type="search_document") -> list[list[float]]:
        req = json.dumps({"texts": input, "input_type": input_type, "embedding_types": ["float"]})
        resp = self.bedrock.invoke_model(
            modelId=self.cfg.embeddings_model,
            body=req,
            accept="*/*",
            contentType="application/json")
        resp_body = json.loads(resp["body"].read())
        return resp_body["embeddings"]["float"]

class Metrics:
    @staticmethod
    def cosine(a, b):
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    load_dotenv()
    cfg = Config()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
