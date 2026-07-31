import logging
import time

import requests

from inland_empire.llm.providers import chat as llm_provider

logger = logging.getLogger("InlandEmpire.LLM.Embeddings")


def embedding_fingerprint() -> dict[str, str]:
    return {
        "provider": llm_provider.provider_name(),
        "model": llm_provider.embedding_model(),
        "embeddings_url": llm_provider.embeddings_url(),
    }


class ConfiguredEmbeddingFunction:
    """BYOM embedding via any OpenAI-compatible embeddings API.

    The endpoint, model, and auth come entirely from the user's own
    configuration (``LLM_EMBEDDINGS_URL`` + ``LLM_EMBEDDING_MODEL``, or the
    provider JSON). Both the OpenAI ``{data: [{embedding: [...]}]}`` shape and
    the bare ``{embeddings: [[...]]}`` shape (some local servers) are accepted.
    """

    def __init__(self, model_name: str = "qwen/qwen3-embedding-4b"):
        self.model_name = model_name
        self.url = llm_provider.embeddings_url()

        logger.info(
            "%s embedding initialized with model=%s",
            llm_provider.provider_label(),
            self.model_name,
        )

    @staticmethod
    def name() -> str:
        return "configured_llm_embedding"

    @staticmethod
    def build_from_config(config: dict[str, str]):
        return ConfiguredEmbeddingFunction(
            model_name=config.get("model_name", llm_provider.embedding_model())
        )

    def get_config(self) -> dict[str, str]:
        return {
            "model_name": self.model_name,
            "provider": llm_provider.provider_name(),
            "embeddings_url": self.url,
        }

    def is_legacy(self) -> bool:
        return False

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def __call__(self, input: str | list[str]) -> list[list[float]]:
        if isinstance(input, str):
            texts = [input]
        else:
            texts = [str(t) for t in input if t]

        if not texts:
            return []

        headers = llm_provider.auth_headers()
        payload = {"model": self.model_name, "input": texts}

        for _attempt in range(3):
            try:
                response = requests.post(
                    self.url,
                    json=payload,
                    headers=headers,
                    timeout=60,
                )
                if response.status_code == 200:
                    data = response.json()
                    if "data" in data:
                        all_embeddings = []
                        for item in data["data"]:
                            vec = [float(x) for x in item["embedding"]]
                            all_embeddings.append(vec)
                        return all_embeddings
                    if "embeddings" in data:
                        return [
                            [float(x) for x in item]
                            for item in data.get("embeddings", [])
                        ]
                    raise ValueError(
                        f"Unexpected embedding response shape: {sorted(data.keys())}"
                    )

                logger.error(
                    "Embedding API error %s: %s",
                    response.status_code,
                    response.text,
                )
                time.sleep(1)
            except Exception as e:
                logger.error("Embedding request failed: %s", e)
                time.sleep(2)

        raise ValueError("Embedding API kept failing")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.__call__(texts)

    def embed_query(self, input: str = None, text: str = None) -> list[float]:
        val = input if input is not None else text
        if not val:
            raise ValueError("Query text is empty")

        results = self.__call__([str(val)])
        if results and len(results) > 0:
            return results[0]
        raise ValueError("Failed to get embedding for query")


def get_local_embedding_function():
    model = llm_provider.embedding_model()
    return ConfiguredEmbeddingFunction(model_name=model)


# Backwards-compatible alias used by existing callers and tests.
ChromaOpenRouterEmbeddingFunction = ConfiguredEmbeddingFunction
