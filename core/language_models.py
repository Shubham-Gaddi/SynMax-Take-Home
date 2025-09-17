from langchain_openai import ChatOpenAI
from logger import setup_logger


class LanguageModelManager:
    def __init__(self):
        """Initialize the language model manager"""
        self.logger = setup_logger()
        self.llm = None
        self.power_llm = None
        self.json_llm = None
        self.initialize_llms()

    def initialize_llms(self):
        """Initialize language models. This will raise if real LLMs cannot be instantiated
        (e.g., missing API keys)."""
        # Initialize the real ChatOpenAI models; fail hard on error so missing credentials are explicit
        self.llm = ChatOpenAI(model="gpt-4.1-nano", temperature=0)
        self.power_llm = ChatOpenAI(model="gpt-4.1-nano", temperature=0.5)
        self.json_llm = ChatOpenAI(
            model="gpt-4.1-nano",
            model_kwargs={"response_format": {"type": "json_object"}},
            temperature=0
        )
        self.logger.info("Language models initialized successfully.")

    def get_models(self):
        """Return all initialized language models"""
        return {
            "llm": self.llm,
            "power_llm": self.power_llm,
            "json_llm": self.json_llm,
        }
