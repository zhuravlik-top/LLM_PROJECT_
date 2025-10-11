import logging
from pydantic import BaseModel
from src.settings.app_settings import get_settings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

class LLMData(BaseModel):
    provider: str
    model: str
    temperature: float

_CHAT_FACTORIES = {
    "openai": ChatOpenAI,
    "ollama": ChatOllama,
}

_EMBEDDINGS_FACTORIES = {
    "openai": OpenAIEmbeddings,
    "ollama": OllamaEmbeddings,
}

def get_embeddings_model(provider: str, model: str) -> Embeddings:
    
    factory = _EMBEDDINGS_FACTORIES.get(provider)
    if factory is None:
        raise ValueError(f"Unsupported embeddings provider: {provider}")
    
    embeddings = factory(model=model)
    
    return embeddings

def get_chat_model(agent_name: str) -> BaseChatModel:
    logger.info("Creating chat model for agent: %s", agent_name)
    
    llm_data = _get_llm_data_for_agent(agent_name)
    logger.debug("LLM config - provider: %s, model: %s, temperature: %s", llm_data.provider, llm_data.model, llm_data.temperature)
    
    factory = _CHAT_FACTORIES.get(llm_data.provider)
    if factory is None:
        raise ValueError(f"Unsupported LLM provider: {llm_data.provider}")
    
    logger.debug("Using factory: %s", factory.__name__)
    chat_model = factory(model=llm_data.model, temperature=llm_data.temperature)
    logger.info("Chat model created successfully for agent: %s", agent_name)
    
    return chat_model


def _get_llm_data_for_agent(agent_name: str) -> LLMData:
    """Return LLMData resolved from per-agent settings with fallback to defaults.

    Expected setting names (case-insensitive):
    - {agent_name}_LLM_PROVIDER (fallback: LLM_PROVIDER)
    - {agent_name}_LLM_MODEL (fallback: LLM_MODEL)
    - {agent_name}_LLM_TEMPERATURE (fallback: LLM_TEMPERATURE)
    """
    
    if not agent_name or not agent_name.strip():
        raise ValueError("agent_name must be a non-empty string")

    settings = get_settings()
    prefix = agent_name.strip().lower()

    values = {}
    for field_name in LLMData.model_fields.keys():
        # Try agent-specific setting first
        attr_name = f"{prefix}_llm_{field_name}".upper()
        value = None
        
        if hasattr(settings, attr_name):
            value = getattr(settings, attr_name)
        
        # Fallback to default setting if agent-specific not provided
        if value is None:
            default_attr = f"LLM_{field_name}".upper()
            if hasattr(settings, default_attr):
                value = getattr(settings, default_attr)
                logger.debug(
                    "Using default %s=%s for agent '%s'", 
                    field_name, value, agent_name
                )
        
        if value is None:
            raise ValueError(
                f"Setting '{attr_name}' or default 'LLM_{field_name.upper()}' "
                f"is not configured for agent '{agent_name}'"
            )
        values[field_name] = value

    # Validate and coerce types via pydantic model
    llm_data = LLMData(**values)
    
    return llm_data