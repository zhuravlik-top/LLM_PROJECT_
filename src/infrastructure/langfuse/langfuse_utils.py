from langfuse import Langfuse
from functools import lru_cache
from src.settings.app_settings import get_settings
import logging

logger = logging.getLogger(__name__)
# @lru_cache(maxsize=1)
# def get_langfuse_client():
#     return Langfuse(
#         host=get_settings().LANGFUSE_HOST,
#         public_key=get_settings().LANGFUSE_PUBLIC_KEY,
#         secret_key=get_settings().LANGFUSE_SECRET_KEY,
#     )


