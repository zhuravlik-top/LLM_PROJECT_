from abc import ABC, abstractmethod
import logging
from typing import Dict, Any, List, Optional, Type, Union
from pydantic import BaseModel
from src.application.models.agent_state import AgentState
from langchain.schema.runnable import Runnable
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain.prompts.chat import (
    SystemMessagePromptTemplate, 
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate
)
from langchain.output_parsers import PydanticOutputParser
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage
from src.application.models.base_agent_models import BaseAgentInput, BaseAgentOutput
from src.application.llm.llm_factory import get_chat_model
from src.settings.app_settings import get_settings


logger = logging.getLogger(__name__)

class BaseAgent(ABC):
    """Базовый класс для всех агентов"""
    
    def __init__(
        self, 
        name: str, 
        llm: Optional[BaseChatModel] = None,
        structured_output_model: Optional[Type[BaseModel]] = None,
        tools: Optional[List[BaseTool]] = None,
        prompt_variables: Optional[List[str]] = None
    ):
        self.name = name
        self.llm = llm if llm else get_chat_model(name)
        self.structured_output_model = structured_output_model
        self.tools = tools
        self.prompt_variables = prompt_variables
        self.prompt_template = self._create_prompt_template()
        self.runnable_chain = self._create_runnable_chain()
        

    def _create_output_parser(self) -> Optional[PydanticOutputParser]:
        """Создает парсер для структурного вывода"""
        if self.structured_output_model:
            return PydanticOutputParser(pydantic_object=self.structured_output_model)
        return None

    def _create_prompt_template(self) -> ChatPromptTemplate:
        try:
            system_prompt = self.get_system_prompt()
        except Exception as e:
            logger.error(f"Error getting system prompt for {self.name}: {e}")
            raise ValueError(f"Error getting system prompt for {self.name}: {e}")

        # Класс для создания динамического промпта
        # Каждый раз, когда вызывается цепочка, промпт будет создаваться заново с новыми значениями плейсхолдеров, переданными через входной AgentState
        dynamic_prompt = ChatPromptTemplate(
            messages=[
                # Системный промпт
                SystemMessagePromptTemplate(
                    # Плейсхолдеры prompt_variables в системном промпте будут заменены на значения из входного AgentState в момент вызова цепочки
                    prompt=PromptTemplate(
                        template=system_prompt,
                        input_variables=self.prompt_variables
                    )
                ),
                # Здесь будет храниться история сообщений из AgentState
                MessagesPlaceholder(variable_name="messages")
            ]
        )

        return dynamic_prompt

    def _create_runnable_chain(self) -> Runnable:
        """Строит runnable цепочку для работы с историей сообщений."""
        
        model = self.llm

        if self.structured_output_model and self.tools:
            raise ValueError("Structured output model and tools cannot be used together")
        if self.tools:
            model = model.bind_tools(self.tools)
        if self.structured_output_model:
            model = model.with_structured_output(self.structured_output_model)

        prompt = self._create_prompt_template()

        return prompt | model
    
    async def _aprepare_input(self, state: AgentState) -> AgentState:
        """Асинхронная подготовка входного состояния (расширение по умолчанию)."""
        return state

    
    @abstractmethod
    async def _handle_output(self, result: Any, state: AgentState) -> AgentState:
        """Обрабатывает результат выполнения цепочки"""
        pass
    
    async def __call__(self, state: AgentState) -> AgentState:
        """Основной метод обработки с использованием Runnable"""
        logger.info("[%s] Agent execution started", self.name)
        logger.debug("[%s] Input state: %s...", self.name, state.get('messages', 'N/A')[:100])
        
        try:
            # Асинхронная подготовка входных данных (например, обогащение схемой БД)
            state = await self._aprepare_input(state)
            
            # Выполняем модель напрямую на списке сообщений
            result = await self.runnable_chain.ainvoke(state)

            self._check_for_tool_errors(state)
            
            # Сохраняем ответ в историю сообщений
            if isinstance(result, BaseMessage):
                state_messages = state.get("messages", [])
                state_messages.append(result)
                state["messages"] = state_messages
            
            # Обрабатываем результат
            updated_state = await self._handle_output(result, state)
            
            logger.info("[%s] Agent execution completed successfully", self.name)
            return updated_state
            
        except Exception as e:
            logger.exception("[%s] Agent execution failed: %s", self.name, str(e))
            raise

    
    def get_system_prompt(self) -> str:
        """Загружает промпт из файла"""
        prompt_path = f"{get_settings().PROMPTS_PATH}/{self.name}_prompt.txt"
        with open(prompt_path, 'r', encoding='utf-8') as f:
            return f.read()

    def _get_last_ai_message(self, state: AgentState) -> Optional[AIMessage]:
        """Получает последнее сообщение от AI"""
        messages = state.get("messages", [])
        return next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)

    def _get_tool_messages(self, state: AgentState, tool_name: Optional[str] = None) -> List[ToolMessage]:
        """Получает сообщения от инструментов, опционально фильтруя по имени"""
        messages = state.get("messages", [])
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        
        if tool_name:
            return [m for m in tool_messages if m.name == tool_name]
        return tool_messages
    
    def _is_tool_call_message(self, message: BaseMessage) -> bool:
        """Проверяет, содержит ли сообщение запросы на вызов инструментов"""
        return isinstance(message, AIMessage) and hasattr(message, 'tool_calls') and bool(message.tool_calls)
    
    def _get_last_tool_message(self, state: AgentState, tool_name: Optional[str] = None) -> Optional[ToolMessage]:
        """
        Получает последнее сообщение от инструмента.
        
        Args:
            state: Текущее состояние агента с историей сообщений
            tool_name: Имя инструмента для фильтрации (опционально). Если None, возвращает первое найденное сообщение от любого инструмента
            
        Returns:
            Последнее сообщение от инструмента или None, если не найдено
            
        Raises:
            ValueError: Если указанный инструмент недоступен агенту
        """
        # Validate that tools are provided to this agent
        if not self.tools:
            logger.warning("No tools provided to agent %s", self.name)
            return None
        
        # If tool_name is specified, validate it exists
        if tool_name is not None:
            available_tool_names = [tool.name for tool in self.tools]
            if tool_name not in available_tool_names:
                raise ValueError(f"Tool '{tool_name}' is not available to agent '{self.name}'. Available tools: {available_tool_names}")
        
        messages = state.get("messages", [])
        
        # Ищем ToolMessage в обратном порядке (от последнего к первому)
        for message in reversed(messages):
            if isinstance(message, ToolMessage):
                # Если указано имя инструмента, проверяем соответствие
                if tool_name is None or message.name == tool_name:
                    return message
        
        return None
    
    def _check_for_tool_errors(self, state: AgentState) -> None:
        """Check if any tool execution failed and handle gracefully."""
        last_tool_message = self._get_last_tool_message(state)
        
        if last_tool_message and hasattr(last_tool_message, 'status') and last_tool_message.status == "error":
            logger.error("Tool execution failed: %s", last_tool_message.content)
            # raise ValueError(f"Tool execution failed: {last_tool_message.content}")

    def _extract_data_from_tool(self, state: AgentState, tool_name: Optional[str] = None) -> Optional[Any]:
        """
        Generic method to extract data from the last message of a specific tool.
        
        Args:
            state: Current agent state containing message history
            tool_name: Name of the tool to extract data from (optional). If None, uses the first available tool message
            
        Returns:
            Parsed data from the tool's last message, or None if not found/invalid
            
        Raises:
            ValueError: If the tool is not provided to this agent (raised by _get_last_tool_message)
        """
        logger.info(f"Extracting data from tool '{tool_name}' for agent '{self.name}'")
        
        # Get the last message from the specified tool (validation is handled in _get_last_tool_message)
        last_tool_message = self._get_last_tool_message(state, tool_name)
        if not last_tool_message:
            logger.info("No messages found for tool '%s'", tool_name or "any")
            return None
        
        logger.info(f"Found tool message: name={last_tool_message.name}, content_length={len(last_tool_message.content) if hasattr(last_tool_message, 'content') else 'N/A'}")
        
        # Check for errors
        if hasattr(last_tool_message, 'status') and last_tool_message.status == "error":
            logger.error("Tool '%s' execution failed: %s", last_tool_message.name, last_tool_message.content)
            return None
        
        # Parse the content as JSON
        try:
            import json
            data = json.loads(last_tool_message.content)
            logger.info("Successfully extracted data from tool '%s': %d items", last_tool_message.name, len(data) if isinstance(data, list) else 1)
            return data
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning("Failed to parse JSON data from tool '%s': %s. Content: %s", last_tool_message.name, e, last_tool_message.content[:200])
            return None
        