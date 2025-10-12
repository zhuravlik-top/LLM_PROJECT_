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
    
    @abstractmethod
    def _prepare_input(self, state: AgentState) -> Any:
        """Подготавливает список сообщений для модели"""
        pass
    
    @abstractmethod
    async def _handle_output(self, result: Any, state: AgentState) -> AgentState:
        """Обрабатывает результат выполнения цепочки"""
        pass
    
    async def __call__(self, state: AgentState) -> AgentState:
        """Основной метод обработки с использованием Runnable"""
        logger.info("[%s] Agent execution started", self.name)
        logger.debug("[%s] Input state: %s...", self.name, state.get('messages', 'N/A')[:100])
        
        try:
            # Подготавливаем входные данные
            messages = self._prepare_input(state)
            
            # Выполняем модель напрямую на списке сообщений
            result = await self.runnable_chain.ainvoke(messages)
            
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
    
    def _check_for_tool_errors(self, state: AgentState) -> None:
        """Check if any tool execution failed and raise an error if so."""
        from langchain_core.messages import ToolMessage
        
        messages = state.get("messages", [])
        for message in reversed(messages):
            if isinstance(message, ToolMessage):
                # Check if this is an error message
                if message.status == "error":
                    logger.error("Tool execution failed: %s", message.content)
                    raise RuntimeError(f"Tool '{message.name}' failed: {message.content}")
                # Stop checking after we find the first ToolMessage (most recent tool call)
                break
        