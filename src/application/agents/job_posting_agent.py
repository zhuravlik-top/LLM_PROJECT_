import logging
from src.application.agents.sql_agent import SQLAgent
from src.application.models.agent_state import AgentState
from src.settings.app_settings import get_settings


logger = logging.getLogger(__name__)


class JobPostingAgent(SQLAgent):
    def __init__(self) -> None:
        super().__init__()
        # Override the agent name and prompt variables to use a dedicated prompt
        self.name = "job_posting_agent"
        self.prompt_variables = ["db_schema"]
        # Recreate prompt and chain because name changed
        self.prompt_template = self._create_prompt_template()
        self.runnable_chain = self._create_runnable_chain()

    def get_system_prompt(self) -> str:
        """Reuse SQL agent system prompt for job posting agent."""
        settings = get_settings()
        path = f"{settings.PROMPTS_PATH}/sql_agent_prompt.txt"
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    async def _aprepare_input(self, state: AgentState) -> AgentState:
        schema_text = self._load_schema_text()
        state["db_schema"] = schema_text
        logger.info("Prepared input. Loaded compact jobposting schema text")
        return state

    def _load_schema_text(self) -> str:
        settings = get_settings()
        path = f"{settings.PROMPTS_PATH}/job_posting_schema.txt"
        with open(path, "r", encoding="utf-8") as f:
            return f.read()


