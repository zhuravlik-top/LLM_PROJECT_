"""Tests for ParserAgent"""

import pytest
from unittest.mock import AsyncMock, Mock, patch
from langchain_core.messages import HumanMessage
from src.application.agents.parser_agent import ParserAgent
from src.application.models.agent_state import AgentState
from src.application.models.parser_agent_models import (
    ParserAgentOutput, 
    Specialization, 
    SpecializationScore,
    Salary,
    Requirements,
    EducationDescription,
    EducationLevel,
    WorkModelDescription,
    WorkModel,
)


@pytest.fixture
def mock_llm():
    """Create a mock LLM for testing."""
    mock = Mock()
    mock.with_structured_output = Mock(return_value=mock)
    return mock


@pytest.mark.asyncio
async def test_parser_agent_basic_job_posting(mock_llm) -> None:
    """Test that parser agent correctly extracts information from a basic job posting."""
    # Mock the LLM response
    mock_output = ParserAgentOutput(
        specializations=[
            SpecializationScore(
                specialization=Specialization.PYTHON_BACKEND_DEVELOPER,
                score=95,
                reason="Strong focus on Python and backend technologies"
            )
        ],
        salary=Salary(min_salary=3000, max_salary=5000, currency="USD"),
        benefits=["Health insurance"],
        responsibilities=["Develop backend APIs"],
        requirements=Requirements(
            years_of_experience=3,
            education=EducationDescription(
                education_level=EducationLevel.BACHELOR,
                education_field="Computer Science"
            ),
            technical_skills=["Python", "FastAPI", "Django", "PostgreSQL"],
            soft_skills=["communication", "team player"],
            language="English B2+",
            other_requirements=[]
        ),
        work_model=WorkModelDescription(
            work_model=WorkModel.HYBRID,
            description="Office-based with remote flexibility"
        )
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(ParserAgent, '_create_runnable_chain', return_value=mock_chain):
            parser_agent = ParserAgent()
            
            # Arrange
            job_posting_text = """
            Python Backend Developer
            
            We are looking for an experienced Python Backend Developer to join our team.
            
            Requirements:
            - 3+ years of experience with Python
            - Strong knowledge of FastAPI and Django
            - Experience with PostgreSQL
            - Good communication skills
            - Team player
            - English B2+
            
            Salary: $3000 - $5000
            """
            
            state = AgentState(
                messages=[HumanMessage(content=job_posting_text)]
            )
            
            # Act
            result_state = await parser_agent(state)
            
            # Assert
            assert "parser_output" in result_state
            parser_output = result_state["parser_output"]
            assert isinstance(parser_output, ParserAgentOutput)
            assert len(parser_output.specializations) > 0
            assert any(spec.specialization == Specialization.PYTHON_BACKEND_DEVELOPER for spec in parser_output.specializations)
            assert parser_output.salary.min_salary > 0
            assert parser_output.salary.max_salary > 0
            assert len(parser_output.requirements.technical_skills) > 0


@pytest.mark.asyncio
async def test_parser_agent_data_scientist_job(mock_llm) -> None:
    """Test that parser agent correctly identifies data scientist specialization."""
    # Mock the LLM response
    mock_output = ParserAgentOutput(
        specializations=[
            SpecializationScore(
                specialization=Specialization.DATA_SCIENTIST,
                score=92,
                reason="Focus on ML, statistical analysis, and data science tools"
            )
        ],
        salary=Salary(min_salary=8000, max_salary=12000, currency="PLN"),
        benefits=[],
        responsibilities=["Develop ML models", "Statistical analysis"],
        requirements=Requirements(
            years_of_experience=2,
            education=EducationDescription(
                education_level=EducationLevel.MASTER,
                education_field="Computer Science"
            ),
            technical_skills=["Python", "NumPy", "Pandas", "scikit-learn", "TensorFlow", "SQL"],
            soft_skills=["Problem-solving"],
            language="English",
            other_requirements=[]
        ),
        work_model=WorkModelDescription(
            work_model=WorkModel.HYBRID,
            description="Hybrid work model"
        )
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(ParserAgent, '_create_runnable_chain', return_value=mock_chain):
            parser_agent = ParserAgent()
            
            # Arrange
            job_posting_text = """
            Data Scientist Position
            
            Join our AI team as a Data Scientist!
            
            Required Skills:
            - Python, NumPy, Pandas
            - Machine Learning (scikit-learn, TensorFlow)
            - SQL
            - Statistical analysis
            - Problem-solving skills
            - Master's degree in Computer Science or related field
            
            Salary: 8000-12000 PLN
            """
            
            state = AgentState(
                messages=[HumanMessage(content=job_posting_text)]
            )
            
            # Act
            result_state = await parser_agent(state)
            
            # Assert
            assert "parser_output" in result_state
            parser_output = result_state["parser_output"]
            assert isinstance(parser_output, ParserAgentOutput)
            assert any(spec.specialization == Specialization.DATA_SCIENTIST for spec in parser_output.specializations)
            assert parser_output.salary.currency == "PLN"
            assert "Python" in parser_output.requirements.technical_skills or any("python" in skill.lower() for skill in parser_output.requirements.technical_skills)


@pytest.mark.asyncio
async def test_parser_agent_output_structure(mock_llm) -> None:
    """Test that parser agent returns properly structured output."""
    # Mock the LLM response
    mock_output = ParserAgentOutput(
        specializations=[
            SpecializationScore(
                specialization=Specialization.FRONTEND_DEVELOPER,
                score=90,
                reason="Focus on frontend technologies"
            )
        ],
        salary=Salary(min_salary=4000, max_salary=6000, currency="EUR"),
        benefits=[],
        responsibilities=["Build UI components"],
        requirements=Requirements(
            years_of_experience=2,
            education=EducationDescription(
                education_level=EducationLevel.BACHELOR,
                education_field="Computer Science"
            ),
            technical_skills=["React", "TypeScript", "CSS"],
            soft_skills=["communication"],
            language="English",
            other_requirements=[]
        ),
        work_model=WorkModelDescription(
            work_model=WorkModel.HYBRID,
            description="Hybrid work"
        )
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(ParserAgent, '_create_runnable_chain', return_value=mock_chain):
            parser_agent = ParserAgent()
            
            # Arrange
            job_posting_text = """
            Frontend Developer
            
            Technologies: React, TypeScript, CSS
            Salary: 4000-6000 EUR
            Requirements: 2+ years experience, good English
            """
            
            state = AgentState(
                messages=[HumanMessage(content=job_posting_text)]
            )
            
            # Act
            result_state = await parser_agent(state)
            
            # Assert
            assert "parser_output" in result_state
            parser_output = result_state["parser_output"]
            assert isinstance(parser_output, ParserAgentOutput)
            assert isinstance(parser_output.specializations, list)
            assert all(hasattr(spec, 'specialization') and hasattr(spec, 'score') and hasattr(spec, 'reason') for spec in parser_output.specializations)
            assert hasattr(parser_output.salary, 'min_salary')
            assert hasattr(parser_output.salary, 'max_salary')
            assert hasattr(parser_output.salary, 'currency')
            assert hasattr(parser_output.requirements, 'technical_skills')
            assert hasattr(parser_output.requirements, 'soft_skills')
            assert hasattr(parser_output.requirements, 'other_requirements')


@pytest.mark.asyncio
async def test_parser_agent_no_salary_job(mock_llm) -> None:
    """Test that parser agent handles job postings without salary information."""
    # Mock the LLM response
    mock_output = ParserAgentOutput(
        specializations=[
            SpecializationScore(
                specialization=Specialization.JAVA_BACKEND_DEVELOPER,
                score=88,
                reason="Focus on Java backend development"
            )
        ],
        salary=Salary(min_salary=0, max_salary=0, currency="UNKNOWN"),
        benefits=[],
        responsibilities=["Develop Java applications"],
        requirements=Requirements(
            years_of_experience=0,
            education=EducationDescription(
                education_level=EducationLevel.BACHELOR,
                education_field="Computer Science"
            ),
            technical_skills=["Java", "Spring Boot", "REST API", "MySQL"],
            soft_skills=[],
            language="English",
            other_requirements=[]
        ),
        work_model=WorkModelDescription(
            work_model=WorkModel.ON_SITE,
            description="On-site work"
        )
    )
    
    with patch('src.application.agents.base_agent.get_chat_model', return_value=mock_llm):
        # Setup mock chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke = AsyncMock(return_value=mock_output)
        
        with patch.object(ParserAgent, '_create_runnable_chain', return_value=mock_chain):
            parser_agent = ParserAgent()
            
            # Arrange
            job_posting_text = """
            Java Developer
            
            Looking for a Java developer with Spring Boot experience.
            Requirements: Java, Spring Boot, REST API, MySQL
            """
            
            state = AgentState(
                messages=[HumanMessage(content=job_posting_text)]
            )
            
            # Act
            result_state = await parser_agent(state)
            
            # Assert
            assert "parser_output" in result_state
            parser_output = result_state["parser_output"]
            assert isinstance(parser_output, ParserAgentOutput)
            # When no salary is mentioned, agent should use 0/UNKNOWN or similar defaults
            assert parser_output.salary is not None





