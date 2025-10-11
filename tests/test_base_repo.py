"""Unit tests for BaseRepository class (async)."""

import pytest
from typing import List, Optional
from sqlmodel import SQLModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy import text

from src.infrastructure.db.repositories.base_repo import BaseRepository
from src.infrastructure.db.duplicate_strategies import DuplicateStrategy


# Dummy SQLModel classes for testing
class DummyModel(SQLModel, table=True):
    """Dummy model for testing."""
    __tablename__ = "dummy_model"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(max_length=100)
    email: str = Field(max_length=100)
    age: Optional[int] = Field(default=None)
    is_active: bool = Field(default=True)


class DummyModelWithUnique(SQLModel, table=True):
    """Dummy model with unique constraints for testing upsert."""
    __tablename__ = "dummy_model_with_unique"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(max_length=100)
    email: str = Field(max_length=100, unique=True)
    age: Optional[int] = Field(default=None)


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"

import pytest_asyncio

@pytest_asyncio.fixture
async def async_engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def session(async_engine):
    """Create async database session."""
    session_factory = async_sessionmaker(async_engine, expire_on_commit=False, class_=AsyncSession)
    async with session_factory() as session:
        yield session


@pytest.fixture
def repo(session):
    """Create BaseRepository instance for testing."""
    return BaseRepository(session, DummyModel)


@pytest.fixture
def repo_with_unique(session):
    """Create BaseRepository instance for testing with unique model."""
    return BaseRepository(session, DummyModelWithUnique)


@pytest_asyncio.fixture
async def sample_data(session):
    """Create sample test data."""
    test_records = [
        DummyModel(name="Alice", email="alice@example.com", age=25, is_active=True),
        DummyModel(name="Bob", email="bob@example.com", age=30, is_active=False),
        DummyModel(name="Charlie", email="charlie@example.com", age=None, is_active=True),
    ]
    session.add_all(test_records)
    await session.commit()
    return test_records


class TestBaseRepository:
    """Test cases for BaseRepository class."""

    def test_init(self, session):
        """Test repository initialization."""
        repo = BaseRepository(session, DummyModel)
        assert repo.session == session
        assert repo.model_class == DummyModel

    @pytest.mark.asyncio
    async def test_get_all_empty(self, repo):
        """Test get_all with empty database."""
        result = await repo.get_all()
        assert result == []

    @pytest.mark.asyncio
    async def test_get_all_with_data(self, repo, sample_data):
        """Test get_all with existing data."""
        result = await repo.get_all()
        assert len(result) == 3
        assert all(isinstance(record, DummyModel) for record in result)

    @pytest.mark.asyncio
    async def test_get_by_id_single(self, repo, sample_data):
        """Test get_by_id with single ID."""
        result = await repo.get_by_id(1)
        assert result is not None
        assert result.id == 1
        assert result.name == "Alice"

    @pytest.mark.asyncio
    async def test_get_by_id_multiple(self, repo, sample_data):
        """Test get_by_id with multiple IDs - should raise an error as method doesn't support multiple IDs."""
        # The get_by_id method doesn't actually support multiple IDs despite the type hint
        with pytest.raises(Exception):  # SQLAlchemy will raise an InvalidRequestError
            await repo.get_by_id([1, 2])

    @pytest.mark.asyncio
    async def test_get_by_id_nonexistent(self, repo):
        """Test get_by_id with nonexistent ID."""
        result = await repo.get_by_id(999)
        assert result is None

    @pytest.mark.asyncio
    async def test_count_all_empty(self, repo):
        """Test count_all with empty database."""
        result = await repo.count_all()
        assert result == 0

    @pytest.mark.asyncio
    async def test_count_all_with_data(self, repo, sample_data):
        """Test count_all with existing data."""
        result = await repo.count_all()
        assert result == 3

    @pytest.mark.asyncio
    async def test_filter_by_empty_filters(self, repo, sample_data):
        """Test filter_by with empty filters list."""
        result = await repo.filter_by([])
        assert len(result) == 3  # Should return all records

    @pytest.mark.asyncio
    async def test_filter_by_single_condition(self, repo, sample_data):
        """Test filter_by with single condition."""
        result = await repo.filter_by([DummyModel.name == "Alice"])
        assert len(result) == 1
        assert result[0].name == "Alice"

    @pytest.mark.asyncio
    async def test_filter_by_tuple_condition(self, repo, sample_data):
        """Test filter_by with tuple condition."""
        result = await repo.filter_by([(DummyModel.name, "Bob")])
        assert len(result) == 1
        assert result[0].name == "Bob"

    @pytest.mark.asyncio
    async def test_filter_by_none_value(self, repo, sample_data):
        """Test filter_by with None value."""
        result = await repo.filter_by([(DummyModel.age, None)])
        assert len(result) == 1
        assert result[0].name == "Charlie"

    @pytest.mark.asyncio
    async def test_filter_by_multiple_conditions(self, repo, sample_data):
        """Test filter_by with multiple conditions."""
        result = await repo.filter_by([
            DummyModel.is_active == True,
            (DummyModel.age, 25)
        ])
        assert len(result) == 1
        assert result[0].name == "Alice"

    @pytest.mark.asyncio
    async def test_filter_in(self, repo, sample_data):
        """Test filter_in method."""
        result = await repo.filter_in(DummyModel.name, ["Alice", "Bob"])
        assert len(result) == 2
        names = [record.name for record in result]
        assert "Alice" in names
        assert "Bob" in names

    @pytest.mark.asyncio
    async def test_filter_in_empty_values(self, repo, sample_data):
        """Test filter_in with empty values list."""
        result = await repo.filter_in(DummyModel.name, [])
        assert result == []

    def test_create_field_filter_none(self, repo):
        """Test _create_field_filter with None value."""
        filter_condition = repo._create_field_filter(DummyModel.age, None)
        # This should create an IS NULL condition
        assert filter_condition is not None

    def test_create_field_filter_value(self, repo):
        """Test _create_field_filter with actual value."""
        filter_condition = repo._create_field_filter(DummyModel.age, 25)
        # This should create an equality condition
        assert filter_condition is not None

    # Transaction context management moved outside of repo; not applicable here

    @pytest.mark.asyncio
    async def test_delete_by_id_single(self, repo, sample_data):
        """Test delete with single ID."""
        result = await repo.delete(1)
        assert result == 1
        
        # Verify record was deleted
        remaining = await repo.get_all()
        assert len(remaining) == 2
        assert all(record.id != 1 for record in remaining)

    @pytest.mark.asyncio
    async def test_delete_by_id_multiple(self, repo, sample_data):
        """Test delete with multiple IDs."""
        result = await repo.delete([1, 2])
        assert result == 2
        
        # Verify records were deleted
        remaining = await repo.get_all()
        assert len(remaining) == 1
        assert remaining[0].id == 3

    @pytest.mark.asyncio
    async def test_delete_by_record_instance(self, repo, sample_data):
        """Test delete with record instance."""
        record = sample_data[0]
        result = await repo.delete(record)
        assert result == 1
        
        # Verify record was deleted
        remaining = await repo.get_all()
        assert len(remaining) == 2

    @pytest.mark.asyncio
    async def test_delete_by_record_list(self, repo, sample_data):
        """Test delete with list of record instances."""
        records = sample_data[:2]
        result = await repo.delete(records)
        assert result == 2
        
        # Verify records were deleted
        remaining = await repo.get_all()
        assert len(remaining) == 1

    @pytest.mark.asyncio
    async def test_delete_none(self, repo, sample_data):
        """Test delete with None input."""
        result = await repo.delete(None)
        assert result == 0

    @pytest.mark.asyncio
    async def test_delete_empty_list(self, repo, sample_data):
        """Test delete with empty list."""
        result = await repo.delete([])
        assert result == 0

    @pytest.mark.asyncio
    async def test_delete_nonexistent_id(self, repo, sample_data):
        """Test delete with nonexistent ID."""
        result = await repo.delete(999)
        assert result == 0

    @pytest.mark.asyncio
    async def test_delete_invalid_type(self, repo):
        """Test delete with invalid type."""
        with pytest.raises(ValueError, match="invalid literal for int"):
            await repo.delete("invalid")

    @pytest.mark.asyncio
    async def test_upsert_single_new_record(self, repo_with_unique):
        """Test upsert with single new record."""
        record = DummyModelWithUnique(name="Test", email="test@example.com", age=25)
        result = await repo_with_unique.upsert(record, unique_fields=["email"])
        
        assert result is not None
        assert result.id is not None
        assert result.name == "Test"
        assert result.email == "test@example.com"

    @pytest.mark.asyncio
    async def test_upsert_multiple_new_records(self, repo_with_unique):
        """Test upsert with multiple new records."""
        records = [
            DummyModelWithUnique(name="Test1", email="test1@example.com", age=25),
            DummyModelWithUnique(name="Test2", email="test2@example.com", age=30),
        ]
        result = await repo_with_unique.upsert(records, unique_fields=["email"])
        
        assert len(result) == 2
        assert all(record.id is not None for record in result)

    @pytest.mark.asyncio
    async def test_upsert_update_existing(self, repo_with_unique):
        """Test upsert with existing record (update strategy)."""
        # Create initial record
        record = DummyModelWithUnique(name="Test", email="test@example.com", age=25)
        await repo_with_unique.upsert(record, unique_fields=["email"])
        
        # Update the record
        updated_record = DummyModelWithUnique(name="Updated", email="test@example.com", age=30)
        result = await repo_with_unique.upsert(updated_record, unique_fields=["email"])
        
        assert result.name == "Updated"
        assert result.age == 30
        assert result.email == "test@example.com"

    @pytest.mark.asyncio
    async def test_upsert_skip_duplicate(self, repo_with_unique):
        """Test upsert with skip duplicate strategy."""
        # Create initial record
        record = DummyModelWithUnique(name="Test", email="test@example.com", age=25)
        await repo_with_unique.upsert(record, unique_fields=["email"])
        
        # Try to insert duplicate with skip strategy
        duplicate_record = DummyModelWithUnique(name="Duplicate", email="test@example.com", age=30)
        result = await repo_with_unique.upsert(
            duplicate_record, 
            unique_fields=["email"], 
            duplicate_strategy=DuplicateStrategy.SKIP
        )
        
        # Should return the original record, not the duplicate
        assert result.name == "Test"
        assert result.age == 25

    @pytest.mark.asyncio
    async def test_upsert_error_on_duplicate(self, repo_with_unique):
        """Test upsert with error on duplicate strategy."""
        # Create initial record
        record = DummyModelWithUnique(name="Test", email="test@example.com", age=25)
        await repo_with_unique.upsert(record, unique_fields=["email"])
        
        # Try to insert duplicate with error strategy
        duplicate_record = DummyModelWithUnique(name="Duplicate", email="test@example.com", age=30)
        with pytest.raises(IntegrityError):
            await repo_with_unique.upsert(
                duplicate_record, 
                unique_fields=["email"], 
                duplicate_strategy=DuplicateStrategy.ERROR
            )

    @pytest.mark.asyncio
    async def test_upsert_none_records(self, repo_with_unique):
        """Test upsert with None records."""
        with pytest.raises(ValueError, match="records must not be None"):
            await repo_with_unique.upsert(None)

    @pytest.mark.asyncio
    async def test_upsert_empty_list(self, repo_with_unique):
        """Test upsert with empty list."""
        result = await repo_with_unique.upsert([])
        assert result == []

    @pytest.mark.asyncio
    async def test_upsert_no_unique_fields(self, repo_with_unique):
        """Test upsert without unique fields."""
        record = DummyModelWithUnique(name="Test", email="test@example.com", age=25)
        with pytest.raises(ValueError, match="unique_fields must be provided"):
            await repo_with_unique.upsert(record)

    def test_build_key_from_obj(self, repo_with_unique):
        """Test _build_key_from_obj method."""
        record = DummyModelWithUnique(name="Test", email="test@example.com", age=25)
        key = repo_with_unique._build_key_from_obj(record, ["email"])
        assert key == ("test@example.com",)

    @pytest.mark.asyncio
    async def test_fetch_existing_by_keys_empty(self, repo_with_unique):
        """Test _fetch_existing_by_keys with empty keys list."""
        result = await repo_with_unique._fetch_existing_by_keys(["email"], [])
        assert result == {}

    @pytest.mark.asyncio
    async def test_fetch_existing_by_keys_with_data(self, repo_with_unique):
        """Test _fetch_existing_by_keys with existing data."""
        # Create a record first
        record = DummyModelWithUnique(name="Test", email="test@example.com", age=25)
        await repo_with_unique.upsert(record, unique_fields=["email"])
        
        # Fetch by keys
        keys = [("test@example.com",)]
        result = await repo_with_unique._fetch_existing_by_keys(["email"], keys)
        
        assert len(result) == 1
        assert ("test@example.com",) in result
        assert result[("test@example.com",)].name == "Test"

    def test_resolve_unique_fields_and_strategy(self, repo_with_unique):
        """Test _resolve_unique_fields_and_strategy method."""
        key_fields, strategy = repo_with_unique._resolve_unique_fields_and_strategy(
            ["email"], DuplicateStrategy.SKIP
        )
        assert key_fields == ["email"]
        assert strategy == DuplicateStrategy.SKIP

    def test_resolve_unique_fields_and_strategy_defaults(self, repo_with_unique):
        """Test _resolve_unique_fields_and_strategy with None values."""
        with pytest.raises(ValueError, match="unique_fields must be provided"):
            repo_with_unique._resolve_unique_fields_and_strategy(None, None)
