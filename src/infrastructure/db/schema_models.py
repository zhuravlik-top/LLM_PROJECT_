from typing import Dict, List, Optional
from pydantic import BaseModel


class ColumnSchema(BaseModel):
    name: str
    type: str
    nullable: bool
    default: Optional[str] = None
    primary_key: bool


class ForeignKeySchema(BaseModel):
    constrained_columns: List[str]
    referred_schema: Optional[str] = None
    referred_table: Optional[str] = None
    referred_columns: List[str]


class IndexSchema(BaseModel):
    name: Optional[str] = None
    unique: bool
    column_names: List[str]


class TableSchema(BaseModel):
    columns: List[ColumnSchema]
    foreign_keys: List[ForeignKeySchema]
    indexes: List[IndexSchema]


class DatabaseSchema(BaseModel):
    tables: Dict[str, TableSchema]


