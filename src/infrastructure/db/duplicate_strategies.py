from enum import Enum


class DuplicateStrategy(Enum):
    UPDATE = "UPDATE"
    SKIP = "SKIP"
    ERROR = "ERROR"