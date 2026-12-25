"""Shared building blocks for every product: data access, fiscal periods, formatting, LLM client."""
from . import db, fiscal, formatting, llm

__all__ = ["db", "fiscal", "formatting", "llm"]
