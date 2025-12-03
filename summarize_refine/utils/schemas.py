"""Pydantic schemas for the Summarize Refine agent."""

from pydantic import BaseModel, Field
from typing import Optional, List


class Source(BaseModel):
    """Represents a source document with its content and summary."""
    
    content: str = Field(
        description="The content of the source.",
    )
    summary: Optional[str] = Field(
        None,
        description="The summary of the source.",
    )
    metadata: Optional[dict] = Field(
        None,
        description="The metadata of the source.",
    )


class Sources(BaseModel):
    """A collection of source documents."""
    
    sources: List[Source] = Field(
        description="The sources of the section.",
    )

