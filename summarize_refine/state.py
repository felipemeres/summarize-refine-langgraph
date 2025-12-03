"""State definitions for the Summarize Refine agent."""

from typing import Annotated, List, Optional, TypedDict, Union
import operator

from summarize_refine.utils.schemas import Source


class InputState(TypedDict):
    """Input state for the summarization graph.
    
    Attributes:
        input: The source content to summarize. Can be:
            - A Source object with content and metadata
            - A dict with 'content' and optional 'metadata' keys
            - A string (raw text, URL, or file path)
            - A list of Document objects or dicts with 'page_content'
        instructions: Optional custom instructions for summarization
        parent_configurable: Optional dict for passing configuration from parent graphs
    """
    input: Union[Source, dict, str, List[dict]]
    instructions: Optional[str]
    parent_configurable: Optional[dict]


class OverallState(InputState):
    """Internal state for processing.
    
    Attributes:
        contents: List of content chunks to process
        index: Current chunk index being processed
        summary: Current accumulated summary
        summarized_source: List of Source objects with summaries
    """
    contents: List[str]
    index: int
    summary: str
    summarized_source: Annotated[List[Source], operator.add]


class OutputState(TypedDict):
    """Output state containing the summarization results.
    
    Attributes:
        summarized_source: List of Source objects containing the content and its summary
        summary: The final summary text
    """
    summarized_source: List[Source]
    summary: str

