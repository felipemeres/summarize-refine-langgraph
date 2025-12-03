"""Main graph definition for the Summarize Refine agent.

This agent implements iterative refinement summarization:
1. Load and chunk the document
2. Generate initial summary from first chunk
3. Iteratively refine the summary with subsequent chunks

Reference: https://python.langchain.com/docs/how_to/summarize_refine/
"""

import os
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from summarize_refine.configuration import Configuration
from summarize_refine.state import OverallState, OutputState, InputState
from summarize_refine.utils.schemas import Source
from summarize_refine.utils.document_loader import get_document_loader


async def load_docs(state: OverallState, config: RunnableConfig) -> dict:
    """Load and split documents using utility functions.
    
    The function accepts various input formats through the state["input"] parameter:
    
    1. Dictionary format:
        {
            "content": str,  # The main text content
            "metadata": dict  # Optional metadata dictionary
        }
    
    2. String format:
        Direct string input that will be processed as content (URL, file path, or raw text)
        
    3. Source object:
        An object with attributes:
        - content: str  # The main text content
        - metadata: dict  # Optional metadata dictionary
        
    4. List format:
        A list of Document objects or dicts with 'page_content' and 'metadata'
    """
    parent_configurable = state.get("parent_configurable", {})
    source = state["input"]
    configurable = Configuration.from_runnable_config(config)
     
    # Get config values from parent_configurable first, fall back to local config
    chunk_size = parent_configurable.get("chunk_size", configurable.chunk_size)
    chunk_overlap = parent_configurable.get("chunk_overlap", configurable.chunk_overlap)
    debug = parent_configurable.get("debug", configurable.debug)
    web_timeout = parent_configurable.get("web_timeout", configurable.web_timeout)
    max_source_length = parent_configurable.get("max_source_length", configurable.max_source_length)
    loader_type = parent_configurable.get("loader_type", configurable.loader_type)
    
    # Handle different input types
    if isinstance(source, dict):
        text = source.get("content", "")
        metadata = source.get("metadata", {})
    elif isinstance(source, str):
        text = source
        metadata = {}
    elif isinstance(source, Source):
        text = source.content
        metadata = source.metadata or {}
    elif isinstance(source, Document):
        text = source.page_content
        metadata = source.metadata
    elif isinstance(source, list):
        # Handle list of documents
        for doc in source:
            if isinstance(doc, Document):
                text = doc.page_content
                metadata = doc.metadata
            else:
                text = doc.get("page_content", "")
                metadata = doc.get("metadata", {})
        return {"contents": [text], "metadata": metadata}
    else:
        raise ValueError(f"Invalid input type: {type(source)}")

    # Validate content
    if not text or not text.strip():
        raise ValueError("No content provided for summarization")
    
    # Apply length limit
    text = text[:max_source_length]
    
    if not isinstance(source, list):
        # Load content using document loader
        chunked_loader, temp_path, loader_type = await get_document_loader(
            source=text,
            max_source_length=max_source_length,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            debug=debug,
            web_timeout=web_timeout,
            loader_type=loader_type
        )
    
        try:
            docs = await chunked_loader.alazy_load()
            contents = [doc.page_content for doc in docs if doc.page_content and doc.page_content.strip()]
            
            if not contents:
                raise ValueError("No valid content was extracted from the source after processing")
                
            return {"contents": contents}
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except:
                    pass
    else:
        return {"contents": [doc.page_content for doc in source[0]]}


async def generate_initial_summary(state: OverallState, config: RunnableConfig) -> dict:
    """Generate the initial summary from the first chunk."""
    parent_configurable = state.get("parent_configurable", {})
    configurable = Configuration.from_runnable_config(config)
    
    llm_name = parent_configurable.get("llm_summarizer", configurable.llm)
    llm = configurable.get_model_config(llm_name).get_llm()
    
    prompt_args = {
        "context": state["contents"][0]
    }
    
    # Determine template based on instructions
    if state.get("instructions") is not None and state["instructions"].strip():
        prompt_args["instructions"] = state["instructions"]
        summarize_template = parent_configurable.get(
            "summarize_template_instructions", 
            configurable.summarize_template_instructions
        )
        optional_parts = {}
    else:
        summarize_template = parent_configurable.get(
            "summarize_template_default", 
            configurable.summarize_template_default
        )
        optional_parts = {}

    summarize_prompt = ChatPromptTemplate(
        [("human", summarize_template)]
    ).partial(**optional_parts)
    
    initial_summary_chain = summarize_prompt | llm | StrOutputParser()
    summary = await initial_summary_chain.ainvoke(prompt_args, config)
    
    # Build Source object
    source = state["input"]
    if isinstance(source, dict):
        content = source.get("content", "")
        metadata = source.get("metadata", {})
    elif isinstance(source, str):
        content = source
        metadata = {}
    elif isinstance(source, Document):
        content = source.page_content
        metadata = source.metadata
    elif hasattr(source, 'content'):
        content = source.content
        metadata = source.metadata or {}
    elif isinstance(source, list):
        for doc in source:
            if isinstance(doc, Document):
                content = doc.page_content
                metadata = doc.metadata
            else:
                content = doc.get("page_content", "")
                metadata = doc.get("metadata", {})
    else:
        raise ValueError(f"Invalid input type: {type(source)}")
        
    summarized_source = Source(
        content=content,
        summary=summary,
        metadata=metadata
    )
    return {"summary": summary, "index": 1, "summarized_source": [summarized_source]}


async def refine_summary(state: OverallState, config: RunnableConfig) -> dict:
    """Refine the summary with the next chunk."""
    parent_configurable = state.get("parent_configurable", {})
    configurable = Configuration.from_runnable_config(config)
    
    llm_name = parent_configurable.get("llm_summarizer", configurable.llm)
    llm = configurable.get_model_config(llm_name).get_llm()
    
    prompt_args = {
        "existing_answer": state["summary"],
        "context": state["contents"][state["index"]]
    }
    
    # Determine template based on instructions
    if state.get("instructions") is not None and state["instructions"].strip():
        prompt_args["instructions"] = state["instructions"]
        refine_template = parent_configurable.get(
            "refine_template_instructions", 
            configurable.refine_template_instructions
        )
        optional_parts = {}
    else:
        refine_template = parent_configurable.get(
            "refine_template_default", 
            configurable.refine_template_default
        )
        optional_parts = {}
    
    refine_prompt = ChatPromptTemplate(
        [("human", refine_template)]
    ).partial(**optional_parts)
    
    refine_summary_chain = refine_prompt | llm | StrOutputParser()
    summary = await refine_summary_chain.ainvoke(prompt_args, config)
    
    # Build Source object
    source = state["input"]
    if isinstance(source, dict):
        content = source.get("content", "")
        metadata = source.get("metadata", {})
    elif isinstance(source, str):
        content = source
        metadata = {}
    elif isinstance(source, Document):
        content = source.page_content
        metadata = source.metadata
    elif hasattr(source, 'content'):
        content = source.content
        metadata = source.metadata or {}
    elif isinstance(source, list):
        if isinstance(source[state["index"]], Document):
            content = source[state["index"]].page_content
            metadata = source[state["index"]].metadata
        else:
            content = source[state["index"]].get("page_content", "")
            metadata = source[state["index"]].get("metadata", {})
    else:
        raise ValueError(f"Invalid input type: {type(source)}")
        
    summarized_source = Source(
        content=content,
        summary=summary,
        metadata=metadata
    )
    return {"summary": summary, "index": state["index"] + 1, "summarized_source": [summarized_source]}


def should_refine(state: OverallState) -> Literal["refine_summary", "__end__"]:
    """Determine whether to continue refining or end."""
    if state["index"] >= len(state["contents"]):
        return END
    else:
        return "refine_summary"


# Build the graph
builder = StateGraph(OverallState, input=InputState, output=OutputState, config_schema=Configuration)
builder.add_node("load_docs", load_docs)
builder.add_node("generate_initial_summary", generate_initial_summary)
builder.add_node("refine_summary", refine_summary)

builder.add_edge(START, "load_docs")
builder.add_edge("load_docs", "generate_initial_summary")
builder.add_conditional_edges("generate_initial_summary", should_refine)
builder.add_conditional_edges("refine_summary", should_refine)

# Compile and export the graph
graph = builder.compile()
graph.name = "Summarize Refine"

