"""Configuration for the Summarize Refine agent."""

import os
from dataclasses import dataclass, fields, field
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig

from summarize_refine.utils.model_config import ModelConfig
from summarize_refine.prompts import (
    summarize_template_default, 
    refine_template_default,
    summarize_template_instructions,
    refine_template_instructions
)


@dataclass(kw_only=True)
class Configuration:
    """Configuration class for the Summarize Refine agent.
    
    Attributes:
        llm: Model string in format 'provider/model_name' (e.g., 'openai/gpt-4')
        summarize_template_default: Template for initial summary
        refine_template_default: Template for refining summaries
        summarize_template_instructions: Template when custom instructions provided
        refine_template_instructions: Refine template with custom instructions
        chunk_size: Size of text chunks for processing
        chunk_overlap: Overlap between chunks
        web_timeout: Timeout for web requests in seconds
        loader_type: Document loader type ('FirecrawlLoader' or 'SimpleWebLoader')
        max_source_length: Maximum source content length
        debug: Enable debug output
    """
    
    llm: str = "openai/gpt-4o-mini"
    
    summarize_template_default: str = summarize_template_default
    refine_template_default: str = refine_template_default
    summarize_template_instructions: str = summarize_template_instructions
    refine_template_instructions: str = refine_template_instructions
    
    chunk_size: int = 20000
    chunk_overlap: int = 0
    web_timeout: int = 20
    loader_type: str = "SimpleWebLoader"
    max_source_length: int = 140000
    debug: bool = False

    def get_model_config(self, model_name: Optional[str] = None) -> ModelConfig:
        """Get ModelConfig instance from configuration.
        
        Args:
            model_name: Optional model string to override the default
            
        Returns:
            ModelConfig instance for the specified model
        """
        return ModelConfig.from_string(model_name or self.llm)
    
    @classmethod
    def from_runnable_config(
        cls, config: Optional[RunnableConfig] = None
    ) -> "Configuration":
        """Create a Configuration instance from a RunnableConfig.
        
        Args:
            config: Optional RunnableConfig containing configurable values
            
        Returns:
            Configuration instance with values from config or defaults
        """
        configurable = (
            config["configurable"] if config and "configurable" in config else {}
        )
        values: dict[str, Any] = {
            f.name: os.environ.get(f.name.upper(), configurable.get(f.name))
            for f in fields(cls)
            if f.init
        }
        return cls(**{k: v for k, v in values.items() if v})

