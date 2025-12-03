"""Model configuration for various LLM providers."""

import os
from typing import Any, Dict, Optional
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Configuration for language models supporting multiple providers."""
    
    name: str
    settings: Dict[str, Any]
    
    @classmethod
    def get_openai(cls, openai_key: str, model_name: str = "gpt-4", **kwargs) -> 'ModelConfig':
        """Get OpenAI model configuration."""
        from langchain_openai import ChatOpenAI
        return cls(
            name=f"openai/{model_name}",
            settings={
                "model": ChatOpenAI(
                    model=model_name,
                    api_key=openai_key,
                    timeout=180,
                    **kwargs
                )
            },
        )

    @classmethod
    def get_groq(cls, groq_key: str, model_name: str = "llama-3.1-70b-versatile", **kwargs) -> 'ModelConfig':
        """Get Groq model configuration."""
        from langchain_groq import ChatGroq
        return cls(
            name=f"groq/{model_name}",
            settings={
                "model": ChatGroq(
                    api_key=groq_key,
                    model=model_name,
                    timeout=180,
                    **kwargs
                )
            },
        )

    @classmethod
    def get_ollama(cls, model_name: str = "qwen2.5:32b", **kwargs) -> 'ModelConfig':
        """Get Ollama model configuration."""
        from langchain_ollama import ChatOllama
        return cls(
            name=f"ollama/{model_name}",
            settings={
                "model": ChatOllama(
                    model=model_name,
                    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                    num_ctx=8192,
                    **kwargs
                )
            },
        )

    @classmethod
    def get_openrouter(cls, openrouter_key: str, model_name: str = "anthropic/claude-3-opus", **kwargs) -> 'ModelConfig':
        """Get OpenRouter model configuration."""
        from langchain_openai import ChatOpenAI
        return cls(
            name=f"openrouter/{model_name}",
            settings={
                "model": ChatOpenAI(
                    api_key=openrouter_key,
                    model=model_name,
                    base_url="https://openrouter.ai/api/v1",
                    timeout=180,
                    **kwargs
                )
            },
        )

    @classmethod
    def get_together(cls, together_key: str, model_name: str = "Qwen/Qwen2.5-72B-Instruct", **kwargs) -> 'ModelConfig':
        """Get Together AI model configuration."""
        from langchain_openai import ChatOpenAI
        return cls(
            name=f"together/{model_name}",
            settings={
                "model": ChatOpenAI(
                    api_key=together_key,
                    model=model_name,
                    base_url="https://api.together.xyz/v1",
                    **kwargs
                )
            },
        )
    
    @classmethod
    def get_google_aistudio(cls, google_aistudio_key: str, model_name: str = "gemini-2.0-flash-exp", **kwargs) -> 'ModelConfig':
        """Get Google AI Studio model configuration."""
        from langchain_google_genai import ChatGoogleGenerativeAI
        return cls(
            name=f"google_aistudio/{model_name}",
            settings={
                "model": ChatGoogleGenerativeAI(
                    api_key=google_aistudio_key,
                    model=model_name,
                    **kwargs
                )
            },
        )

    @classmethod
    def get_anthropic(cls, anthropic_key: str, model_name: str = "claude-3-5-sonnet-20240620", **kwargs) -> 'ModelConfig':
        """Get Anthropic model configuration."""
        from langchain_anthropic import ChatAnthropic
        return cls(
            name=f"anthropic/{model_name}",
            settings={
                "model": ChatAnthropic(
                    model=model_name,
                    api_key=anthropic_key,
                    max_tokens=6000,
                    max_retries=6,
                    **kwargs
                )
            },
        )

    @classmethod
    def get_deepseek(cls, deepseek_key: str, model_name: str = "deepseek-reasoner", **kwargs) -> 'ModelConfig':
        """Get DeepSeek model configuration."""
        from langchain_openai import ChatOpenAI
        return cls(
            name=f"deepseek/{model_name}",
            settings={
                "model": ChatOpenAI(
                    api_key=deepseek_key,
                    model=model_name,
                    base_url="https://api.deepseek.com",
                    **kwargs
                )
            },
        )
        
    def get_llm(self) -> Any:
        """Get the configured LLM instance."""
        return self.settings["model"]
    
    @classmethod
    def from_string(
        cls, 
        model_string: str, 
        *, 
        openai_key: Optional[str] = None, 
        groq_key: Optional[str] = None,
        openrouter_key: Optional[str] = None,
        together_key: Optional[str] = None,
        google_aistudio_key: Optional[str] = None,
        anthropic_key: Optional[str] = None,
        deepseek_key: Optional[str] = None,
        **kwargs
    ) -> 'ModelConfig':
        """
        Create ModelConfig from a model string specification.

        Format: 'provider/model_name'
        
        Examples: 
            - 'openai/gpt-4'
            - 'groq/llama3-groq-70b'
            - 'ollama/qwen2.5:72b'
            - 'openrouter/anthropic/claude-3-opus'
            - 'together/meta-llama/Llama-3.3-70B-Instruct-Turbo'
            - 'google_aistudio/gemini-2.0-flash-exp'
            - 'anthropic/claude-3-5-sonnet-20240620'
            - 'deepseek/deepseek-reasoner'
        """
        try:
            parts = model_string.split('/', 1)
            if len(parts) != 2:
                raise ValueError(f"Invalid model string format: {model_string}")
            
            provider, name = parts
            provider = provider.lower().strip()

            # Filter kwargs to only include common LLM parameters
            llm_kwargs = {k: v for k, v in kwargs.items() 
                         if k in {'temperature', 'max_retries', 'streaming', 'timeout', 'max_tokens', 'num_ctx'}}

            if provider == "openai":
                api_key = openai_key or os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OpenAI API key must be provided either directly or via OPENAI_API_KEY environment variable")
                return cls.get_openai(api_key, name, **llm_kwargs)
            elif provider == "groq":
                api_key = groq_key or os.getenv("GROQ_API_KEY")
                if not api_key:
                    raise ValueError("Groq API key must be provided either directly or via GROQ_API_KEY environment variable")
                return cls.get_groq(api_key, name, **llm_kwargs)
            elif provider == "openrouter":
                api_key = openrouter_key or os.getenv("OPENROUTER_API_KEY")
                if not api_key:
                    raise ValueError("OpenRouter API key must be provided either directly or via OPENROUTER_API_KEY environment variable")
                return cls.get_openrouter(api_key, name, **llm_kwargs)
            elif provider == "together":
                api_key = together_key or os.getenv("TOGETHER_API_KEY")
                if not api_key:
                    raise ValueError("Together API key must be provided either directly or via TOGETHER_API_KEY environment variable")
                return cls.get_together(api_key, name, **llm_kwargs)
            elif provider == "ollama":
                return cls.get_ollama(name, **llm_kwargs)
            elif provider == "google_aistudio":
                api_key = google_aistudio_key or os.getenv("GOOGLE_AISTUDIO_API_KEY")
                if not api_key:
                    raise ValueError("Google AI Studio API key must be provided either directly or via GOOGLE_AISTUDIO_API_KEY environment variable")
                return cls.get_google_aistudio(api_key, name, **llm_kwargs)
            elif provider == "anthropic":
                api_key = anthropic_key or os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise ValueError("Anthropic API key must be provided either directly or via ANTHROPIC_API_KEY environment variable")
                return cls.get_anthropic(api_key, name, **llm_kwargs)
            elif provider == "deepseek":
                api_key = deepseek_key or os.getenv("DEEPSEEK_API_KEY")
                if not api_key:
                    raise ValueError("DeepSeek API key must be provided either directly or via DEEPSEEK_API_KEY environment variable")
                return cls.get_deepseek(api_key, name, **llm_kwargs)
            else:
                raise ValueError(f"Unknown provider: {provider}")
                
        except Exception as e:
            print(f"Error creating model config: {str(e)}")
            raise

