"""Basic usage examples for the Summarize Refine agent."""

import asyncio
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from summarize_refine import graph


async def summarize_text():
    """Example: Summarize raw text."""
    
    sample_text = """
    Artificial intelligence (AI) is the simulation of human intelligence processes 
    by machines, especially computer systems. Specific applications of AI include 
    expert systems, natural language processing, speech recognition and machine vision.
    
    AI can be categorized as either weak or strong. Weak AI, also known as narrow AI, 
    is an AI system that is designed and trained for a particular task. Virtual personal 
    assistants, such as Apple's Siri, are a form of weak AI.
    
    Strong AI, also known as artificial general intelligence (AGI), is an AI system 
    with generalized human cognitive abilities. When presented with an unfamiliar task, 
    a strong AI system can find a solution without human intervention.
    
    Machine learning is a subset of AI. Deep learning is a technique for implementing 
    machine learning. Machine learning and deep learning are the two most common ways 
    to implement AI today.
    """
    
    result = await graph.ainvoke({
        "input": sample_text,
        "instructions": None,
        "parent_configurable": None
    })
    
    print("=" * 60)
    print("SUMMARY OF RAW TEXT")
    print("=" * 60)
    print(result["summary"])
    print()


async def summarize_with_instructions():
    """Example: Summarize with custom instructions."""
    
    sample_text = """
    Q3 2024 Financial Results:
    
    Revenue: $4.2 billion (up 15% year-over-year)
    Operating Income: $890 million (up 22% year-over-year)
    Net Income: $720 million
    Earnings Per Share: $2.45
    
    Key Highlights:
    - Cloud services revenue grew 35% to $1.8 billion
    - Enterprise segment showed strong growth at 28%
    - Consumer segment remained flat due to market saturation
    - Operating margin improved to 21.2% from 19.1%
    
    Outlook:
    - Expecting Q4 revenue of $4.5-4.7 billion
    - Full year guidance raised to $16.5 billion
    - Continued investment in AI capabilities
    - New product launches planned for Q1 2025
    """
    
    result = await graph.ainvoke({
        "input": sample_text,
        "instructions": "Create a concise executive summary with bullet points highlighting the most important financial metrics and future outlook.",
        "parent_configurable": None
    })
    
    print("=" * 60)
    print("SUMMARY WITH CUSTOM INSTRUCTIONS")
    print("=" * 60)
    print(result["summary"])
    print()


async def summarize_url():
    """Example: Summarize a web page (requires OPENAI_API_KEY)."""
    
    # Note: This requires a valid API key and network access
    url = "https://en.wikipedia.org/wiki/Python_(programming_language)"
    
    try:
        result = await graph.ainvoke(
            {
                "input": url,
                "instructions": "Provide a brief overview of the programming language, its key features, and common use cases.",
                "parent_configurable": None
            },
            config={
                "configurable": {
                    "chunk_size": 10000,
                    "max_source_length": 50000
                }
            }
        )
        
        print("=" * 60)
        print(f"SUMMARY OF URL: {url}")
        print("=" * 60)
        print(result["summary"])
        print()
    except Exception as e:
        print(f"URL summarization failed (this may require API keys): {e}")


async def summarize_with_different_model():
    """Example: Using a different LLM model."""
    
    sample_text = "Your document content here..."
    
    # Check which API keys are available
    if os.getenv("ANTHROPIC_API_KEY"):
        model = "anthropic/claude-3-5-sonnet-20240620"
    elif os.getenv("GROQ_API_KEY"):
        model = "groq/llama-3.1-70b-versatile"
    elif os.getenv("GOOGLE_AISTUDIO_API_KEY"):
        model = "google_aistudio/gemini-2.0-flash-exp"
    else:
        model = "openai/gpt-4o-mini"  # Default
    
    print(f"Using model: {model}")
    
    result = await graph.ainvoke(
        {
            "input": sample_text,
            "instructions": None,
            "parent_configurable": None
        },
        config={
            "configurable": {
                "llm": model
            }
        }
    )
    
    print("Summary generated successfully!")
    return result


async def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("SUMMARIZE REFINE - EXAMPLES")
    print("=" * 60 + "\n")
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        print("Warning: No API key found. Set OPENAI_API_KEY or another provider's key in .env")
        print("Copy .env.example to .env and add your API key.\n")
        return
    
    # Run text summarization
    await summarize_text()
    
    # Run summarization with instructions
    await summarize_with_instructions()
    
    # Optionally run URL summarization
    # await summarize_url()


if __name__ == "__main__":
    asyncio.run(main())

