"""Prompt templates for the Summarize Refine agent."""

# Initial summary template (default behavior)
summarize_template_default = """
You are tasked with creating a comprehensive summary of the provided source. Please analyze the source thoroughly and create a well-structured summary that captures the key information, main themes, and important details.

**Source to summarize:**
{context}

Please provide a clear, concise, and informative summary that addresses the key points while following any specific instructions provided above.
"""

# Refining summary template (default behavior)
refine_template_default = """
You are tasked with refining and improving an existing summary by incorporating additional source from the same source document. Your goal is to create a comprehensive, cohesive summary that integrates both the existing summary and the new document chunk.

Current summary of the source so far:
{existing_answer}

Additional content from the same document:
{context}

**Please refine the summary by:**
1. Incorporating relevant information from this additional document chunk
2. Maintaining coherence and flow with the existing summary
3. Ensuring all important details from both the existing summary and new chunk are captured
4. Creating a unified summary that represents the complete document processed so far
5. Following any specific instructions provided above

Provide the refined summary that seamlessly integrates the existing summary with this additional document source.
"""

# Template when custom instructions are provided
summarize_template_instructions = """
{instructions}

Source:
{context}

"""

# Refine template when custom instructions are provided
refine_template_instructions = """
You are tasked with refining and improving an existing summary by incorporating additional source from the same source document.

{instructions}

**Current summary of the source so far:**
{existing_answer}

**Additional content from the same document:**
{context}
"""

