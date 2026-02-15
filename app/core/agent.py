"""Pydantic AI agent definition."""
import logging
from typing import Annotated, Literal
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider

from app.config import settings
from app.core.prompts import SYSTEM_PROMPT
from app.core.tools import search_tool, rag_tool, navigate_tool

logger = logging.getLogger(__name__)

class AgentResponse(BaseModel):
    """Structured response from the agent including classification."""
    content: str = Field(description="The detailed answer to the user's query")
    category: Literal["football", "tactical", "training", "general", "navigation"] = Field(
        description="The category of the query: 'football' (general knowledge), 'tactical' (formations/strategy), 'training' (methodology/drills), 'navigation' (ACTIVE intent to change pages), or 'general' (chit-chat or informational questions about the app)"
    )

# Global agent instance for lazy loading
_agent_instance = None

# Session history cache
# In a production app, this would be in a database (e.g., Redis)
session_history = {}


def clear_session_history(session_id: str = None):
    """Clear history for a specific session or all sessions."""
    global session_history
    if session_id:
        if session_id in session_history:
            del session_history[session_id]
    else:
        session_history = {}


def get_agent() -> Agent:
    """Get or create agent instance (lazy initialization)."""
    global _agent_instance
    if _agent_instance is None:
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set in environment variables")

        logger.info("Creating OpenAI provider for Pydantic AI")
        provider = OpenAIProvider(api_key=settings.OPENAI_API_KEY)

        model = OpenAIModel(
            model_name=settings.OPENAI_MODEL,
            provider=provider,
        )
        
        # Create agent with system prompt and tools
        _agent_instance = Agent(
            model=model,
            system_prompt=SYSTEM_PROMPT, # Baseline prompt
            tools=[search_tool, rag_tool, navigate_tool],
            output_type=AgentResponse,
        )
        
        logger.info(f"Pydantic AI agent initialized successfully with model: {settings.OPENAI_MODEL}")
    
    return _agent_instance


async def run_agent(query: str, session_id: str = None) -> dict:
    """
    Run the agent with a user query and session context.
    """
    try:
        logger.info(f"Running agent with query: {query[:100]}...")
        
        # Get agent instance
        agent = get_agent()
        
        # Ensure session ID
        if not session_id:
            from app.utils.helpers import generate_session_id
            session_id = generate_session_id()
            
        # Get or initialize history for this session
        history = session_history.get(session_id, [])
        
        # Build dynamic context (currently uploaded files)
        from app.services.rag_service import get_rag_service
        rag_service = get_rag_service()
        uploaded_files = rag_service._get_all_files()
        
        file_context = ""
        if uploaded_files:
            file_context = "\n\n**Currently Available Reports/Files:**\n- " + "\n- ".join(uploaded_files)
            file_context += "\n\nUse the `rag_tool` to search these files if the user asks any specific match or historical data questions."
        else:
            file_context = "\n\nNo files are currently uploaded. If the user asks about a match, suggest they upload the analysis report."

        # Run the agent with dynamic system prompt reinforcement and history
        # We prepend the file context to the query to ensure the agent is always aware of what's available
        # without needing to call the tool first.
        full_command = f"[Context: {file_context}]\n\nUser Query: {query}"
        
        result = await agent.run(
            full_command,
            message_history=history,
        )
        
        # Update history
        session_history[session_id] = result.all_messages()
        
        # If we have too many messages, prune old ones
        if len(session_history[session_id]) > 20:
             session_history[session_id] = session_history[session_id][-20:]
        
        # Extract response
        response_obj = result.output
        response_text = response_obj.content
        category = response_obj.category
        messages = result.all_messages()
        
        # Determine which tool was used
        tool_used = "general"
        target_route = None
        
        # Check if any tools were called in the current turn
        current_turn_messages = result.new_messages()
        if current_turn_messages:
            for msg in current_turn_messages:
                if hasattr(msg, 'parts'):
                    for part in msg.parts:
                        if hasattr(part, 'tool_name'):
                            if part.tool_name == "search_tool":
                                tool_used = "search"
                            elif part.tool_name == "rag_tool":
                                tool_used = "rag"
                            elif part.tool_name == "navigate_tool":
                                tool_used = "navigation"
        
        # Extract target_route for navigation
        if tool_used == "navigation":
             for msg in current_turn_messages:
                if hasattr(msg, 'parts'):
                    for part in msg.parts:
                        if hasattr(part, 'content'):
                            content = part.content
                            if hasattr(content, 'target_route'):
                                target_route = content.target_route
                            elif isinstance(content, dict) and 'target_route' in content:
                                target_route = content['target_route']

        return {
            "content": response_text,
            "category": category,
            "tool_used": tool_used,
            "session_id": session_id,
            "target_route": target_route,
            "metadata": {
                "model": settings.OPENAI_MODEL,
                "category": category,
                "available_files": uploaded_files
            }
        }
        
    except Exception as e:
        logger.error(f"Error running agent: {str(e)}", exc_info=True)
        raise Exception(f"Failed to process query: {str(e)}")

