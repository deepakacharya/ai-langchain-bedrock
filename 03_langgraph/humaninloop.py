"""
For some actions, you may want to require human approval before running
to ensure that everything is running as intended.
"""

# =====================================================
# Imports and setup
# =====================================================
import os
import json
import operator
import logging
from typing import Annotated, Sequence, TypedDict
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, END
from langchain_aws import ChatBedrock

# =====================================================
# Logging configuration
# =====================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# =====================================================
# Load environment variables
# =====================================================
load_dotenv()

os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY")
os.environ["AWS_DEFAULT_REGION"] = os.getenv("AWS_DEFAULT_REGION")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

# =====================================================
# Initialize LLM
# =====================================================
llm = ChatBedrock(model_id="amazon.nova-lite-v1:0", temperature=1)
logger.info("LLM initialized successfully.")

# =====================================================
# Tool definitions
# =====================================================
@tool
def multiply(first_number: int, second_number: int) -> int:
    """Multiply two integer numbers"""
    result = first_number * second_number
    logger.info(f"Multiplication performed: {first_number} * {second_number} = {result}")
    return result


@tool
def search(query: str):
    """Perform a web search on the user query"""
    logger.info(f"Performing web search for query: {query}")
    tavily = TavilySearchResults()
    result = tavily.invoke(query)
    logger.info("Search completed successfully.")
    return result


# =====================================================
# Prepare model with tools
# =====================================================
tools = [search, multiply]
model_with_tools = llm.bind_tools(tools)
tool_mapping = {tool.name: tool for tool in tools}
logger.info(f"Tool mapping initialized: {list(tool_mapping.keys())}")

# =====================================================
# Agent State Definition
# =====================================================
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# =====================================================
# Model Invocation Function  Assistant Node
# =====================================================
def invoke_model(state: AgentState):
    messages = state["messages"]
    question = messages[-1]
    logger.info(f"Invoking model for question: {question}")
    return {"messages": [model_with_tools.invoke(question)]}

# =====================================================
# Human-in-the-loop Tool Invocation (Console-based)
# =====================================================
def invoke_tool(state: AgentState):
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", [])

    if not tool_calls:
        raise Exception("No tool call found")

    tool_details = tool_calls[0]
    tool_name = tool_details["name"]
    args = tool_details["args"]

    logger.info(f"Selected tool: {tool_name}")

    # Human approval step
    if tool_name == "search":
        logger.warning("This action will perform an expensive web search.")
        while True:
            response = input("Do you want to continue? [y/n]: ").strip().lower()
            if response == "y":
                logger.info("Human approved search execution.")
                break
            elif response == "n":
                logger.warning("Human declined to execute web search.")
                raise Exception("Web search discarded by human.")
            else:
                logger.warning("Invalid input. Please type 'y' or 'n'.")

    logger.info(f"Executing tool '{tool_name}' with arguments: {args}")
    response = tool_mapping[tool_name].invoke(args)
    logger.info(f"Tool '{tool_name}' executed successfully.")
    return {"messages": [response]}

# =====================================================
# Router and Graph setup
# =====================================================
def router(state):
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", [])
    logger.info(f"Router inspection: Detected {len(tool_calls)} tool calls -> {tool_calls}")
    return "tool" if len(tool_calls) else "end"

graph = StateGraph(AgentState)
graph.add_node("ai_assistant", invoke_model)
graph.add_node("tool", invoke_tool)
graph.add_conditional_edges("ai_assistant", router, {"tool": "tool", "end": END})
graph.add_edge("tool", END)
graph.set_entry_point("ai_assistant")

app = graph.compile()
logger.info("LangGraph compiled successfully.")

# =====================================================
# Example Run
# =====================================================
if __name__ == "__main__":
    logger.info("Starting example run...")

    for s in app.stream({"messages": ["multiply 2 and 3"]}):
        logger.info(f"Stream output: {list(s.values())[0]}")
        print("----")

    logger.info("Execution completed successfully.")
