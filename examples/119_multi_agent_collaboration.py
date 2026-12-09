"""
Example: Multi-Agent Collaboration with Supervisor (Researcher and Writer)
===============================================================

This example demonstrates a LangGraph workflow where a supervisor agent coordinates
two specialist agents - a researcher and a writer - to produce a coherent report.
The supervisor decides the next step based on the current state, calling the researcher
to gather information, the writer to draft/revise the report, or finishing when done.

Requirements:
- Set the appropriate model provider environment variables (e.g., OPENAI_API_KEY, ANTHROPIC_API_KEY)
- Install langgraph and langchain packages
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage

# State definition
class ReportState(TypedDict):
    topic: str
    research_notes: list[str]
    report_draft: str
    messages: list
    next: str

# Provider-agnostic model initialization
model = init_chat_model("gpt-4o", temperature=0.2)

# Node functions
def supervisor_node(state: ReportState) -> dict:
    """Decide which agent to call next."""
    prompt = f"""
You are a supervisor coordinating a research and writing team.
Given the current state:
- Topic: {state['topic']}
- Research notes so far: {state['research_notes']}
- Report draft: {state['report_draft']}
- Conversation history: {state['messages']}

Decide the next action: either "researcher" to gather more information, "writer" to draft or revise the report, or "finish" if the report is complete.

Return exactly one of: "researcher", "writer", "finish".
"""
    response = model.invoke([HumanMessage(content=prompt)])
    decision = response.content.strip().lower()
    if decision not in ["researcher", "writer", "finish"]:
        decision = "writer"  # fallback
    return {"next": decision}

def researcher_node(state: ReportState) -> dict:
    """Gather information about the topic."""
    prompt = f"""
Research the topic: {state['topic']}
Based on the existing research notes: {state['research_notes']}
and the current report draft: {state['report_draft']}
Provide a concise, factual paragraph of new information that could be used in the report.
"""
    response = model.invoke([HumanMessage(content=prompt)])
    new_note = response.content.strip()
    updated_notes = state['research_notes'] + [new_note]
    messages = state['messages'] + [AIMessage(content=f"Researcher: {new_note}")]
    return {"research_notes": updated_notes, "messages": messages}

def writer_node(state: ReportState) -> dict:
    """Write or revise the report based on research notes."""
    prompt = f"""
Write a coherent report on the topic: {state['topic']}
Using the following research notes:
{chr(10).join('- ' + note for note in state['research_notes'])}

Current draft (if any):
{state['report_draft']}

Revise or produce a complete report that synthesizes the information. Return the full report text.
"""
    response = model.invoke([HumanMessage(content=prompt)])
    draft = response.content.strip()
    messages = state['messages'] + [AIMessage(content=f"Writer: {draft}")]
    return {"report_draft": draft, "messages": messages}

# Graph construction
def build_graph():
    workflow = StateGraph(ReportState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("writer", writer_node)

    workflow.set_entry_point("supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        lambda state: state["next"],
        {
            "researcher": "researcher",
            "writer": "writer",
            "finish": END,
        },
    )

    workflow.add_edge("researcher", "supervisor")
    workflow.add_edge("writer", "supervisor")

    return workflow.compile()

# Main demo
if __name__ == "__main__":
    app = build_graph()
    initial_state = {
        "topic": "The impact of climate change on agriculture",
        "research_notes": [],
        "report_draft": "",
        "messages": [],
        "next": "",
    }
    result = app.invoke(initial_state)
    print("Final Report:")
    print(result["report_draft"])
    print("\nResearch Notes:")
    for i, note in enumerate(result["research_notes"], 1):
        print(f"{i}. {note}")
