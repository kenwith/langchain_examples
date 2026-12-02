"""Ollama async plan-and-execute agent using LangGraph.

This example builds a plan-and-execute agent with LangGraph and Ollama.
The agent creates a plan, executes steps, and replans until the task is complete.
It uses async model invocation (ainvoke) throughout.

| Field | Value |
|-------|-------|
| Model | llama3.1 (default, configurable via OLLAMA_MODEL) |
| Provider | Ollama |
| Framework | LangGraph |
"""

import asyncio
import operator
import os
from typing import Annotated, List, Tuple, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph


class PlanExecuteState(TypedDict):
    input: str
    plan: List[str]
    past_steps: Annotated[List[Tuple[str, str]], operator.add]
    response: str


model = init_chat_model(
    os.getenv("OLLAMA_MODEL", "llama3.1"),
    model_provider="ollama",
    temperature=0,
    base_url=os.getenv("OLLAMA_BASE_URL"),
)

planner_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a planner. Given a task, create a simple, actionable plan "
            "as a JSON list of strings. Do not include any other text.",
        ),
        ("human", "Task: {input}"),
    ]
)

executor_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an executor. Perform the given step and return the result. Be concise.",
        ),
        (
            "human",
            "Original task: {input}\nCurrent step: {step}\nPrevious steps and results: {past_steps}",
        ),
    ]
)

replanner_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a replanner. Given the original task, the current plan, and the results "
            "of executed steps, decide whether the plan is complete. If complete, provide a final "
            "response. If not, provide an updated plan as a JSON list of strings. Return a JSON "
            "object with keys 'response' and 'plan'. Set 'response' to null if the plan is not complete.",
        ),
        (
            "human",
            "Original task: {input}\nCurrent plan: {plan}\nExecuted steps and results: {past_steps}",
        ),
    ]
)

planner_chain = planner_prompt | model | JsonOutputParser()
executor_chain = executor_prompt | model | StrOutputParser()
replanner_chain = replanner_prompt | model | JsonOutputParser()


async def plan_node(state: PlanExecuteState) -> dict:
    plan = await planner_chain.ainvoke({"input": state["input"]})
    return {"plan": plan}


async def execute_node(state: PlanExecuteState) -> dict:
    step = state["plan"][0]
    past_steps = state.get("past_steps", [])
    result = await executor_chain.ainvoke(
        {
            "input": state["input"],
            "step": step,
            "past_steps": past_steps,
        }
    )
    return {
        "past_steps": [(step, result)],
        "plan": state["plan"][1:],
    }


async def replan_node(state: PlanExecuteState) -> dict:
    replan_result = await replanner_chain.ainvoke(
        {
            "input": state["input"],
            "plan": state["plan"],
            "past_steps": state.get("past_steps", []),
        }
    )
    response = replan_result.get("response")
    if response:
        return {"response": response}
    return {"plan": replan_result.get("plan", [])}


def should_continue(state: PlanExecuteState) -> str:
    if "response" in state and state["response"]:
        return "end"
    return "execute"


workflow = StateGraph(PlanExecuteState)
workflow.add_node("plan", plan_node)
workflow.add_node("execute", execute_node)
workflow.add_node("replan", replan_node)
workflow.add_edge(START, "plan")
workflow.add_edge("plan", "execute")
workflow.add_edge("execute", "replan")
workflow.add_conditional_edges(
    "replan",
    should_continue,
    {"end": END, "execute": "execute"},
)
app = workflow.compile()


async def run(task: str) -> str:
    result = await app.ainvoke({"input": task, "plan": [], "past_steps": []})
    return result.get("response", "No response generated.")


if __name__ == "__main__":
    task = "What is the capital of France?"
    response = asyncio.run(run(task))
    print(response)
