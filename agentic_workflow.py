# import os
# from dotenv import load_dotenv

# from crewai import Agent, Task, Crew, Process, LLM
# from crewai.tools import BaseTool

# from rag_pipeline import load_pipeline

# load_dotenv()

# # =========================================================
# # LOAD RAG PIPELINE ONLY
# # =========================================================

# print("\n🚀 Loading RAG pipeline inside agentic workflow...\n")

# rag = load_pipeline()

# qa_chain = rag["qa_chain"]

# print("\n✅ Agentic workflow ready!\n")

# # =========================================================
# # SAFE GROQ LLM
# # =========================================================

# def get_llm():

#     return LLM(
#         model="groq/llama-3.3-70b-versatile",
#         api_key=os.getenv("GROQ_API_KEY"),
#         temperature=0,
#         max_tokens=512
#     )

# # =========================================================
# # RAG TOOL
# # =========================================================

# class CustomerSupportRAGTool(BaseTool):

#     name: str = "customer_support_rag"

#     description: str = (
#         "Search enterprise customer support knowledge base"
#     )

#     def _run(self, query: str) -> str:

#         try:

#             result = qa_chain.invoke(
#                 {"question": query}
#             )

#             answer = result.get(
#                 "answer",
#                 "No answer found"
#             )

#             return answer

#         except Exception as e:

#             return f"RAG Error: {str(e)}"

#     async def _arun(self, query: str):

#         return self._run(query)

# # =========================================================
# # AGENTS
# # =========================================================

# query_agent = Agent(

#     role="Query Understanding Agent",

#     goal="Understand customer intent, category, and urgency",

#     backstory=(
#         "Expert NLP agent specialized in customer query analysis"
#     ),

#     llm=get_llm(),

#     verbose=False,

#     max_iter=1,

#     allow_delegation=False
# )

# rag_agent = Agent(

#     role="RAG Retrieval Agent",

#     goal="Retrieve correct answer from enterprise knowledge base",

#     backstory=(
#         "Enterprise retrieval expert trained on support tickets"
#     ),

#     tools=[CustomerSupportRAGTool()],

#     llm=get_llm(),

#     verbose=False,

#     max_iter=1,

#     allow_delegation=False
# )

# sentiment_agent = Agent(

#     role="Sentiment Analysis Agent",

#     goal="Detect customer emotion and urgency",

#     backstory=(
#         "Sentiment analysis specialist for customer interactions"
#     ),

#     llm=get_llm(),

#     verbose=False,

#     max_iter=1,

#     allow_delegation=False
# )

# escalation_agent = Agent(

#     role="Escalation Agent",

#     goal="Determine whether escalation is required",

#     backstory=(
#         "Senior escalation manager for critical customer issues"
#     ),

#     llm=get_llm(),

#     verbose=False,

#     max_iter=1,

#     allow_delegation=False
# )

# # =========================================================
# # TASKS
# # =========================================================

# task1 = Task(

#     description="""
# Analyze the customer query below.

# Customer Query:
# {query}

# Return:
# - Intent
# - Category
# - Urgency
# """,

#     expected_output=(
#         "Structured classification with intent, category, urgency"
#     ),

#     agent=query_agent
# )

# task2 = Task(

#     description="""
# Use the customer support knowledge base tool
# to answer the customer query below.

# Customer Query:
# {query}

# Rules:
# - Use retrieved knowledge only
# - Do not hallucinate
# - Be concise and precise
# """,

#     expected_output="Final support response",

#     agent=rag_agent
# )

# task3 = Task(

#     description="""
# Analyze sentiment of the customer query.

# Customer Query:
# {query}

# Return:
# - Positive
# - Neutral
# - Negative
# """,

#     expected_output="Sentiment classification",

#     agent=sentiment_agent
# )

# task4 = Task(

#     description="""
# Determine whether escalation is required.

# Customer Query:
# {query}

# Rules:
# Return ONLY:
# YES or NO

# Escalate if:
# - refund issue
# - cancellation issue
# - angry customer
# - unresolved complaint
# - payment failure
# """,

#     expected_output="YES or NO",

#     agent=escalation_agent,

#     context=[task2, task3]
# )

# # =========================================================
# # CREW
# # =========================================================

# crew = Crew(

#     agents=[
#         query_agent,
#         rag_agent,
#         sentiment_agent,
#         escalation_agent
#     ],

#     tasks=[
#         task1,
#         task2,
#         task3,
#         task4
#     ],

#     process=Process.sequential,

#     verbose=False,

#     max_rpm=10
# )

# # =========================================================
# # RUN PIPELINE
# # =========================================================

# def run_pipeline(query: str):

#     if not query.strip():

#         return {
#             "error": "Empty query"
#         }

#     try:

#         print("\n" + "=" * 80)
#         print("🚀 PROCESSING QUERY:", query)
#         print("=" * 80)

#         crew_result = crew.kickoff(

#             inputs={
#                 "query": query
#             }
#         )

#         rag_result = qa_chain.invoke(
#             {"question": query}
#         )

#         return {

#             "crew_output": str(crew_result),

#             "rag_answer": rag_result.get(
#                 "answer",
#                 "No answer generated"
#             )
#         }

#     except Exception as e:

#         return {
#             "error": str(e)
#         }

# # =========================================================
# # MAIN
# # =========================================================

# if __name__ == "__main__":

#     while True:

#         q = input("\nEnter query (or type 'exit'): ")

#         if q.lower() == "exit":
#             break

#         result = run_pipeline(q)

#         print("\n" + "=" * 80)
#         print("FINAL OUTPUT")
#         print("=" * 80)
#         print(result)
# =========================================================
# agentic_workflow.py (LangGraph Version)
# =========================================================

from typing import TypedDict

from langgraph.graph import StateGraph, END

from rag_pipeline import (
    qa_chain,
    debug_retrieval
)

# =========================================================
# STATE
# =========================================================

class GraphState(TypedDict):

    query: str

    answer: str

    escalation: str

# =========================================================
# RAG NODE
# =========================================================

def rag_node(state: GraphState):

    query = state["query"]

    print("\n🔍 RUNNING RAG RETRIEVAL...\n")

    # =====================================================
    # DEBUG RETRIEVAL
    # =====================================================

    debug_retrieval(query)

    # =====================================================
    # QA CHAIN
    # =====================================================

    result = qa_chain.invoke({
        "query": query
    })

    answer = result.get(
        "result",
        "NO ANSWER GENERATED"
    )

    return {

        "query": query,

        "answer": answer,

        "escalation": "PENDING"
    }

# =========================================================
# ESCALATION NODE
# =========================================================

def escalation_node(state: GraphState):

    query = state["query"]

    escalation_keywords = [

        "refund",

        "payment failed",

        "cancel",

        "angry",

        "complaint",

        "not working",

        "frustrated",

        "human agent",

        "escalate"
    ]

    escalation_required = any(
        keyword.lower() in query.lower()
        for keyword in escalation_keywords
    )

    escalation = (
        "YES"
        if escalation_required
        else "NO"
    )

    return {

        "query": state["query"],

        "answer": state["answer"],

        "escalation": escalation
    }

# =========================================================
# FINAL RESPONSE NODE
# =========================================================

def final_response_node(state: GraphState):

    final_answer = f"""

================================================================================
FINAL RESPONSE
================================================================================

{state['answer']}

------------------------------------------------------------
ESCALATION REQUIRED:
{state['escalation']}
------------------------------------------------------------

"""

    print(final_answer)

    return state

# =========================================================
# BUILD GRAPH
# =========================================================

workflow = StateGraph(GraphState)

# =========================================================
# ADD NODES
# =========================================================

workflow.add_node(
    "rag_search",
    rag_node
)

workflow.add_node(
    "escalation_check",
    escalation_node
)

workflow.add_node(
    "final_response",
    final_response_node
)

# =========================================================
# FLOW
# =========================================================

workflow.set_entry_point(
    "rag_search"
)

workflow.add_edge(
    "rag_search",
    "escalation_check"
)

workflow.add_edge(
    "escalation_check",
    "final_response"
)

workflow.add_edge(
    "final_response",
    END
)

# =========================================================
# COMPILE
# =========================================================

app = workflow.compile()

# =========================================================
# RUN PIPELINE
# =========================================================

def run_pipeline(query: str):

    if not query.strip():

        return {
            "error": "Empty query"
        }

    result = app.invoke({

        "query": query,

        "answer": "",

        "escalation": ""
    })

    return result

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print("\n🚀 LangGraph Agentic Workflow Ready\n")

    while True:

        q = input(
            "\nEnter query (or type 'exit'): "
        )

        if q.lower() == "exit":
            break

        result = run_pipeline(q)

        print("\n" + "=" * 80)
        print("PIPELINE COMPLETED")
        print("=" * 80)

        print(result)

        print("=" * 80)