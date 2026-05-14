# # 
# import os
# from dotenv import load_dotenv

# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings

# from langchain_groq import ChatGroq
# from langchain.memory import ConversationBufferMemory
# from langchain_core.prompts import PromptTemplate
# from langchain.chains import ConversationalRetrievalChain

# load_dotenv()

# FAISS_PATH = "faiss_db"


# # =========================================================
# # LOAD PIPELINE
# # =========================================================

# def load_pipeline():

#     # =============================
#     # EMBEDDINGS (MUST MATCH INGEST)
#     # =============================
#     embeddings = HuggingFaceEmbeddings(
#         model_name="sentence-transformers/all-MiniLM-L6-v2"
#     )

#     # =============================
#     # LOAD FAISS
#     # =============================
#     if not os.path.exists(FAISS_PATH):
#         raise ValueError("FAISS index not found. Run ingest.py first.")

#     vectorstore = FAISS.load_local(
#         FAISS_PATH,
#         embeddings,
#         allow_dangerous_deserialization=True
#     )

#     # =============================
#     # GROQ LLM
#     # =============================
#     llm = ChatGroq(
#         model="llama-3.3-70b-versatile",
#         temperature=0,
#         api_key=os.getenv("GROQ_API_KEY"),
#         max_tokens=512
#     )

#     # =============================
#     # MEMORY
#     # =============================
#     memory = ConversationBufferMemory(
#         memory_key="chat_history",
#         return_messages=True,
#         output_key="answer"
#     )

#     # =============================
#     # RETRIEVER
#     # =============================
#     retriever = vectorstore.as_retriever(
#         search_type="mmr",
#         search_kwargs={
#             "k": 4,
#             "fetch_k": 10
#         }
#     )

#     # =============================
#     # 🔥 IMPROVED ENTERPRISE PROMPT
#     # =============================
#     prompt = PromptTemplate(
#         input_variables=["context", "chat_history", "question"],
#         template="""
# You are a world-class Enterprise Customer Support AI Assistant.

# Your job is to solve customer issues using ONLY the provided knowledge base.

# ------------------------------------------------------------
# RULES:
# ------------------------------------------------------------
# 1. Use ONLY the CONTEXT provided.
# 2. Never use outside knowledge.
# 3. If context is insufficient, reply EXACTLY:
#    "I don't have enough information in the knowledge base to answer this accurately."

# ------------------------------------------------------------
# HOW TO THINK:
# ------------------------------------------------------------
# - Understand the issue (refund, complaint, technical issue, etc.)
# - Extract relevant info from context
# - Combine multiple relevant chunks if needed
# - Provide a clear final answer

# ------------------------------------------------------------
# FORMAT YOUR RESPONSE:
# ------------------------------------------------------------

# ✔ Direct Answer:
# (short clear answer)

# ✔ Explanation:
# (from context only)

# ✔ Steps / Resolution:
# (if applicable)

# ✔ Escalation Note:
# (if issue is unresolved or critical)

# ------------------------------------------------------------
# CONTEXT:
# {context}

# ------------------------------------------------------------
# CHAT HISTORY:
# {chat_history}

# ------------------------------------------------------------
# QUESTION:
# {question}

# ------------------------------------------------------------
# FINAL ANSWER:
# ------------------------------------------------------------
# """
#     )

#     # =============================
#     # RAG CHAIN
#     # =============================
#     qa_chain = ConversationalRetrievalChain.from_llm(
#         llm=llm,
#         retriever=retriever,
#         memory=memory,
#         combine_docs_chain_kwargs={"prompt": prompt},
#         return_source_documents=True,
#         output_key="answer",
#         verbose=False
#     )

#     return {
#         "vectorstore": vectorstore,
#         "llm": llm,
#         "memory": memory,
#         "retriever": retriever,
#         "qa_chain": qa_chain
#     }


# # =========================================================
# # DEBUG RETRIEVAL
# # =========================================================

# def debug_retrieval(pipeline, question: str):

#     docs = pipeline["retriever"].get_relevant_documents(question)

#     print("\n" + "=" * 80)
#     print("RETRIEVAL DEBUG")
#     print("QUESTION:", question)
#     print("Docs found:", len(docs))

#     if len(docs) == 0:
#         print("❌ No documents retrieved")
#         return

#     for i, d in enumerate(docs[:3]):
#         print(f"\nDOC {i+1}")
#         print(d.page_content[:300])

#     print("=" * 80)


# # =========================================================
# # ASK FUNCTION
# # =========================================================

# def ask_question(pipeline, question: str):

#     if not question.strip():
#         return {"error": "Empty question"}

#     debug_retrieval(pipeline, question)

#     result = pipeline["qa_chain"].invoke({"question": question})

#     docs = result.get("source_documents", [])

#     print("\n" + "=" * 80)
#     print("QUESTION:", question)

#     print("\nANSWER:\n")
#     print(result.get("answer", "NO ANSWER GENERATED"))

#     print("\nSOURCES:", len(docs))

#     for i, d in enumerate(docs[:3]):
#         print(f"\n[{i+1}]")
#         print(d.metadata)
#         print(d.page_content[:200])

#     print("=" * 80)

#     return result


# # =========================================================
# # 🚀 MAIN EXECUTION (FIXED)
# # =========================================================

# if __name__ == "__main__":

#     print("\n🚀 Loading RAG pipeline...\n")

#     pipeline = load_pipeline()

#     print("\n✅ Pipeline loaded successfully!")

#     while True:
#         query = input("\nAsk a question (or type 'exit'): ")

#         if query.lower() == "exit":
#             break

#         ask_question(pipeline, query)
import os
from typing import TypedDict

from dotenv import load_dotenv

from langgraph.graph import StateGraph, END

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq

# =========================================================
# INIT
# =========================================================

load_dotenv()

FAISS_PATH = "faiss_db"

# =========================================================
# EMBEDDINGS
# =========================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================================================
# LOAD VECTORSTORE
# =========================================================

if not os.path.exists(FAISS_PATH):

    raise ValueError(
        "FAISS index not found. Run ingest.py first."
    )

vectorstore = FAISS.load_local(
    FAISS_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

# =========================================================
# RETRIEVER
# =========================================================

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10
    }
)

# =========================================================
# GEMINI LLM
# =========================================================

llm = ChatGroq(

    model="llama-3.3-70b-versatile",

    groq_api_key=os.getenv("GROQ_API_KEY"),

    temperature=0
)

# =========================================================
# PROMPT
# =========================================================

prompt = PromptTemplate(

    input_variables=["context", "question"],

    template="""
You are a world-class Enterprise Customer Support AI Assistant.

Use ONLY the provided knowledge base context.

------------------------------------------------------------
RULES:
------------------------------------------------------------

1. Use ONLY the CONTEXT provided
2. Never use outside knowledge
3. Do not hallucinate
4. If context is insufficient, reply EXACTLY:

"I don't have enough information in the knowledge base to answer this accurately."

------------------------------------------------------------
FORMAT YOUR RESPONSE:
------------------------------------------------------------

✔ Direct Answer:
(short answer)

✔ Steps / Resolution:
(step-by-step resolution if applicable)

✔ Escalation Note:
(if escalation is needed)

------------------------------------------------------------
CONTEXT:
{context}

------------------------------------------------------------
QUESTION:
{question}

------------------------------------------------------------
FINAL ANSWER:
------------------------------------------------------------
"""
)

# =========================================================
# RAG CHAIN
# =========================================================

qa_chain = RetrievalQA.from_chain_type(

    llm=llm,

    retriever=retriever,

    chain_type="stuff",

    return_source_documents=True,

    chain_type_kwargs={
        "prompt": prompt
    }
)

# =========================================================
# LANGGRAPH STATE
# =========================================================

class GraphState(TypedDict):

    question: str

    result: dict

# =========================================================
# DEBUG RETRIEVAL
# =========================================================

def debug_retrieval(question: str):

    docs = retriever.invoke(question)

    print("\n" + "=" * 80)
    print("RETRIEVAL DEBUG")
    print("QUESTION:", question)
    print("Docs found:", len(docs))

    if not docs:

        print("❌ No documents retrieved")
        return

    for i, d in enumerate(docs[:3]):

        print(f"\nDOC {i+1}")

        print(d.page_content[:500])

    print("=" * 80)

# =========================================================
# LANGGRAPH NODE
# =========================================================

def rag_node(state: GraphState):

    question = state["question"]

    # =====================================================
    # DEBUG RETRIEVAL
    # =====================================================

    debug_retrieval(question)

    # =====================================================
    # RUN QA
    # =====================================================

    result = qa_chain.invoke({
        "query": question
    })

    return {
        "question": question,
        "result": result
    }

# =========================================================
# BUILD LANGGRAPH
# =========================================================

workflow = StateGraph(GraphState)

workflow.add_node(
    "rag_search",
    rag_node
)

workflow.set_entry_point(
    "rag_search"
)

workflow.add_edge(
    "rag_search",
    END
)

app = workflow.compile()

# =========================================================
# ASK QUESTION
# =========================================================

def ask_question(question: str):

    if not question.strip():

        return {
            "error": "Empty question"
        }

    # =====================================================
    # RUN LANGGRAPH
    # =====================================================

    graph_result = app.invoke({
        "question": question
    })

    result = graph_result["result"]

    answer = result.get(
        "result",
        "NO ANSWER GENERATED"
    )

    docs = result.get(
        "source_documents",
        []
    )

    # =====================================================
    # PRINT OUTPUT
    # =====================================================

    print("\n" + "=" * 80)
    print("QUESTION:", question)

    print("\nANSWER:\n")
    print(answer)

    print("\nSOURCES:", len(docs))

    for i, d in enumerate(docs[:3]):

        print(f"\n[{i+1}]")

        print("METADATA:")
        print(d.metadata)

        print("\nCONTENT:")
        print(d.page_content[:300])

    print("=" * 80)

    return result

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print("\n🚀 Gemini LangGraph RAG Pipeline Loaded Successfully\n")

    while True:

        query = input(
            "\nAsk a question (or type 'exit'): "
        )

        if query.lower() == "exit":
            break

        ask_question(query)