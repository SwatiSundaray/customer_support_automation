# from fastapi import FastAPI, Request
# from fastapi.concurrency import run_in_threadpool

# from agentic_workflow import run_pipeline

# app = FastAPI()


# # =========================================================
# # ROOT ENDPOINT
# # =========================================================

# @app.get("/")
# async def home():

#     return {
#         "message": "FastAPI running successfully"
#     }


# # =========================================================
# # RUN AGENTIC PIPELINE
# # =========================================================

# @app.post("/run")
# async def run_agentic(request: Request):

#     try:

#         data = await request.json()

#         user_input = data.get("query", "")

#         if not user_input.strip():

#             return {
#                 "error": "Empty query"
#             }

#         # 🔥 prevents FastAPI blocking/hanging
#         result = await run_in_threadpool(
#             run_pipeline,
#             user_input
#         )

#         return {
#             "response": result
#         }

#     except Exception as e:

#         return {
#             "error": str(e)
#         }
# from fastapi import FastAPI

# app = FastAPI()

# @app.get("/")
# async def home():
#     return {"message": "working"}
import asyncio

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agentic_workflow import run_pipeline

# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI(
    title="Enterprise RAG API",
    version="1.0.0"
)

# =========================================================
# REQUEST SCHEMA
# =========================================================

class QueryRequest(BaseModel):
    query: str

# =========================================================
# RESPONSE SCHEMA
# =========================================================

class QueryResponse(BaseModel):
    success: bool
    query: str
    answer: str
    retrieved_context: list

# =========================================================
# ROOT ENDPOINT
# =========================================================

@app.get("/")
async def home():

    return {
        "message": "Enterprise RAG API Running"
    }

# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy"
    }

# =========================================================
# QUERY ENDPOINT
# =========================================================

@app.post(
    "/query",
    response_model=QueryResponse
)
async def query(request: QueryRequest):

    # =====================================================
    # VALIDATION
    # =====================================================

    if not request.query.strip():

        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty"
        )

    try:

        # =================================================
        # RUN PIPELINE IN THREAD
        # =================================================

        result = await asyncio.to_thread(
            run_pipeline,
            request.query
        )

        # =================================================
        # HANDLE OUTPUT
        # =================================================

        answer = result.get(
            "answer",
            "No answer generated."
        )

        retrieved_docs = result.get(
            "retrieved_docs",
            []
        )

        return QueryResponse(
            success=True,
            query=request.query,
            answer=answer,
            retrieved_context=retrieved_docs
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )