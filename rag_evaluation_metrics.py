# =========================================================
# ENTERPRISE RAG EVALUATION SYSTEM
# (UPDATED FOR LANGGRAPH + NEW PIPELINE)
# =========================================================

import time
import re
import numpy as np
import pandas as pd

from datasets import Dataset
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import (
    sentence_bleu,
    SmoothingFunction
)

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy

# =========================================================
# IMPORT MODIFIED PIPELINES
# =========================================================

from rag_pipeline import (
    qa_chain,
    embeddings,
    llm
)

from agentic_workflow import run_pipeline

# =========================================================
# GROUND TRUTH
# =========================================================

GROUND_TRUTH = [

    (
        "Q01",
        "Account Access",
        "How can I reset my password?",
        "Users can reset their password using the password reset option available on the login page."
    ),

    (
        "Q02",
        "Billing",
        "How do I request a refund?",
        "Refund requests can be submitted through the billing support portal or customer support."
    ),

    (
        "Q03",
        "Technical Support",
        "Why is my account locked?",
        "Accounts may become locked after multiple failed login attempts for security reasons."
    ),

    (
        "Q04",
        "Subscription",
        "How can I cancel my subscription?",
        "Subscriptions can be cancelled from the account settings or subscription management page."
    ),

    (
        "Q05",
        "Shipping",
        "How do I track my order?",
        "Customers can track orders using the tracking ID provided in the confirmation email."
    ),
]

# =========================================================
# ROUGE
# =========================================================

scorer = rouge_scorer.RougeScorer(
    ["rougeL"],
    use_stemmer=True
)

# =========================================================
# COSINE SIMILARITY
# =========================================================

def cosine(a, b):

    a = np.array(a)
    b = np.array(b)

    return float(
        np.dot(a, b)
        /
        (
            np.linalg.norm(a)
            * np.linalg.norm(b)
            + 1e-9
        )
    )

# =========================================================
# NORMALIZE
# =========================================================

def normalize(records):

    for r in records:

        r.setdefault("generated", "")
        r.setdefault("context", "")

        r.setdefault("bleu", 0.0)
        r.setdefault("rouge_l", 0.0)

        r.setdefault("faithfulness", 0.0)
        r.setdefault("answer_relevance", 0.0)

        r.setdefault("latency", 0.0)

    return records

# =========================================================
# TEXT METRICS
# =========================================================

def compute_text_metrics(records):

    for r in records:

        try:

            rouge = scorer.score(
                r["reference"],
                r["generated"]
            )

            r["rouge_l"] = round(
                rouge["rougeL"].fmeasure,
                4
            )

        except Exception:

            r["rouge_l"] = 0.0

        try:

           smooth = SmoothingFunction().method1

           r["bleu"] = round(sentence_bleu([r["reference"].split()],r["generated"].split(),smoothing_function=smooth),4)

        except Exception:

            r["bleu"] = 0.0

# =========================================================
# EMBEDDING RELEVANCE
# =========================================================

def compute_embedding_metrics(records):

    for r in records:

        try:

            q_emb = embeddings.embed_query(
                r["question"]
            )

            a_emb = embeddings.embed_query(
                r["generated"]
            )

            r["answer_relevance"] = round(
                cosine(q_emb, a_emb),
                4
            )

        except Exception:

            r["answer_relevance"] = 0.0

# =========================================================
# RAGAS
# =========================================================

def compute_ragas(records):

    try:

        dataset = Dataset.from_list([

            {
                "question": r["question"],
                "answer": r["generated"],
                "contexts": [r["context"]],
                "ground_truth": r["reference"]
            }

            for r in records
        ])

        ragas_result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy
            ]
        )

        df = ragas_result.to_pandas()

        for i, r in enumerate(records):

            r["faithfulness"] = round(
                float(df.loc[i, "faithfulness"]),
                4
            )

            r["answer_relevance"] = round(
                float(df.loc[i, "answer_relevancy"]),
                4
            )

    except Exception as e:

        print("\n⚠ RAGAS FAILED")
        print(e)

        # =============================================
        # FALLBACK EVALUATION
        # =============================================

        for r in records:

            try:

                response = llm.invoke(f"""
You are an evaluator.

QUESTION:
{r['question']}

CONTEXT:
{r['context'][:2000]}

ANSWER:
{r['generated']}

Evaluate how faithful the answer is to the context.

Return ONLY:
SCORE: X/10
""")

                text = response.content

                match = re.search(
                    r"SCORE:\s*(\d+)/10",
                    text
                )

                if match:

                    r["faithfulness"] = round(
                        int(match.group(1)) / 10,
                        4
                    )

                else:

                    r["faithfulness"] = 0.5

            except Exception:

                r["faithfulness"] = 0.5

# =========================================================
# BASELINE RAG
# =========================================================

def run_baseline_pipeline(question):

    result = qa_chain.invoke({
        "query": question
    })

    answer = result.get(
        "result",
        ""
    )

    docs = result.get(
        "source_documents",
        []
    )

    context = "\n\n".join([
        d.page_content
        for d in docs
    ])

    return {
        "answer": answer,
        "context": context
    }

# =========================================================
# AGENTIC RAG
# =========================================================

def run_agentic_pipeline(question):

    result = run_pipeline(question)

    if isinstance(result, str):

        answer = result
        context = ""

    elif isinstance(result, dict):

        answer = result.get(
            "answer",
            str(result)
        )

        context = result.get(
            "context",
            ""
        )

    else:

        answer = str(result)
        context = ""

    return {
        "answer": answer,
        "context": context
    }

# =========================================================
# AUTO RUNNER
# =========================================================

def run_pipeline_auto(
    records,
    name,
    mode="baseline"
):

    print("\n" + "=" * 80)
    print(f"🚀 RUNNING {name}")
    print("=" * 80)

    records = normalize(records)

    for r in records:

        print(f"\n➡ Processing: {r['question']}")

        start = time.time()

        try:

            # =========================================
            # BASELINE
            # =========================================

            if mode == "baseline":

                result = run_baseline_pipeline(
                    r["question"]
                )

            # =========================================
            # AGENTIC
            # =========================================

            else:

                result = run_agentic_pipeline(
                    r["question"]
                )

            r["generated"] = result["answer"]

            r["context"] = result["context"]

        except Exception as e:

            print("❌ ERROR:", e)

            r["generated"] = ""
            r["context"] = ""

        r["latency"] = round(
            time.time() - start,
            2
        )

    # =====================================================
    # METRICS
    # =====================================================

    compute_text_metrics(records)

    compute_embedding_metrics(records)

    compute_ragas(records)

    print(f"\n✅ COMPLETED {name}")

    return records

# =========================================================
# PREPARE DATA
# =========================================================

baseline_input = [

    {
        "id": qid,
        "category": category,
        "question": question,
        "reference": reference
    }

    for qid, category, question, reference
    in GROUND_TRUTH
]

agentic_input = [

    {
        "id": qid,
        "category": category,
        "question": question,
        "reference": reference
    }

    for qid, category, question, reference
    in GROUND_TRUTH
]

# =========================================================
# RUN EVALUATION
# =========================================================

baseline_records = run_pipeline_auto(
    baseline_input,
    "BASELINE RAG",
    mode="baseline"
)

agentic_records = run_pipeline_auto(
    agentic_input,
    "AGENTIC RAG",
    mode="agentic"
)

# =========================================================
# COMPARISON TABLE
# =========================================================

comparison_df = pd.DataFrame([

    {
        "ID": b["id"],

        "Category": b["category"],

        "Baseline BLEU": b["bleu"],
        "Agentic BLEU": a["bleu"],

        "Baseline ROUGE-L": b["rouge_l"],
        "Agentic ROUGE-L": a["rouge_l"],

        "Baseline Faithfulness": b["faithfulness"],
        "Agentic Faithfulness": a["faithfulness"],

        "Baseline Relevance": b["answer_relevance"],
        "Agentic Relevance": a["answer_relevance"],

        "Baseline Latency": b["latency"],
        "Agentic Latency": a["latency"],
    }

    for b, a in zip(
        baseline_records,
        agentic_records
    )
])

# =========================================================
# PRINT RESULTS
# =========================================================

print("\n" + "=" * 80)
print("BASELINE vs AGENTIC COMPARISON")
print("=" * 80)

print(
    comparison_df.to_string(index=False)
)

# =========================================================
# AGGREGATE METRICS
# =========================================================

aggregate_df = pd.DataFrame({

    "Metric": [

        "BLEU",
        "ROUGE-L",
        "Faithfulness",
        "Relevance",
        "Latency"
    ],

    "Baseline Mean": [

        round(comparison_df["Baseline BLEU"].mean(), 4),

        round(comparison_df["Baseline ROUGE-L"].mean(), 4),

        round(comparison_df["Baseline Faithfulness"].mean(), 4),

        round(comparison_df["Baseline Relevance"].mean(), 4),

        round(comparison_df["Baseline Latency"].mean(), 4),
    ],

    "Agentic Mean": [

        round(comparison_df["Agentic BLEU"].mean(), 4),

        round(comparison_df["Agentic ROUGE-L"].mean(), 4),

        round(comparison_df["Agentic Faithfulness"].mean(), 4),

        round(comparison_df["Agentic Relevance"].mean(), 4),

        round(comparison_df["Agentic Latency"].mean(), 4),
    ]
})

# =========================================================
# PRINT AGGREGATE
# =========================================================

print("\n" + "=" * 80)
print("AGGREGATE METRICS")
print("=" * 80)

print(
    aggregate_df.to_string(index=False)
)

print("\n" + "=" * 80)
print("✅ EVALUATION COMPLETE")
print("=" * 80)