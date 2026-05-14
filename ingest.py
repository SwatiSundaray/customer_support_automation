# # from langchain_community.document_loaders import CSVLoader
# # from langchain_community.vectorstores import FAISS
# # from langchain_community.embeddings import HuggingFaceEmbeddings

# # from langchain.text_splitter import RecursiveCharacterTextSplitter

# # from collections import Counter
# # import warnings
# # import os

# # warnings.filterwarnings("ignore")


# # # =========================================================
# # # PATHS
# # # =========================================================

# # CSV_PATH = r"C:/Users/DELL/OneDrive/Documents/Capstone_2_Enterprise/data/customer_tickets.csv"
# # FAISS_PATH = r"C:/Users/DELL/OneDrive/Documents/Capstone_2_Enterprise/faiss_db"


# # # =========================================================
# # # INGESTION PIPELINE (FIXED)
# # # =========================================================

# # def build_customer_support_ingestion_pipeline():

# #     print("\n🚀 Starting ingestion pipeline...\n")

# #     # =====================================================
# #     # LOAD CSV
# #     # =====================================================

# #     loader = CSVLoader(file_path=CSV_PATH, encoding="utf-8")
# #     documents = loader.load()

# #     print(f"Loaded {len(documents)} raw documents.\n")

# #     if len(documents) == 0:
# #         raise ValueError("CSV is empty or not loaded properly")


# #     # =====================================================
# #     # PROCESS DOCUMENTS
# #     # =====================================================

# #     cleaned_docs = []

# #     for idx, doc in enumerate(documents):

# #         content = doc.page_content
# #         if not content:
# #             continue

# #         parsed = {}

# #         for line in content.split("\n"):
# #             if ": " in line:
# #                 k, v = line.split(": ", 1)
# #                 parsed[k.strip().lower()] = v.strip()

# #         instruction = parsed.get("instruction", "")
# #         response = parsed.get("response", "")
# #         category = parsed.get("category", "unknown")
# #         intent = parsed.get("intent", "unknown")

# #         if not instruction or not response:
# #             continue

# #         text = f"""
# # Customer Query:
# # {instruction}

# # Support Response:
# # {response}
# # """.strip()

# #         doc.page_content = text
# #         doc.metadata = {
# #             "doc_id": f"CUST_{idx:06d}",
# #             "category": category,
# #             "intent": intent,
# #             "source": CSV_PATH
# #         }

# #         cleaned_docs.append(doc)


# #     print(f"Valid documents: {len(cleaned_docs)}\n")

# #     # =====================================================
# #     # 🔥 SPLITTING (IMPORTANT FIX)
# #     # =====================================================

# #     splitter = RecursiveCharacterTextSplitter(
# #         chunk_size=500,
# #         chunk_overlap=100,
# #         separators=["\n\n", "\n", ".", " ", ""]
# #     )

# #     split_docs = splitter.split_documents(cleaned_docs)

# #     print(f"Total chunks after splitting: {len(split_docs)}\n")


# #     # =====================================================
# #     # CATEGORY STATS
# #     # =====================================================

# #     category_counts = Counter(d.metadata["category"] for d in split_docs)

# #     print("Top categories:\n")
# #     for k, v in category_counts.most_common(10):
# #         print(f"{k:<25} {v}")


# #     # =====================================================
# #     # EMBEDDINGS
# #     # =====================================================

# #     print("\nLoading embedding model...\n")

# #     embeddings = HuggingFaceEmbeddings(
# #         model_name="sentence-transformers/all-MiniLM-L6-v2"
# #     )


# #     # =====================================================
# #     # FAISS INDEX
# #     # =====================================================

# #     print("\nBuilding / Loading FAISS index...\n")

# #     if os.path.exists(FAISS_PATH):

# #         faiss_store = FAISS.load_local(
# #             FAISS_PATH,
# #             embeddings,
# #             allow_dangerous_deserialization=True
# #         )

# #         print("Loaded existing FAISS index.")

# #     else:

# #         faiss_store = FAISS.from_documents(split_docs, embeddings)
# #         faiss_store.save_local(FAISS_PATH)

# #         print("Created and saved new FAISS index.")


# #     print("\n✅ Pipeline completed successfully.\n")


# #     return {
# #         "documents": split_docs,
# #         "vector_store": faiss_store,
# #         "embeddings": embeddings
# #     }


# # # =========================================================
# # # TEST RUN
# # # =========================================================

# # if __name__ == "__main__":

# #     pipeline = build_customer_support_ingestion_pipeline()

# #     print("\n" + "=" * 80)
# #     print("INGESTION SUMMARY")
# #     print("Total Chunks:", len(pipeline["documents"]))
# #     print("FAISS Ready:", pipeline["vector_store"] is not None)
# #     print("=" * 80)
# from langchain_community.document_loaders import CSVLoader
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings

# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from collections import Counter
# import warnings
# import os

# warnings.filterwarnings("ignore")


# # =========================================================
# # PATHS
# # =========================================================

# CSV_PATH = r"C:/Users/DELL/OneDrive/Documents/Capstone_2_Enterprise/data/customer_tickets.csv"
# FAISS_PATH = r"C:/Users/DELL/OneDrive/Documents/Capstone_2_Enterprise/faiss_db"

# # 🔥 Toggle this when you want full rebuild
# REBUILD_INDEX = False


# # =========================================================
# # EMBEDDINGS (cached factory)
# # =========================================================

# def get_embeddings():
#     return HuggingFaceEmbeddings(
#         model_name="sentence-transformers/all-MiniLM-L6-v2"
#     )


# # =========================================================
# # INGESTION PIPELINE
# # =========================================================

# def build_customer_support_ingestion_pipeline():

#     print("\n🚀 Starting ingestion pipeline...\n")

#     # =====================================================
#     # LOAD CSV
#     # =====================================================

#     try:
#         loader = CSVLoader(file_path=CSV_PATH, encoding="utf-8")
#         documents = loader.load()
#     except Exception as e:
#         raise RuntimeError(f"❌ CSV loading failed: {str(e)}")

#     print(f"Loaded {len(documents)} raw documents.\n")

#     if not documents:
#         raise ValueError("❌ CSV is empty or not loaded properly")


#     # =====================================================
#     # PROCESS DOCUMENTS
#     # =====================================================

#     cleaned_docs = []

#     for idx, doc in enumerate(documents):

#         metadata = doc.metadata or {}

#         instruction = metadata.get("instruction", "")
#         response = metadata.get("response", "")
#         category = metadata.get("category", "unknown")
#         intent = metadata.get("intent", "unknown")

#         if not instruction or not response:
#             continue

#         text = f"""Customer Query:
# {instruction}

# Support Response:
# {response}
# """.strip()

#         doc.page_content = text
#         doc.metadata = {
#             "doc_id": f"CUST_{idx:06d}",
#             "category": category,
#             "intent": intent,
#             "source": CSV_PATH
#         }

#         cleaned_docs.append(doc)

#     print(f"Valid documents after cleaning: {len(cleaned_docs)}\n")


#     # =====================================================
#     # CATEGORY STATS (debug insight)
#     # =====================================================

#     category_counts = Counter(d.metadata["category"] for d in cleaned_docs)

#     print("Top categories:\n")
#     for k, v in category_counts.most_common(10):
#         print(f"{k:<25} {v}")


#     # =====================================================
#     # OPTIONAL SPLITTING (minimal / safe for tickets)
#     # =====================================================

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=800,
#         chunk_overlap=0,
#         separators=["\n\n", "\n", ".", " "]
#     )

#     split_docs = splitter.split_documents(cleaned_docs)

#     print(f"\nTotal chunks after splitting: {len(split_docs)}\n")


#     # =====================================================
#     # EMBEDDINGS
#     # =====================================================

#     print("Loading embedding model...\n")
#     embeddings = get_embeddings()


#     # =====================================================
#     # FAISS INDEX (FIXED LOGIC)
#     # =====================================================

#     print("Building / Updating FAISS index...\n")

#     if os.path.exists(FAISS_PATH) and not REBUILD_INDEX:

#         faiss_store = FAISS.load_local(
#             FAISS_PATH,
#             embeddings,
#             allow_dangerous_deserialization=True
#         )

#         # 🔥 IMPORTANT FIX: update index instead of ignoring new data
#         faiss_store.add_documents(split_docs)

#         print("Updated existing FAISS index with new documents.")

#     else:

#         faiss_store = FAISS.from_documents(split_docs, embeddings)
#         print("Created new FAISS index.")

#     faiss_store.save_local(FAISS_PATH)


#     print("\n✅ Pipeline completed successfully.\n")


#     return {
#         "documents": split_docs,
#         "vector_store": faiss_store,
#         "embeddings": embeddings
#     }


# # =========================================================
# # TEST RUN
# # =========================================================

# if __name__ == "__main__":

#     pipeline = build_customer_support_ingestion_pipeline()

#     print("\n" + "=" * 80)
#     print("INGESTION SUMMARY")
#     print("Total Chunks:", len(pipeline["documents"]))
#     print("FAISS Ready:", pipeline["vector_store"] is not None)
#     print("=" * 80)

from langchain_community.document_loaders import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from collections import Counter
import os
import warnings

warnings.filterwarnings("ignore")

# =========================================================
# PATHS
# =========================================================

CSV_PATH = "data/customer_tickets.csv"
FAISS_PATH = "faiss_db"

# =========================================================
# CONFIG
# =========================================================

BUILD_NEW_INDEX = False   # 🔥 set True only when rebuilding index

# =========================================================
# EMBEDDINGS (MUST MATCH RAG PIPELINE)
# =========================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================================================
# INGESTION PIPELINE
# =========================================================

def build_customer_support_ingestion_pipeline():

    print("\n🚀 Starting ingestion pipeline...\n")

    # =========================
    # LOAD CSV
    # =========================
    loader = CSVLoader(file_path=CSV_PATH, encoding="utf-8")
    documents = loader.load()

    print(f"Loaded {len(documents)} raw documents.\n")

    if not documents:
        raise ValueError("CSV is empty or not loaded properly")

    # =========================
    # CLEAN + PARSE
    # =========================
    cleaned_docs = []
    seen_instructions = set()

    for idx, doc in enumerate(documents):

        content = doc.page_content
        if not content:
            continue

        parsed = {}

        for line in content.split("\n"):
            if ": " in line:
                k, v = line.split(": ", 1)
                parsed[k.strip().lower()] = v.strip()

        instruction = parsed.get("instruction", "")
        response = parsed.get("response", "")
        category = parsed.get("category", "unknown")
        intent = parsed.get("intent", "unknown")

        # skip invalid
        if not instruction or not response:
            continue

        # 🔥 deduplication
        if instruction in seen_instructions:
            continue
        seen_instructions.add(instruction)

        text = f"""
Customer Query:
{instruction}

Support Response:
{response}
""".strip()

        doc.page_content = text
        doc.metadata = {
            "doc_id": f"CUST_{idx:06d}",
            "category": category,
            "intent": intent,
            "source": CSV_PATH,
            "type": "customer_support_ticket",
            "has_response": True,
            "length": len(text)
        }

        cleaned_docs.append(doc)

    print(f"Valid documents after cleaning: {len(cleaned_docs)}\n")

    # =========================
    # SPLITTING
    # =========================
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    split_docs = splitter.split_documents(cleaned_docs)

    print(f"Total chunks after splitting: {len(split_docs)}\n")

    # =========================
    # CATEGORY STATS
    # =========================
    category_counts = Counter(d.metadata.get("category", "unknown") for d in split_docs)

    print("Top categories:\n")
    for k, v in category_counts.most_common(10):
        print(f"{k:<25} {v}")

    # =========================
    # FAISS INDEX
    # =========================
    print("\nBuilding FAISS index...\n")

    if BUILD_NEW_INDEX or not os.path.exists(FAISS_PATH):

        faiss_store = FAISS.from_documents(split_docs, embeddings)
        faiss_store.save_local(FAISS_PATH)

        print("Created and saved new FAISS index.")

    else:

        faiss_store = FAISS.load_local(
            FAISS_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

        print("Loaded existing FAISS index.")

    print("\n✅ Ingestion pipeline completed successfully.\n")

    return {
        "documents": split_docs,
        "vector_store": faiss_store,
        "embeddings": embeddings
    }

# =========================================================
# TEST RUN
# =========================================================

if __name__ == "__main__":

    pipeline = build_customer_support_ingestion_pipeline()

    print("\n" + "=" * 80)
    print("INGESTION SUMMARY")
    print("Total Chunks:", len(pipeline["documents"]))
    print("FAISS Ready:", pipeline["vector_store"] is not None)
    print("=" * 80)
