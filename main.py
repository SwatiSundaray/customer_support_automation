# import streamlit as st
# import requests

# st.set_page_config(
#     page_title="Enterprise Customer Support AI",
#     layout="centered"
# )

# st.title("Enterprise Customer Support Agentic RAG System")

# if "chat_history" not in st.session_state:
#     st.session_state.chat_history = []

# user_input = st.text_input(
#     "Type your query..."
# )

# if st.button("Send"):

#     if user_input.strip():

#         try:

#             response = requests.post(
#                 "http://127.0.0.1:8000/query",
#                 json={
#                     "query": user_input
#                 }
#             )

#             result = response.json()

#             bot_message = f"""
# RAG Answer:
# {result.get("rag_answer")}

# --------------------------------------------------

# Crew Output:
# {result.get("crew_output")}
# """

#             st.session_state.chat_history.append(
#                 ("user", user_input)
#             )

#             st.session_state.chat_history.append(
#                 ("bot", bot_message)
#             )

#         except Exception as e:

#             st.error(f"Connection Error: {e}")

# for role, message in st.session_state.chat_history:

#     if role == "user":

#         st.markdown(
#             f"""
# <div style="
# text-align:right;
# background-color:#DCF8C6;
# padding:10px;
# border-radius:12px;
# margin:8px;
# color:black;
# ">

# <b>You</b><br><br>

# {message}

# </div>
# """,
#             unsafe_allow_html=True
#         )

#     else:

#         st.markdown(
#             f"""
# <div style="
# text-align:left;
# background-color:#F1F0F0;
# padding:10px;
# border-radius:12px;
# margin:8px;
# color:black;
# ">

# <b>Enterprise Support AI</b><br><br>

# {message}

# </div>
# """,
#             unsafe_allow_html=True
#         )
import streamlit as st
import requests

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Enterprise RAG Support AI",
    layout="centered"
)

st.title("🤖 Enterprise Customer Support AI")

API_URL = "http://127.0.0.1:8000/query"

# =========================================================
# SESSION STATE
# =========================================================

if "chat_history" not in st.session_state:

    st.session_state.chat_history = []

# =========================================================
# API CALL
# =========================================================

def call_api(query: str):

    try:

        response = requests.post(
            API_URL,
            json={
                "query": query
            },
            timeout=120
        )

        if response.status_code != 200:

            return {
                "answer": f"❌ API Error: {response.text}",
                "context": []
            }

        data = response.json()

        return {
            "answer": data.get(
                "answer",
                "No answer returned"
            ),
            "context": data.get(
                "retrieved_context",
                []
            )
        }

    except Exception as e:

        return {
            "answer": f"❌ Connection Error: {str(e)}",
            "context": []
        }

# =========================================================
# USER INPUT
# =========================================================

user_input = st.chat_input(
    "Type your message..."
)

# =========================================================
# SEND MESSAGE
# =========================================================

if user_input:

    # =====================================================
    # STORE USER MESSAGE
    # =====================================================

    st.session_state.chat_history.append({
        "role": "user",
        "message": user_input
    })

    # =====================================================
    # CALL API
    # =====================================================

    with st.spinner("Thinking... 🤔"):

        result = call_api(user_input)

    # =====================================================
    # STORE BOT RESPONSE
    # =====================================================

    st.session_state.chat_history.append({
        "role": "assistant",
        "message": result["answer"],
        "context": result["context"]
    })

# =========================================================
# CHAT RENDERING
# =========================================================

for chat in st.session_state.chat_history:

    # =====================================================
    # USER CHAT
    # =====================================================

    if chat["role"] == "user":

        with st.chat_message("user"):

            st.markdown(chat["message"])

    # =====================================================
    # ASSISTANT CHAT
    # =====================================================

    else:

        with st.chat_message("assistant"):

            st.markdown(chat["message"])

            # =================================================
            # SHOW RETRIEVED CONTEXT
            # =================================================

            if chat.get("context"):

                with st.expander("📚 Retrieved Context"):

                    for i, ctx in enumerate(chat["context"]):

                        st.markdown(f"### Chunk {i+1}")

                        st.write(ctx)

                        st.divider()