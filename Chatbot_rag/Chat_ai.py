from langchain.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)

from langchain_chroma import Chroma
from langchain_openai import (
    ChatOpenAI,
    OpenAIEmbeddings,
)

# -----------------------------
# LLM
# -----------------------------
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

# -----------------------------
# Embeddings
# -----------------------------
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# -----------------------------
# Persistent Vector Database
# -----------------------------
vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
)

# -----------------------------
# Retriever
# -----------------------------
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 20,
        "lambda_mult": 0.7,
    },
)

# -----------------------------
# History-Aware Prompt
# -----------------------------
contextualize_system_prompt = """
You are an assistant that rewrites follow-up questions.

Given the previous conversation and the latest user question:

• If the question depends on previous messages,
  rewrite it as a complete standalone question.

• If the question is already complete,
  return it unchanged.

Do NOT answer the question.

Return ONLY the rewritten question.
"""

contextualize_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# -----------------------------
# History Aware Retriever
# -----------------------------
history_aware_retriever = create_history_aware_retriever(
    llm=llm,
    retriever=retriever,
    prompt=contextualize_prompt,
)

# -----------------------------
# QA Prompt
# -----------------------------
qa_system_prompt = """
You are an intelligent AI assistant.

Use ONLY the provided context to answer.

Rules:
- If the answer exists in the context, answer clearly.
- If multiple documents contain relevant information,
  combine them into one answer.
- If the answer cannot be found, say:
  "I couldn't find that information in the knowledge base."
- Never fabricate information.
- Keep answers concise but complete.

Context:
{context}
"""

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# -----------------------------
# Document Chain
# -----------------------------
document_chain = create_stuff_documents_chain(
    llm,
    qa_prompt,
)

# -----------------------------
# Complete RAG Chain
# -----------------------------
rag_chain = create_retrieval_chain(
    history_aware_retriever,
    document_chain,
)

# -----------------------------
# Example
# -----------------------------
chat_history = []

response = rag_chain.invoke(
    {
        "input": "What is LangChain?",
        "chat_history": chat_history,
    }
)

print(response["answer"])