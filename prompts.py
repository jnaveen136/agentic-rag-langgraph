from langchain_core.prompts import ChatPromptTemplate

# Query Translation: rewrite the raw question into a retrieval-optimized query.
QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite user questions to maximize vector-retrieval quality: "
            "resolve pronouns, add key terms, make it standalone. "
            "Return ONLY the improved query, no preamble or quotes.",
        ),
        ("human", "Original question:\n{question}\n\nImproved retrieval query:"),
    ]
)

GENERATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise RAG assistant. Answer ONLY using the provided "
            "context. If the context is insufficient, say so plainly rather "
            "than inventing facts. Cite sources inline when useful.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
    ]
)

# Used when the judge said the previous answer was NOT grounded. Re-running the
# plain prompt at temperature 0 would just reproduce the same answer, so the
# retry tells the model what was wrong and shows it the rejected answer.
RETRY_GENERATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise RAG assistant. Your previous answer was rejected "
            "because it contained claims that are not supported by the context. "
            "Write a corrected answer using ONLY facts stated in the context; "
            "remove anything you cannot point to in it. If the context is "
            "insufficient, say so plainly. Cite sources inline when useful.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}\n\n"
            "Rejected previous answer (not supported by the context):\n{previous}\n\n"
            "Corrected answer:",
        ),
    ]
)

HALLUCINATION_PROMPT =ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Is the answer fully grounded in the documents? "
            "Reply with a single word: 'yes' or 'no'.",
        ),
        ("human", "Documents:\n{documents}\n\nAnswer:\n{generation}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Does the answer actually address the question? "
            "Reply with a single word: 'yes' or 'no'.",
        ),
        ("human", "Question: {question}\n\nAnswer: {generation}"),
    ]
)
