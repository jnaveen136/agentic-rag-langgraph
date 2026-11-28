# Query Translation Techniques

User questions are often short, vague or full of pronouns, which hurts retrieval. Query
translation rewrites them before searching.

Query rewriting asks an LLM to produce a standalone, keyword-rich version of the
question. Multi-query generates several paraphrases, retrieves for each and merges the
results (often with reciprocal rank fusion). HyDE (Hypothetical Document Embeddings)
asks the LLM to write a hypothetical answer and embeds that instead of the question,
because an answer looks more like the documents than a question does. Step-back
prompting first asks a more general question to retrieve background knowledge.
Decomposition splits a complex question into sub-questions answered one by one.
