# Bi-encoders vs Cross-encoders

A bi-encoder (such as all-MiniLM-L6-v2) embeds the query and each document separately
into vectors; relevance is the cosine similarity of the two vectors. Because document
vectors are pre-computed and stored in a vector index, bi-encoders search millions of
documents in milliseconds, but they compress each text into one vector and miss fine
interactions between query and document words.

A cross-encoder (such as ms-marco-MiniLM-L-6-v2) reads the query and one document
together through the transformer and outputs a single relevance logit. It is far more
accurate but must run once per (query, document) pair, so it is too slow for a whole
corpus. The standard pattern is retrieve-then-rerank: the bi-encoder fetches the top 20
to 50 candidates and the cross-encoder reorders them. A logit above 0 roughly means
"relevant"; the threshold can be tuned on labelled examples.
