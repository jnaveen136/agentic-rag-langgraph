# Chunking Documents for Retrieval

Long documents are split into chunks before embedding, because an embedding of a whole
document blurs many topics into one vector and because the LLM context window is
limited. RecursiveCharacterTextSplitter tries to split on paragraph breaks first, then
sentences, then words, so chunks end at natural boundaries.

Chunk size trades precision for context: small chunks (200-500 characters) match
specific facts but lose surrounding context; large chunks (1,000+) keep context but
dilute the embedding. An overlap of 10-20% repeats the end of one chunk at the start of
the next so a fact that straddles a boundary is not lost. Storing the source file and
section as metadata lets the answer cite where each chunk came from.
