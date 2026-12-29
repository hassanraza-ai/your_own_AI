# 4 · Retrieval and question answering

Introduce a local document workspace separate from generative training. Accept multiple named sources and pasted text. Chunk by passage, index lexical terms and rank matches with length-aware relevance. Return source names, locations and excerpts. Handle empty or unsupported queries by declining to guess. Allow clearing the index and keep documents out of automatic run history.

Use a dedicated extractive question-answering model to rank candidate sentences within relevant passages. Include original examples and tests for factual lookup, source attribution and unrelated questions. Add retrieval-augmented generation using the active decoder and a context-bounded prompt containing retrieved evidence. Distinguish exact extracts from generated text and show the underlying evidence. Keep the extractive path usable on CPU with no decoder loaded. Render all user data as text.
