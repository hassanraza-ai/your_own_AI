# 4 · Generation

Keep temperature, top-k, length and token streaming. Add top-p, multiplicative repetition penalty, additive presence and frequency penalties, deterministic optional generation seed and stop sequences. Validate bounds inside the worker. Use a stable distribution and always retain at least one candidate. Exclude unknown IDs. Handle greedy decoding and multicharacter tokens.

Apply identical controls to chat and completion. Stop strings must not be included in final answers. Distinguish model probabilities from filtered sampling probabilities. Retain the attention inspector and guard stored settings against schema changes.

## Acceptance

Test seeded reproducibility, top-p edges, penalties, greedy behavior, invalid controls, stop strings spanning tokens, legacy generation calls and streaming. Retain model export and import compatibility.
