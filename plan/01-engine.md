# 1 · Training and recovery

## A. Recoverable runs
Separate the best inference checkpoint from the latest training state. Save weights, Adam slots, step, random state, configuration and data identity periodically and at completion. A resume operation must reject mismatched data. Keep raw text separate and request it again unless explicitly saved. Continuing on a new dataset is a distinct fine-tune operation with fresh optimizer state. Keep old character JSON readable.

## B. Capacity and performance
Raise the 2 MiB input limit and support longer windows, wider embeddings and deeper models. Check split lengths after encoding and bound memory-heavy combinations. Fit deterministic byte-pair merges on the training split only. Store the ordered merges with the vocabulary and reuse them at inference. Preserve an unknown token for unseen input.

Offer explicit WebGPU selection, disclose any optional dependency request, display the actual backend and recover on CPU if initialization or execution fails. Keep offline CPU support. Do not promise faster results for tiny workloads.

## Exit checks
Compare interrupted and uninterrupted seeded CPU runs. Test an invalid checkpoint, a different corpus, held-out characters, Unicode merges and a subword export round trip. Record hardware-specific limitations.
