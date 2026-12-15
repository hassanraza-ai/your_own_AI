# Your Own AI

Train a small, decoder-only transformer from scratch on your own writing. The studio runs entirely in your browser. It accepts pasted text or a UTF-8 text file, evaluates the model during training, and exports a complete inference checkpoint.

[Open the studio](https://hassanraza-ai.github.io/your_own_AI/) · [Read the studio wiki](https://hassanraza-ai.github.io/your_own_AI/wiki.html)

## Start the studio

From this repository, run `python3 -m http.server 8000 --directory docs` and open <http://localhost:8000>. You can also create an offline copy with `python3 scripts/standalone.py studio.html` and open that HTML file directly. TensorFlow.js 4.22.0 ships with the project. Training uses a CPU web worker and requires no account, GPU, API key, or model download.

For GitHub Pages, set **Settings → Pages → Deploy from a branch → main → /docs → Save**.

## Train, export, and reuse

1. Choose a UTF-8 text file, paste text, or select **Use sample**. The minimum is 512 Unicode characters, the size limit is 2 MiB, and the training vocabulary supports 2,048 distinct characters. Use representative, consistently formatted text.
2. Choose a template (Balanced, Quick experiment, or Longer context), optionally customize its optimization and architecture settings, and select **Start training**. The monitor shows average training loss over each ten updates and loss on fixed validation windows. You can cancel a run and keep an earlier completed model.
3. Enter a prompt and select **Generate** to extend it. Set temperature, top-k, and the number of new characters before each generation. Temperature zero gives deterministic output.
4. Select **Download model** before closing the tab. **Import model** restores the model in another session. The JSON contains the architecture, ordered character vocabulary, all learned weights, and training metrics. Training starts from fresh weights each time.

## What gets trained

The Balanced template uses learned character and position embeddings, two pre-normalized residual decoder blocks, two masked attention heads per block, a 32-dimensional hidden state, a 64-unit ReLU feed-forward layer, and a 24-character context. It learns next-character cross-entropy with Adam (learning rate 0.003), batches of four random windows, and a fixed training seed.

Line endings are normalized before a contiguous train/validation split (90/10 by default). Only the training partition contributes vocabulary entries and gradients. Unseen validation or prompt characters map to a reserved unknown ID. Every ten updates and at the final step the studio evaluates eight evenly spaced held-out windows and retains the trained checkpoint with the lowest validation loss. Short validation partitions can have overlapping windows. The loss is in natural-log units per character.

This is a compact text-completion model. A repetitive corpus may be memorized quickly. Complex prose usually requires much more data, compute, and context for coherent output. Held-out loss helps compare checkpoints from the same run. Inspect generated samples for your intended use.

## Verification

Run `node --test tests/model.cjs` for checks of held-out token handling, causal masking, checkpoint compatibility, and corrupt weight rejection.
