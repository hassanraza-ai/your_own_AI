# Your Own AI

Train a small language model on your own writing in a browser. Watch it learn, inspect which tokens it predicts and take your model with you.

[Open studio](https://hassanraza-ai.github.io/your_own_AI/) · [Wiki](https://hassanraza-ai.github.io/your_own_AI/wiki.html) · [Roadmap](ROADMAP.md) · [Developer guide](DEVELOPMENT.md) · [Community gallery](GALLERY.md)

## First experiment

1. Choose **Start tutorial** for a guided color prediction experiment, or load a gallery model to skip training.
2. For your own experiment, paste text or drop a UTF-8 file (512 characters minimum, 8 MiB maximum). Select a preset, architecture and tokenizer. Start with Quick experiment and character tokens.
3. Train and compare the starting continuation with the best validation checkpoint. Try a prompt, inspect a layer or use the conversation playground. Small models often repeat or invent text.
4. Download a model JSON or save a named copy in the library. Save datasets separately. Models can memorize training data. Avoid sensitive material and keep backups.

## Continue learning

- **Resume latest** restores optimizer, weights and random state using the same text. Recovery is enabled by default on secure origins and uses one replaceable slot. Clear it on shared devices.
- **Fine-tune** starts a new optimizer on a loaded studio model. Its vocabulary and architecture stay fixed. New symbols require fresh training.
- **Start training** creates new weights. Try causal mean as a comparison with learned attention. Optional BPE merges frequent pairs. Context reaches 128 tokens, width 96 and depth four blocks. Lower batch size if memory is tight.

## Run locally

```sh
python3 -m http.server 8000 --directory docs
# Open http://localhost:8000
node --test tests/*.cjs
python3 scripts/standalone.py studio.html
```

The bundled TensorFlow.js 4.22.0 CPU path needs no account or network. The optional WebGPU path requests a versioned backend from jsDelivr and falls back to CPU. Hosted Pages includes the existing analytics controls. The standalone HTML excludes analytics. Install through a supporting browser after the offline-ready message, or open the standalone file directly.

Training and generation stay on the device. Storage can be cleared or shared within a browser origin. The JSON export includes learned weights, vocabulary, architecture and training metrics. See [LICENSE](LICENSE) for the project's terms.
