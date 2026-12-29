# Your Own AI Studio 3.0

Train a small language model on your own writing in a browser. Watch it learn, inspect which tokens it predicts and take your model with you.

[Open studio](https://hassanraza-ai.github.io/your_own_AI/) · [Wiki](https://hassanraza-ai.github.io/your_own_AI/wiki.html) · [Studio 3.0 plan](studio-3/README.md) · [Verification](studio-3/verification.md) · [Developer guide](DEVELOPMENT.md) · [Community gallery](GALLERY.md)

## First experiment

1. Choose **Use sample** → **Start training**. Wait for **Model ready**, then select **Generate** under **Try your model**. With the supplied settings the expected sentence is “The night train stops at the river.” The studio fills in “The night train ” and the model predicts the rest.
2. For your own experiment, paste text or drop a UTF-8 file (512 characters minimum, 8 MiB maximum). Select a preset, architecture and tokenizer. Start with Quick experiment and character tokens.
3. Train and compare the starting continuation with the best validation checkpoint. Try a prompt, inspect a layer or use the conversation playground. Small models often repeat or invent text.
4. Download a model JSON or save a named copy in the library. Save datasets separately. Models can memorize training data. Avoid sensitive material and keep backups.

The demo repeats two lines 24 times. Training and validation both see the same pattern, so a successful run demonstrates memorization. **Samples and cleanup → Original river story · harder** preserves the earlier 882-character example. Its varied prose can produce broken words and loops. Try a longer corpus with repeated, consistent patterns for your own experiments. The model begins with random weights and has no pretrained language knowledge.

The color tutorial and gallery remain available for a guided run or a ready-made model. To exercise the full CPU demo in the test suite, run `YOAI_SAMPLE=1 node --test tests/workspace.cjs` on a POSIX shell.

## Try the trained examples

Open [Library → Trained examples](https://hassanraza-ai.github.io/your_own_AI/#library) and choose **Load & run**. The studio includes three small task-specific models. Try `82=` for even or odd, `cat=` for Spanish flashcards and `Japan=` for capitals. These examples are available independently of browser storage. Select **Load training text** to see their data. See [checks and training recipes](GALLERY.md#task-models-in-the-library).

## Continue learning

- **Resume latest** restores optimizer, weights and random state using the same text. Recovery is enabled by default on secure origins and uses one replaceable slot. Clear it on shared devices.
- **Fine-tune** starts a new optimizer on a loaded studio model. Its vocabulary and architecture stay fixed. New symbols require fresh training.
- **Start training** creates new weights. Try causal mean as a comparison with learned attention. Optional BPE merges frequent pairs. Context reaches 128 tokens, width 96 and depth four blocks. Lower batch size if memory is tight.

## Explore Studio 3.0

Choose **Advanced** to open the builder and saved presets. Try one change at a time. **Benchmark** runs five disposable updates with the selected configuration. The preview estimates parameters and memory before training. Actual training measurements appear in **Live monitor**.

- Select Adam, AdamW, SGD or RMSProp, a rate schedule, gradient accumulation, clipping and early stopping. Adjust dropout, feed-forward expansion, position encoding, activation, normalization and weight sharing. Use Eco or Custom for additional idle time between updates.
- Pause to save a recovery checkpoint, or choose **Finish now** to keep the best evaluated model. Cancel discards the active job. An interrupted run can be resumed from its last successful checkpoint.
- Use **Experiments** for a live metric chart, comparison overlays, CSV measurements and JSON reports. Check **Save future runs** before training to archive up to 12 runs with weights on this device. Saving a dataset is separate. The session entry and its persistent copy can be removed independently.
- In the playground, set a generation seed, top-p, penalties and stop strings. Choose **Appearance** for system, light and dark themes, accent colors, density and panel settings.

## CPU and memory

The web app reports TensorFlow allocations, logical processors, timer delay and supported browser estimates. A dash means unavailable. Device RAM is approximate capacity. CPU pressure is a category. Neither is an OS usage percentage.

To see actual **host-wide CPU and RAM utilization**, run the optional launcher from a checkout with Python 3.10+ and psutil. It opens your normal browser on the loopback interface. No native installer is needed.

```sh
python3 -m pip install psutil
python3 scripts/desktop.py
# Optional launcher checks
python3 tests/desktop.py
```

Keep the terminal open and stop with Ctrl+C. Use `--no-open` to open the printed address manually or `--port 8766` if port 8765 is busy. Use the same port to revisit saved browser data. The launcher serves the studio without analytics. Hardware statistics describe the host running Python, which may be a VM or container.

## Run locally

```sh
python3 -m http.server 8000 --directory docs
# Open http://localhost:8000
node --test tests/*.cjs
python3 scripts/standalone.py studio.html
```

The bundled TensorFlow.js 4.22.0 CPU path needs no account or network. The optional WebGPU path requests a versioned backend from jsDelivr and falls back to CPU. Hosted Pages includes the existing analytics controls. The standalone HTML excludes analytics. Install through a supporting browser after the offline-ready message, or open the standalone file directly.

Training and generation stay on the device. Storage can be cleared or shared within a browser origin. The JSON export includes learned weights, vocabulary, architecture and training metrics. See [LICENSE](LICENSE) for the project's terms.
