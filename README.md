# Your Own AI Studio 4.0

Train a small language model on your own writing in a browser. Watch it learn, inspect which tokens it predicts and take your model with you.

[Open studio](https://hassanraza-ai.github.io/your_own_AI/) · [Wiki](https://hassanraza-ai.github.io/your_own_AI/wiki.html) · [Studio 4.0 plan](studio-4/README.md) · [Verification](studio-4/verification.md) · [Developer guide](DEVELOPMENT.md) · [Community gallery](GALLERY.md)

## Choose a starting point

- **Older phone or laptop** — choose **Use Lite settings for this device** after loading your own data. This selects character tokens, CPU, Eco pacing, eight tokens of context, a single 16-wide block and batch one. Quick, Balanced and Longer context are still available. **Use sample** applies its own tested settings.
- **Look up a fact** — open [Document Q&A](https://hassanraza-ai.github.io/your_own_AI/#documents) and choose **Try an example**. The answer quotes a sentence from the Garden guide and cites its passage. Paste or upload your own documents. Optional generation needs a decoder whose vocabulary and context fit the question and evidence. Always check its wording.
- **Sort messages** — try the [Classifier](https://hassanraza-ai.github.io/your_own_AI/#classification). Train on one `Label | example` per line, review the held-out mistakes, then export the classifier JSON. Both document search and classification work without loading a language model.
- **Adapt a pretrained model** — open **Transfer learning → Load routing exercise**. Generate once with `fee=`, select **Fine-tune loaded model**, then generate again. The expected route changes from A to C. Save your work first. This exercise replaces the editor and active model.

## First experiment

1. Choose **Use sample** → **Start training**. Wait for **Model ready**, then select **Generate** under **Try your model**. With the supplied settings the expected sentence is “The night train stops at the river.” The studio fills in “The night train ” and the model predicts the rest.
2. For your own experiment, paste text or drop a UTF-8 file (512 characters minimum, 8 MiB maximum). Select a preset, architecture and tokenizer. Start with Quick experiment and character tokens.
3. Train and compare the starting continuation with the best validation checkpoint. Try a prompt, inspect a layer or use the conversation playground. Small models often repeat or invent text.
4. Download a model JSON or save a named copy in the library. Save datasets separately. Models can memorize training data. Avoid sensitive material and keep backups.

The demo repeats two lines 24 times. Training and validation both see the same pattern, so a successful run demonstrates memorization. **Samples and cleanup → Original river story · harder** preserves the earlier 882-character example. Its varied prose can produce broken words and loops. Try a longer corpus with repeated, consistent patterns for your own experiments. A fresh model begins with random weights and has no pretrained language knowledge.

The color tutorial and gallery remain available for a guided run or a ready-made model. To exercise the full CPU demo in the test suite, run `YOAI_SAMPLE=1 node --test tests/workspace.cjs` on a POSIX shell.

## Try the trained examples

Open [Library → Trained examples](https://hassanraza-ai.github.io/your_own_AI/#library) and choose **Load & run**. The studio includes three small task-specific models. Try `82=` for even or odd, `cat=` for Spanish flashcards and `Japan=` for capitals. These examples are available independently of browser storage. Select **Load training text** to see their data. See [checks and training recipes](GALLERY.md#task-models-in-the-library).

### Query 10M

In the [Library](https://hassanraza-ai.github.io/your_own_AI/#query10m), select **Load & run Query 10M**. Try `list name from games with price below 40:` and then change 40 to 45. Check the operator and number in both results. This 10,000,000-parameter model translates a small English grammar into SQL for nine example tables. All requests stay on your device. SQL is displayed as text.

The optional checkpoint loads only on request from the hosted studio or a local server. It transfers about 13.4 MB before compression and expands into about 40 MB of float32 weights, plus additional browser memory. Use **Download model** for a native Studio JSON that can be imported offline. See [training and held-out tests](GALLERY.md#query-10m).

## Continue learning

- **Resume latest** restores optimizer, weights and random state using the same text. Recovery is enabled by default on secure origins and uses one replaceable slot. Clear it on shared devices.
- **Fine-tune loaded model** starts a new optimizer on a native Studio checkpoint. Update all weights, only the last block and output, or only the output and final normalization. Its vocabulary and architecture stay fixed. New symbols require fresh training.
- **Start training** creates new weights. Try causal mean as a comparison with learned attention. Optional BPE merges frequent pairs. For larger UTF-8 files, use **Stream a larger UTF-8 file** in character mode up to 512 MiB. Reselect the identical file to resume.

## Experimental capacity

**Scale** targets roughly 1.2 million parameters with a small alphabet. **Long window** starts at 512 tokens. Customize up to 2,048 tokens, 320 width, 12 blocks and 8,192 learned tokens. The worker rejects combinations above 10 million parameters or a 256 MiB estimated training working set. Actual memory peaks can be higher. Benchmark first. Avoid large archives on devices with little free storage.

The CPU checks include a 1,185,792-parameter training and reload test. The larger limit controls allocations and says little about text quality. Expect useful results on repeated patterns and narrow tasks. Fluent prose and factual answers require much more than increasing the parameter count.

## Training controls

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
