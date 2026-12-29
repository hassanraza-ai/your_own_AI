# Community gallery

The two seed models use original synthetic sequences, one rotation per line. No personal data or external weights are included.

| Model | Lines in order | Architecture | Suggested prompt |
| --- | --- | --- | --- |
| Colors | red blue green / blue green red / green red blue | Transformer | `red ` |
| Night sky | sun moon star / moon star sun / star sun moon | Causal mean | `sun ` |

To reproduce a dataset, replace each “ / ” with a newline, add a final newline, then repeat the three lines 60 times. Use Quick experiment, character tokens, CPU, seed 42 and 160 steps. The bundled snapshots retain the best validation weights rounded to six decimals. Training history was removed for size. Outputs can repeat, switch order or misspell words.

## Task models in the Library

Open **Library → Trained examples**, pick a task and prompt, and select **Load & run**. Change the prompt under **Try your model** or select **Download model** to keep the JSON. **Load training text** puts the original synthetic corpus into the editor without starting a run. The examples are bundled separately from personal IndexedDB records and work offline.

| Example | Training data | Exact completions after export and reload |
| --- | --- | --- |
| Even or odd | Two-digit inputs 00–79 in order, four repetitions | 80/80 seen inputs and 20/20 additional inputs 80–99 |
| Spanish flashcards | Eight English to Spanish pairs, 30 repetitions | 8/8 seen prompts |
| Capital cities | Eight country to capital pairs, 30 repetitions | 8/8 seen prompts |

These are character predictions from learned weights. The runner passes the prompt ending in `=` to the model with temperature zero, 18 new tokens and a newline stop. It does not look up the answer in the training lines. Prompt spelling and case matter. The parity check measures a narrow last-digit pattern. The other two tasks measure recall. The examples were tuned against these checks. Treat them as demonstrations rather than an independent evaluation of translation, geography or numerical reasoning.

### Reproduce the checkpoints

Use the bundled CPU trainer with Quick experiment, character mode, Transformer, seed 42, 1,200 updates, learning rate 0.01, cosine schedule, validation interval 50 and Performance workload. Use context 8 for parity and 16 for both flashcard sets. Keep batch size 2, one head, one layer, width 16 and all other template settings. Disable automatic recovery to match the evaluation cadence. Each record ends in a newline. The ordinary validation split contains repeated records, so its token accuracy does not measure generalization.

The highest-performing validation checkpoints are rounded to six decimal places. The training history and data fingerprint are omitted. Run `node --test tests/examples.cjs` to check the saved weights against the 116 expected completions and count the variables of the Studio 3.0 capacity fixture.

## Query 10M

[Try the optional model](https://hassanraza-ai.github.io/your_own_AI/#query10m). The Library downloads the weights only when requested. Edit one word or number and run the same model again. The response comes from greedy next-token prediction. Studio never executes the SQL.

| Request | Expected SQL |
| --- | --- |
| `list name from games with price below 40:` | `SELECT name FROM games WHERE price < 40;` |
| `find id from books by highest score limit 10:` | `SELECT id FROM books ORDER BY score DESC LIMIT 10;` |
| `show count from films with score equal to 60:` | `SELECT COUNT(*) FROM films WHERE score = 60;` |
| `list all from cars by lowest id limit 3:` | `SELECT * FROM cars ORDER BY id ASC LIMIT 3;` |
| `list stock from tools with price equal to 80:` | `SELECT stock FROM tools WHERE price = 80;` |

### What it learned

The [training script](scripts/train_query10m.py) creates original English and SQL pairs for books, games, films, toys, cars, tools, flowers, shirts and bikes. Each table has name, id, price, score and stock. Examples cover column projection, counts, comparisons and ranked lists. All paraphrases sharing an SQL answer stay together. The answer determines the split before any optimization. The data includes no personal or production records.

There are 52,399 possible training queries. A seeded sampler upweights ranked requests and feeds 4,800 examples (4,716 distinct prompts, 4,450 distinct SQL answers) to the network. All 10,000,000 parameters train from scratch with 300 Adam updates, batch size 16, learning rate 0.00055 and 20 warmup steps. Loss applies to answer tokens only. A NumPy implementation trains the Studio architecture on CPU. Studio restores and runs the model in TensorFlow.js. The checkpoint uses eight blocks, width 320, four heads, 32 tokens of context, and a vocabulary of 231 plus the unknown ID. It stores int8 weights with a separate scale for each tensor. Export from Studio produces ordinary v4 float32 JSON.

### How to interpret the scores

The first prototype encoded common numbers as complete tokens. It got 368/368 held-out queries but 0/32 requests with unfamiliar numbers. The published version learns individual digits and uses a broader training distribution. Its evaluation uses different, larger test sets. The results below apply to its shipped quantized weights.

| Quantized checkpoint evaluation | Exact SQL | Executed in SQLite | Same result rows |
| --- | ---: | ---: | ---: |
| Reserved SQL answers, familiar wording | 3,029 / 3,029 | 3,029 | 3,029 |
| Prompts with held-out two-digit values | 300 / 300 | 300 | 300 |
| Replacing “from … with” by “in … where” | 0 / 64 | 3 | 0 |

The separate validation set had 3,000 exact matches out of 3,000. All scores are for synthetic prompts. The number challenge uses 15 reserved values, each tested 20 times. The wording challenge is a single systematic change and does not cover every possible paraphrase. For example, “find id in films where price above 29:” produced `SELECT id = 34;`, omitting both table and filter.

The test script compares greedy SQL with the reference and executes read-only queries in a disposable SQLite database. For efficiency it checks causal predictions on all target prefixes in one pass and regenerates from scratch for any mismatch. It fully decodes the wording challenge. The five Library prompts also run in the Studio worker test. Matching rows on a single synthetic database cannot guarantee semantic equivalence.

Try changing 40 to 45, then replace “from games with price” with “in games where price”. The model only knows a constrained grammar and a fixed schema. It may produce plausible but incorrect SQL, particularly for other phrasing, new tables, longer numbers, joins, dates or arithmetic. Verify all generated queries before use.

## Transfer learning exercise

Choose **Transfer learning → Load routing exercise** to try a pretrained support queue model. Generate one token after `fee=` before and after fine-tuning. The example reassigns six known keywords across three queues. All six test prompts use known words. See the [training recipe](DEVELOPMENT.md#transfer-recipe) and `tests/scale.cjs` for the frozen layer checks.

## Contribute a model

Open a pull request with a studio JSON export, suggested prompt, model name, compatible license, dataset source, training recipe and a short example of limitations. Use original or authorized data. Confirm that you have permission to redistribute the weights and that training material contains no secrets, personal information or unconsented contributions. Keep examples small enough for offline use.

Maintainers should review provenance, size and sample outputs, validate the file with restore(), and run the model tests. Treat submissions as data. Never run contributed scripts. Copy reviewed JSON into docs/gallery.js, add its button and prompt, update this table and bump the shell cache version. No uploads happen from the studio.
