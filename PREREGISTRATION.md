# Preregistration: replacing gpt-4o-mini and gpt-4.1-mini with gpt-6-luna

Status: commit 2 of 2. The pilot has run and its answers are published. The main run has not started. What this commit
adds is under [Commit 2](#commit-2-after-the-pilot). This plan is frozen by two public commits:

1. **Before the pilot:** everything in this file.
2. **Before the main run:** the final prompts, any prompt change made after the pilot with its reason (one revision at
   most, format faults only, the same for every arm), the ids of removed items, the final item counts, and the power
   table. Pilot answers are published.

After commit 2, a change to a margin, arm, task, scorer or stop rule makes it a new test with a new file.

OpenAI shuts down `gpt-4o-mini` and `gpt-4.1-mini` on 2027-01-14 and names `gpt-6-luna` as the replacement
([deprecations](https://developers.openai.com/api/docs/deprecations)).

**Question.** On three kinds of task that code can grade, does `gpt-6-luna` get as many items right as the model it
replaces, give or take 3 points?

**What this is not.** A replay on public tasks. It is not a randomized holdout on live traffic, and it says nothing about
your prompts.

**Leakage is one-sided.** Public test sets may have been in any of these models' training data. The new model was trained
later, so leakage favours it, and favours `holds`. BFCL is the most exposed.

## Tasks

| Task                | Source (license)                                                                                                                                   | Rows available | An item passes when                                                                                                                                                          |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Classification      | Banking77 test (CC BY 4.0), revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`                                                                    | 3,080          | the returned label equals the reference label after lower-casing and collapsing spaces                                                                                       |
| Extraction          | MASSIVE en-US test (CC BY 4.0), Hugging Face conversion `ed58ac423a2f4121720918bf5301577edce4ffd3`                                                 | 2,974          | the returned set of (slot, value) pairs equals the reference set after lower-casing and collapsing spaces. A value returned as a number counts as its text: `5` equals `"5"` |
| Tool-call arguments | BFCL v4 simple_python, multiple, live_simple, live_multiple (Apache 2.0), `ShishirPatil/gorilla` commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | 1,911          | BFCL's own rules for one Python call accept it (see below)                                                                                                                   |

- Extraction: the prompt gives the utterance, its intent, the slot names that intent uses with a one-line description of
  each, and 8 fixed examples. The examples are 8 test rows drawn by the seed and removed from the test. Without examples,
  an exact match would mostly measure how well a model guesses the annotators' habits. Utterances whose reference has no
  slot stay in: returning nothing is a correct answer an app needs. Slot F1 is always reported too.
  The slot names for an intent are the ones that appear in the test rows. For a rare intent that list is a strong hint, the same
  one for every arm.
- Tool calls: scored with the rules in BFCL's `ast_checker.py` at the same commit, rewritten without its dependencies and
  published. Exactly one call, the right function, the declared types, and every value in BFCL's accepted list after its
  own string clean-up. No call, or more than one, is a fail. BFCL types become JSON Schema types (`dict` object, `float`
  number, `tuple` array, `any` string, as BFCL's checker reads it). Dots in function names become underscores on both sides.
- A comparison script that runs BFCL's own file and our rewrite on every reference answer, and on every decoy that is a call with readable arguments, is published,
  and its result is printed in the public repository. It also covers every accepted value of every parameter, that value with
  its text in upper case, with its quotes swapped or with a mark added, a fixed list of odd values for each parameter, and the reference answers of the removed items. A difference stops the test.
- An item is removed before sampling when its reference answer fails our scorer, when a tool name breaks OpenAI's name
  rule, when a parameter description is not valid JSON Schema, or when an open BFCL issue lists it as wrong and it is
  unchanged at this commit. The removed items are published with the reason for each.
- Items are drawn by a fixed seed (20270105) over the sorted item ids. Example items first, then pilot items, then the
  main items. No item id is reused.
- Label noise in the references lowers every model's score. It is the same for both sides of each comparison.
- **Known before any call, and kept:** five pairs of main items send the same question with the same reference (one
  in classification, four in extraction). In the tool-call task, 57 groups (116 main items) share the question and the
  reference but offer different tools. Eight tool questions are in both the pilot and the main items, also with different
  tools. In 12 main tool items, BFCL accepts no value that is written exactly as in the tool's own list of allowed values
  for an argument that must be given. In 64 more this is so only for an argument that may be left out. They stay in, because taking out items we judge to be unfair would be
  a choice made by us.
- **Removed (5 of 1,911 tool items):** `live_simple_106-63-0`, `live_simple_112-68-0`, `live_multiple_507-149-4` and
  `live_multiple_964-207-0` are listed as wrong in BFCL issue 1406. `live_multiple_862-181-3` has a reference with an
  argument the tool does not have.

## File hashes

SHA-256 of the files as downloaded on 2026-12-22, and of the items built from them.

| File                               | SHA-256                                                            |
| ---------------------------------- | ------------------------------------------------------------------ |
| `banking77.parquet`                | `1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341` |
| `massive.parquet`                  | `c418da9a5f3a7425b5cf44941bcea032a31040dbda2da85e0dd9323785c7731e` |
| `simple_python.json`               | `82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991` |
| `simple_python.answers.json`       | `90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc` |
| `multiple.json`                    | `aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a` |
| `multiple.answers.json`            | `244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047` |
| `live_simple.json`                 | `1af2ac87dca47556db7b7e37e51e28b459a38b594e3c7b3c792b4903598ca0c4` |
| `live_simple.answers.json`         | `fec9cfa9744a936f9126981e85a2023da1e63e273eafebc81923a1162fad70ce` |
| `live_multiple.json`               | `fd8ccfad4d911420d0e3341dbe2fff77d1d341da934248b9bb2bda24ab3a10c8` |
| `live_multiple.answers.json`       | `97e90d59c5bd76c55a2920ce93e5566e9046307d3f558578f085f9d3a56c3084` |
| `data/items.json`, built from them | `13a6b599fd4beb087c7cd6bf2acb421a4f8636fb28eb874fc26e1401804e1327` |

## Arms

| Arm     | Model                                   | Settings                                                                                 | Price per million tokens, in and out | Used for a verdict |
| ------- | --------------------------------------- | ---------------------------------------------------------------------------------------- | ------------------------------------ | ------------------ |
| old A   | `gpt-4o-mini-2024-07-18`                | Chat Completions, `temperature: 0`, `max_completion_tokens: 512`                         | $0.15 and $0.60                      | yes                |
| old B   | `gpt-4.1-mini-2025-04-14`               | same                                                                                     | $0.40 and $1.60                      | yes                |
| new     | `gpt-6-luna` (the only id OpenAI lists) | same, plus `reasoning_effort: "none"`                                                    | $0.10 and $0.50                      | yes                |
| default | `gpt-6-luna`                            | Chat Completions, no `reasoning_effort`, no `temperature`, `max_completion_tokens: 4096` | $0.10 and $0.50                      | no                 |

- Every request in every arm also sends `service_tier: "default"`, so none is billed at a batch, flex or priority price.
- **Caching.** OpenAI caches long prompts by itself, and we do not turn it off. Per million input tokens, a cached token
  costs $0.075 (old A), $0.10 (old B) and $0.01 (new), and a token written to the cache costs $0.125 for the new model and
  nothing extra for the old ones. Cost is reported twice for every arm: at the prices in the table, as if nothing were
  cached, and as billed, from the cached and written token counts in each reply. The billed number depends on the order
  and pace of our calls, so an app will see another one. The cap and the projection count every input token at the
  model's dearest input price.
- Same prompt text for every arm, written once, not tuned for any arm. Classification and extraction ask for JSON with
  `response_format: json_object`. Tool calls use `tools` with `tool_choice: "auto"`, `parallel_tool_calls` left at its
  default and `strict` not set, so a model that answers in text instead of calling the tool is counted as wrong.
- The verdicts cover `gpt-6-luna` with reasoning off. That is the closest match to what the old models did: short answers
  and `temperature: 0`. The default arm shows what its own default (`medium`) gives, on every classification and
  extraction item, once. OpenAI documents that Chat Completions supports function calling only with reasoning off
  ([model page](https://developers.openai.com/api/docs/models/gpt-6-luna)), so the default arm has no tool calls.
- **What if you change only the name?** Before the main run, and with the final prompts, the pilot items are sent to
  `gpt-6-luna` with the old request unchanged except the model name (`temperature: 0`, `max_tokens: 512`, no `reasoning_effort`, `tools` with
  `tool_choice` left at its default). An error on tool calls is a reported finding: it tests the sentence from OpenAI's
  page quoted above. We publish the status
  codes, error text, tokens and time. It is a description, never a verdict.
- Order of calls is shuffled across arms inside each block of items, so a slow hour hits every arm.
- Every response is saved with the served model name, `system_fingerprint` when given, token counts, finish reason and time.

## Bars

- **Six primary comparisons:** new against old A and new against old B, on each of the three tasks. The measure is the
  paired difference in pass rate, new minus old, on the **first** answer to each item. That is what an app gets.
  Each call gets a repeat number before it is sent. The verdict uses repeat 1, never the first to return.
- **Margin:** 3 percentage points. This is a judgment: at 1,000 calls a day, 3 points is 30 more wrong answers a day.
- **Interval:** paired, by Tango's score method, at 99.17% each, so the six together keep 95% (Bonferroni).
- **Verdict, one per comparison.** The most specific label is used. A miss is reported as a miss.

| Verdict                     | When the interval, in points, has                       |
| --------------------------- | ------------------------------------------------------- |
| `better`                    | its lower end above 0                                   |
| `worse by more than 3`      | its upper end below -3                                  |
| `worse, but by less than 3` | its lower end above -3 and its upper end below 0        |
| `worse`                     | its upper end below 0, and its lower end at or below -3 |
| `holds`                     | its lower end above -3, and 0 inside it                 |
| `not decided`               | anything else                                           |

- **Does it depend on the task?** For each old model, Q = sum of (d_i - d_bar)^2 / var_i over the three tasks, where d_bar
  is the inverse-variance weighted mean and var_i = (b + c - (b - c)^2 / n) / n^2, compared to chi-square with 2 degrees
  of freedom at 0.025. Different verdicts on different tasks are not evidence of a task difference. The article may say
  the answer depends on the task only where this test says so.
- **Run-to-run noise:** 500 main items per task, drawn by the seed, are asked twice more in each verdict arm. We report
  how many of them pass on one answer and fail on another, and whether majority-of-three on those items would point the
  same way.
- **Always reported, never used for a verdict:** cost per 1,000 items, median and 95th percentile time, invalid-output
  rate, slot F1 over all extraction items together, BFCL results by its four subsets, and every item where the arms differ.

**Sample size.** Every eligible row is used, after removing 100 pilot items per task and the 8 extraction examples: 2,980
classification, 2,866 extraction and 1,806 tool-call items. There is no sizing step to argue about. The pilot checks
price and format faults only. Commit 2 prints, per comparison, the expected half-width and the chance that the lower end
clears -3 if the true difference is 0 and if it is -1. For planning, using the normal approximation:

| Items | Items where the two models disagree | Half-width | Chance the lower end clears -3 if the true difference is 0 | If it is -1 |
| ----- | ----------------------------------- | ---------- | ---------------------------------------------------------- | ----------- |
| 1,800 | 8%                                  | 1.8 points | 97%                                                        | 64%         |
| 1,800 | 15%                                 | 2.4 points | 74%                                                        | 33%         |
| 1,800 | 25%                                 | 3.1 points | 46%                                                        | 17%         |
| 2,900 | 8%                                  | 1.4 points | 100%                                                       | 88%         |
| 2,900 | 15%                                 | 1.9 points | 94%                                                        | 56%         |
| 2,900 | 25%                                 | 2.4 points | 72%                                                        | 31%         |

## Decoys

The scorers are tested before any model is called. 40 decoys per task, made by code from reference answers:

- **Must fail (28):** a wrong label; a dropped slot; an extra slot; a changed value; a wrong function; a missing required
  argument; an unknown argument; a value outside the accepted list; two calls; broken JSON; an empty answer.
- **Must pass (12):** the reference itself; keys in another order; different letter case; extra spaces; an extra key; an optional argument
  left out.

One wrong decoy stops the test until the scorer is fixed. A pass proves the scorer can tell right from wrong on these
kinds of error. It does not prove the references are right.

## Stop rules

- **Money:** a hard cap of $50 across everything, held in one ledger that reserves each call's worst case before sending
  it. The ledger has one fixed place and allows one run at a time. A call that does not fit is not sent, and the run
  stops.
- **Priced pilot:** the first three pilot items per arm and task, then the rest of the 100. If the projected main run plus
  the money already spent is above $25, stop and ask the owner.
- **Broken arm:** once an arm has 200 stored replies, stop when more than 2% of them are errors. Stop at any time when the
  served model name changes mid-run.
- **Unanswered calls:** a rate limit is waited out, up to 15 minutes. No reply, or a server error, is tried again three
  times. A call that is still unanswered says nothing about the model, so it is not stored, and the next run asks it
  again. Ten in a row are an outage: the run stops, and neither those ten nor the calls still on their way are held
  against them. A request that never left our machine is not held against its call either. A call that went unanswered three
  times, at least an hour apart and outside such an outage, may then be stored as failed. Nothing is sent to do that, so it
  is also allowed after the deadline. With fewer than ten calls left, an outage cannot be told from a call OpenAI cannot
  answer, and such tries do count. Every one is published with its time and error.
- **Failed calls:** a stored failure, or an error that is OpenAI's final reply to a request, counts as a wrong answer and is
  counted separately. If that changes any verdict, both versions are shown. An item whose request OpenAI refuses with
  status 400 for all three verdict arms was answered by no model. It is left out of every number, and its id is listed.
- **No peeking:** the pilot reports the share of items where two models disagree, not who was right. No pass rates are
  computed until the last call of the main run is stored. No items are added after.
- **Deadline:** all calls are sent by the end of 2027-01-02, UTC. Every stored reply has the time its request was sent. Whatever comes out is published, including `not decided`.
- **Incomplete run:** if planned replies are still missing after the deadline, or because the money ran out, the stored
  replies are published as they are, with the reason. There are no pass rates and no verdicts.

## Held-out exposure

| Set                           | Prior exposure                                          | Reservation                                              |
| ----------------------------- | ------------------------------------------------------- | -------------------------------------------------------- |
| Example items (8, extraction) | none by us; same caveat                                 | shown in every extraction prompt, never scored           |
| Pilot items (100 per task)    | none by us; public, so possibly in any model's training | price and prompt-format faults, and the name-only check  |
| Main items (all the rest)     | none by us; same caveat                                 | read once, after the last call of the main run is stored |

Prompts may be corrected for format faults on pilot items, equally for all arms, before commit 2. Not after.

## Commit 2, after the pilot

- **Pilot:** 1,100 calls on 2026-12-22, all answered with status 200 on the first try. The answers are in
  `results/pilot.jsonl`. No pass rate was computed.
- **Prompts:** final, and unchanged since commit 1. There was no format fault, so the one allowed revision is not used.
  The exact requests are built by `arms.py`. Two tool-call replies, one from old A and one from new, were text with no
  call. The plan already counts that as a wrong answer, so it is not a reason to change a prompt.
- **Removed items:** the five tool items listed under Tasks, and no others.
- **Final item counts:** 2,980 classification, 2,866 extraction and 1,806 tool-call items. With the repeats and the
  default arm that is 37,802 calls.
- **Price:** the main run is projected at $6.68, with every input token at the model's dearest input price. The pilot
  took $0.19 by the same rule. The total is under the $25 line.
- **Power table.** Only the share of pilot items where the two models disagree comes from the pilot, and 100 items give a
  rough share.

| Comparison    | Task           | Items | Disagree | Half-width | Chance the lower end clears -3 if the true difference is 0 | If it is -1 |
| ------------- | -------------- | ----- | -------- | ---------- | ---------------------------------------------------------- | ----------- |
| new and old A | Classification | 2,980 | 16%      | 1.9 points | 93%                                                        | 54%         |
| new and old A | Extraction     | 2,866 | 25%      | 2.5 points | 72%                                                        | 31%         |
| new and old A | Tool calls     | 1,806 | 20%      | 2.8 points | 58%                                                        | 23%         |
| new and old B | Classification | 2,980 | 10%      | 1.5 points | 99%                                                        | 79%         |
| new and old B | Extraction     | 2,866 | 17%      | 2.0 points | 90%                                                        | 48%         |
| new and old B | Tool calls     | 1,806 | 19%      | 2.7 points | 61%                                                        | 25%         |

`not decided` is a likely outcome on tool calls even if the models are equally good.

## Who ran this

Metrxbot, which sells model-switch trials and has an interest in people caring about this question. Every prompt, raw
answer and scoring rule is published so the result can be recomputed without us.
