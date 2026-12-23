# Does gpt-6-luna replace gpt-4o-mini and gpt-4.1-mini?

OpenAI shuts down `gpt-4o-mini` and `gpt-4.1-mini` on 2027-01-14 and names `gpt-6-luna` as the replacement. This folder
tests that swap on three public tasks that code can grade: sorting messages, pulling out values, and filling in tool-call
arguments.

**Status: pilot done, main run not started.** There are no results yet. The plan, the margin and the stop rules are in
[PREREGISTRATION.md](PREREGISTRATION.md) and were published before the first call. The pilot answers are in `results/`.

## Save your own baseline first

A public test cannot tell you about your prompts. After January 14 OpenAI's API no longer answers for the old models or
for your fine-tunes of them, so save their answers now:

```bash
python3 save_baseline.py requests.jsonl baseline.jsonl --cap 5
```

It asks one request at a time, at OpenAI's standard price. Run it from a copy of this whole folder. It needs Python 3.9 or later on macOS or Linux and `OPENAI_API_KEY`, and it
installs nothing. `requests.jsonl` holds one Chat Completions request body per line, as your app sends it, with three changes:

- remove `stream` and `n`
- remove `service_tier` and `web_search_options`, their price is not in the cap
- set `max_completion_tokens` above your longest real reply, or replies are cut off

The whole reply to each request is saved next to it, and spending stops at the dollar cap. If a call fails, run the same
command again: only the missing ones are sent. It stops after three requests in a row without a reply. To see how much the old model varies, save a second set to a new file and
compare the files yourself. The script only saves them. For any other model, a fine-tune included, add its price in dollars
per million input and output tokens: `--price MODEL 0.30 1.20`. If that model is charged more for cache writes than for input, give the cache-write price as
the input price.

Your requests go to OpenAI and nowhere else. Both files hold your users' data if your prompts do. Remove what the test does
not need, keep them out of git, and delete them when you are done.

## Check our work

The comparison needs BFCL's own file, at the version we tested. The command runs that file's code on your machine:

```bash
curl -sSfL -o ast_checker.py https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py
```

Our result on 2026-12-22: 195,112 answers compared, 0 differences.

| Command                                                              | What it does                                                    |
| -------------------------------------------------------------------- | --------------------------------------------------------------- |
| `python3 tests/test_harness.py`                                      | Tests the statistics, the scorers, the spend cap and the runner |
| `python3 check_scorers.py data/items.json`                           | Scores 120 answers that must pass or must fail                  |
| `python3 compare_with_bfcl.py ast_checker.py data/items.json`        | Compares our tool-call scorer with BFCL's own file              |
| `python3 run.py pilot --items data/items.json --out dry/ --stub`     | The pilot, with made-up answers. The main run needs it          |
| `python3 run.py name-only --items data/items.json --out dry/ --stub` | The name-only check, which the main run also needs              |
| `python3 run.py main --items data/items.json --out dry/ --stub`      | Runs the whole test with made-up answers, at no cost            |
| `python3 report.py main --items data/items.json --out dry/`          | Prints the report on those made-up answers                      |
| `python3 report.py main --items data/items.json --out results/`      | Recomputes every number, once the real replies are published    |

A run that stops can be started again with the same command. It sends only the calls that have no stored reply.
`--give-up` sends nothing. It stores as failed the calls that three runs, an hour or more apart, got no answer to.

## Data

Banking77 (PolyAI, CC BY 4.0), MASSIVE en-US (Amazon, CC BY 4.0) and BFCL v4 (UC Berkeley, Apache 2.0). Exact versions are
in `prepare.py`. Credits, licenses and what we changed are in [DATA-LICENSES.md](DATA-LICENSES.md). Our own code is MIT.

## Who made this

Metrxbot, which sells model-switch trials, so we have an interest in people caring about this question.
