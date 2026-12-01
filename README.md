# hscode-finder

[![tests](https://github.com/rahul05ranjan/hscode-finder/actions/workflows/tests.yml/badge.svg)](https://github.com/rahul05ranjan/hscode-finder/actions/workflows/tests.yml)

**A small, open model that suggests the right HS / HSN code for a product, from a plain-text description.**

> Status: early development (week 1 of an 8-week plan). The model is not released yet. This repo has the plan, the research behind it, and the evaluation code.

## The problem in plain words

Every product that crosses a border, and every item on an Indian GST invoice, needs an official product code called an **HS code** (called **HSN** in India). The code decides the import duty or tax rate. There are more than 5,000 six-digit codes, and people still look them up by hand. A wrong code means fines, shipments held at the port, or tax trouble.

`hscode-finder` takes a description like:

```
men's knitted cotton T-shirt, crew neck
```

and returns a ranked shortlist:

```
6109.10  T-shirts, singlets and other vests, knitted, of cotton   (best match)
6109.90  ... of other textile materials
6105.10  Men's shirts, knitted, of cotton
...
```

It's meant to **assist** a person, not replace a customs broker. It can also say "needs more information" when a description is too vague to decide.

## Why this project

Large AI models are surprisingly bad at this task, and the gap is measured:

| Benchmark | Best published result | Source |
| --- | --- | --- |
| CROSS rulings (200 US customs rulings), 6-digit accuracy | GPT-5-Thinking 55.5%, fine-tuned Llama-3.3-70B ("Atlas") 57.5% | [ATLAS paper](https://arxiv.org/abs/2509.18400) |
| CROSS rulings, 10-digit accuracy | GPT-5-Thinking 25.0%, Atlas 40.0% | [ATLAS paper](https://arxiv.org/abs/2509.18400) |
| HSCodeComp (632 e-commerce listings), 10-digit | Best agent 46.8%; human experts 95.0% | [HSCodeComp paper](https://arxiv.org/abs/2510.19631) |

The few small open models on Hugging Face each cover only a slice of the code list (for example only electronics, or only apparel). There is no small, general, open model that runs on a laptop. See [docs/RESEARCH.md](docs/RESEARCH.md).

**Goal:** a model under ~1B parameters that gets close to GPT-5-Thinking's 55.5% at 6 digits on CROSS, at a tiny fraction of the cost, runs offline, and also covers India's 8-digit HSN codes for GST.

## How it will work

1. **Retrieve:** a small fine-tuned embedding model finds the 20 most likely codes, using the official code descriptions and 18,000 past customs rulings.
2. **Rerank:** a small reranker reads the product and each candidate's legal text, and orders the shortlist. It can answer "needs more info".
3. **Map to country codes:** 6 digits are global; India's 8-digit HSN and the US 10-digit HTS extend them.

Full plan: [docs/PLAN.md](docs/PLAN.md).

## Quick start (evaluation code)

```bash
git clone https://github.com/rahul05ranjan/hscode-finder
cd hscode-finder
pip install -e ".[train,dev]"
pytest                                   # offline unit tests
python scripts/run_baseline.py --model both --hscodecomp --out results/baselines.json
```

`run_baseline.py` downloads the public datasets, removes training rulings that overlap the test sets, and scores two baselines:

- **Word matching (TF-IDF):** finds past rulings that share the most words.
- **Off-the-shelf embeddings:** finds past rulings with the closest meaning, using a general sentence-embedding model with no fine-tuning.

Every model in this project has to beat both.

## Repo layout

```
src/hscode_finder/
  codes.py        HS code cleanup and level-by-level comparison
  metrics.py      accuracy at 2/4/6/10 digits, avg. digits correct, top-k
  data.py         loaders for CROSS rulings and HSCodeComp, overlap removal
  baselines/      TF-IDF and embedding nearest-neighbour baselines
scripts/          runnable experiments
tests/            offline unit tests
docs/             plan, research notes
```

## Data and credits

- CROSS Rulings HTS Dataset for Tariff Classification by Flexify.AI Inc. (https://www.flexify.ai), Apache-2.0. Built from U.S. CBP rulings.
- HSCodeComp by Alibaba AIDC (MarcoPolo team), Apache-2.0. Used for evaluation only, never training.

## Disclaimer

Suggestions from this project are not legal or customs advice and are not binding classification rulings. Always confirm codes with official tariff schedules or a licensed customs broker.

## License

Apache-2.0
