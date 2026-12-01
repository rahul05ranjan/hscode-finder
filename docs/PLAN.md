# Build plan

As of 2026-12-01. About 8 weeks at a part-time pace.

## Goal and success targets

Ship a small open model (under ~1B parameters in total) that suggests HS codes from product descriptions, with a model card that compares it honestly against big models.

| What | Target | Why it matters |
| --- | --- | --- |
| CROSS test, 6-digit exact | 55% or more (GPT-5-Thinking: 55.5%) | Headline: "small model matches GPT-5" |
| CROSS test, 6-digit in top-5 | 80% or more | A person reviewing 5 options almost always sees the right one |
| CROSS test, 10-digit exact | 25% or more (GPT-5-Thinking: 25.0%) | US importers need the full code |
| HSCodeComp, 10-digit | Report honestly, whatever it is | Second, independent benchmark |
| India HSN test set (hand-made) | 6-digit top-5 at 75% or more | Proves the India use case |
| Speed | Under 200 ms per product on a laptop CPU | Usable inside invoicing and ERP software |
| Adoption | 1,000 downloads in 3 months | Shows real use |

Final targets get locked after week 1, once the baselines are measured.

## Data

| Source | What it gives | Licence / terms | Use |
| --- | --- | --- | --- |
| [CROSS rulings](https://huggingface.co/datasets/Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs) | 18.3k product descriptions with correct 10-digit US codes, plus 200 validation and 200 test | Apache-2.0, attribution required | Training + main benchmark |
| [HSCodeComp](https://huggingface.co/datasets/ATH-MaaS/HSCodeComp) | 632 messy e-commerce listings with 10-digit codes | Apache-2.0 | Test only, never train |
| US HTS schedule (USITC) | Official text for every US code | US government work | Code descriptions for retrieval |
| India Customs Tariff / GST HSN (CBIC) | Official 8-digit Indian codes and text | Government publication; check terms | India mapping + India test set |
| Hand-written India set | ~300 product names as Indian sellers write them ("ladies cotton kurti", "mobile charger 20W") | Ours | India evaluation |

Not used: the WCO's own HS Explanatory Notes, which are copyrighted. Official national schedules carry the same legal headings.

**Cleaning rules**
1. Parse every ruling into (description, code); drop rows without a valid code.
2. Remove training rulings that duplicate the test or validation text (exact match done in `data.py`; add a near-duplicate pass with embeddings).
3. Record the HS edition per example where known; codes change between editions.

## Model

A two-stage system, both stages small:

1. **Retriever (embedding model, ~30–150M parameters).** Fine-tune a small sentence-embedding model so a product description lands close to its code's official text and to past rulings with the same code. Training pairs come from CROSS (description → code text), with hard negatives from sibling codes in the same heading. Candidates to test in week 2: an English small embedder and a multilingual one (needed for Indian product names). Pick by validation score.
2. **Reranker (~0.3–0.6B).** Reads the product plus each of the top-20 candidates' legal text and scores them. Option A: a cross-encoder. Option B: a small instruction model fine-tuned to pick a candidate or answer `NEED_INFO`. Try A first; it's faster and simpler.
3. **Country layer.** The 6-digit result maps to India's 8-digit HSN and the US 10-digit HTS through the official schedules; the reranker picks among those lines.

Training runs on a single rented GPU for a few hours per run (Kaggle, Colab or Hugging Face Jobs). Every run is logged so the model card can show how results improved.

## Evaluation

Compare on the same test sets:

| System | Where its numbers come from |
| --- | --- |
| TF-IDF nearest neighbour (baseline 0) | `scripts/run_baseline.py` |
| Off-the-shelf small embedding model, no fine-tuning | We run it |
| GPT-5-Thinking, Gemini-2.5-Pro, Atlas (Llama-3.3-70B) | Published in the ATLAS paper |
| Best agent on HSCodeComp | Published in the HSCodeComp paper |
| hscode-finder (ours) | We run it |

Measures: exact accuracy at 2/4/6/10 digits, average leading digits correct, top-k at 6 digits, speed and memory on CPU. Plus an **error analysis**: 20 real mistakes with the reason, e.g. "chose cotton instead of synthetic blend".

## What gets released

| Piece | Where |
| --- | --- |
| Retriever + reranker models (plus ONNX versions) | Hugging Face, rahul05ranjan |
| Live demo: type a product, see the shortlist | Hugging Face Space |
| Python package: `pip install hscode-finder` | PyPI |
| Training and evaluation code | This repo |
| India HSN test set | Hugging Face dataset |

Model card: one-line summary, quick start, results table vs big models, speed, limitations, error analysis, data credits, and a clear "not legal advice" note.

## Timeline

| Week | Work | Done when |
| --- | --- | --- |
| 1 | Data loaders, overlap removal, baselines measured | Baseline table in `results/` |
| 2 | Code-description index; try 2 off-the-shelf embedders | Pick the base model |
| 3 | Fine-tune the retriever | Top-20 recall on validation of 90% or more |
| 4 | Train the reranker | 6-digit accuracy on validation beats baseline clearly |
| 5 | India layer + hand-written India test set | India numbers measured |
| 6 | Final test runs, error analysis, model card | Card drafted |
| 7 | Package, ONNX export, demo Space | `pip install` works; demo live |
| 8 | Launch | Posts out; first feedback |

## Launch

- Hugging Face community article: "A 100M-parameter model vs GPT-5 at customs classification".
- LinkedIn and X posts with the demo, aimed at trade, logistics, GST and accounting people as well as ML folks.
- Reddit (r/MachineLearning, r/developersIndia, r/logistics) and a Show HN.
- A short Hinglish video: "GST ka HSN code ab AI batayega, free me".
- Reach out to open-source invoicing and ERP projects (ERPNext, Odoo community, Indian GST billing tools) with an integration example.

## Risks

| Risk | What we do |
| --- | --- |
| Small model can't reach GPT-5-level accuracy | Lead with top-5 accuracy and cost; a shortlist that's right 80% of the time is still very useful |
| Test-set leakage inflates scores | Exact + near-duplicate removal; report how many rows were dropped |
| Codes change between HS editions | Track edition per example; note it in the card |
| People treat suggestions as legal rulings | Disclaimer in README, card and demo; the "needs more info" answer |
| India data is thin | Hand-written test set first; report India results separately |
| Someone ships a similar model first | Our edge is breadth (all chapters), India coverage and honest benchmarks |
