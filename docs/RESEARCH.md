# Research notes: why HS code classification

Checked on Hugging Face on 2026-12-01. Download counts change daily.

## Big models struggle, and it's measured

CROSS rulings test set (200 US customs rulings), from the [ATLAS paper](https://arxiv.org/abs/2509.18400) via the [dataset card](https://huggingface.co/datasets/Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs):

| Model | 10-digit | 6-digit | Avg. digits correct |
| --- | --- | --- | --- |
| Atlas (fine-tuned Llama-3.3-70B) | 40.0% | 57.5% | 6.30 |
| GPT-5-Thinking | 25.0% | 55.5% | 5.61 |
| Gemini-2.5-Pro-Thinking | 13.5% | 31.0% | 2.92 |
| DeepSeek-R1 (05/28) | 2.5% | 26.5% | 3.24 |
| LLaMA-3.3-70B (base) | 2.1% | 20.7% | 3.31 |
| GPT-OSS-120B | 1.5% | 8.0% | 2.58 |

[HSCodeComp](https://huggingface.co/datasets/ATH-MaaS/HSCodeComp) (Alibaba AIDC, [paper](https://arxiv.org/abs/2510.19631)): 632 real e-commerce listings, 10-digit codes. Best AI agent 46.8%, human experts 95.0%. The authors also report that spending more compute at inference time did not help.

## Demand signals

- HSCodeComp: ~9.4k downloads. CROSS rulings dataset: ~1.8k downloads.
- Several tariff datasets with hundreds of downloads each, driven by US tariff changes.
- Every GST-registered business in India must put HSN codes on invoices, and every exporter and importer needs HS codes.

## Existing small models (the gap)

| Model | What it covers | Downloads |
| --- | --- | --- |
| [mradermacher/tariff-specialist-qwen3-1.7b-GGUF](https://huggingface.co/mradermacher/tariff-specialist-qwen3-1.7b-GGUF) ([original](https://huggingface.co/youngjr1232/tariff-specialist-qwen3-1.7b)) | Apparel and footwear only (chapters 61, 62, 64); needs 8 candidate codes handed to it | ~760 (GGUF) |
| [Srihari2020/TariffMind-Granite-3.3-2B-HS-GGUF](https://huggingface.co/Srihari2020/TariffMind-Granite-3.3-2B-HS-GGUF) | Machinery and electronics only (chapters 84–85); own 138-item test | ~290 |
| [Kenpache/hs-code-classifier-en](https://huggingface.co/Kenpache/hs-code-classifier-en) | Text classifier | ~36 |
| [Jayden04260/hs-code-embedder-bge-large](https://huggingface.co/Jayden04260/hs-code-embedder-bge-large) | Embedding model | ~23 |
| [samabos/deberta-v3-small-hscode-model](https://huggingface.co/samabos/deberta-v3-small-hscode-model) | Text classifier | ~22 |
| [Mead0w1ark/multilingual-e5-small-hs-codes](https://huggingface.co/Mead0w1ark/multilingual-e5-small-hs-codes) | Embedding model | ~22 |

None covers all chapters, reports results on CROSS or HSCodeComp, and targets Indian HSN codes. India-specific HSN models: only experiments with under 25 downloads.

## Ideas checked and rejected (taken or too small)

Indian PII detection, Indian address parsing, secret/API-key detection, prompt-injection guards (direct and indirect), scam message detection, receipt extraction, resume parsing, bank-SMS parsing, UPI transaction categorization, Hinglish intent detection, commit message generation, text-to-SQL, transliteration, Hinglish speech recognition: all already have active models, several released in November 2026.

Open but low demand: changelog generation, meeting action items, log parsing, CI failure analysis.
