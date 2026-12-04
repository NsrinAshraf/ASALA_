# ASALA: code

Code for the paper *ASALA: A Source-Linked Text Resource for Arabic Dialect Identification in Spontaneous Conversation*.

Data: https://huggingface.co/datasets/YOUR-ORG/ASALA (ASALA-QA and the self-collected part of ASALA-Raw, CC BY-NC 4.0).
The third-party part of ASALA-Raw is not redistributed; the scripts in `raw/` rebuild it from the original sources.

## Setup
    pip install -r requirements.txt
A GPU is needed for fine-tuning and the language models (we used one A100 40 GB). Scores can differ by about one point from the paper, because the released rows are in random order.

## Run
    python scripts/01_baselines.py --repo YOUR-ORG/ASALA --out results
    python scripts/02_domain_transfer.py --repo YOUR-ORG/ASALA --madar-dir MADAR_Corpus --qadi-test qadi_test.csv --out results
    python scripts/03_curation_vs_scale.py --repo YOUR-ORG/ASALA --raw ASALA_Raw.csv --out results
    python scripts/04_llm_eval.py --repo YOUR-ORG/ASALA --results results --sample-json llm_sample.json
    python scripts/05_confusion.py --results results
Use `--data-dir` instead of `--repo` for a local copy. Script 03 needs the rebuilt ASALA-Raw, and script 04 needs the predictions saved by script 01.

## Expected results (macro-F1 over nine test dialects)
| Experiment | Result |
|---|---|
| Random / source-disjoint split | SVM 73.8 / 53.0; MARBERTv2 75.3 / 60.4; CAMeLBERT-DA 73.3 / 56.0 |
| MADAR to ASALA-QA; ASALA-QA to QADI | SVM 29.5, 30.3; MARBERTv2 41.2, 45.4 |
| ASALA-QA vs Raw at equal size (MARBERTv2) | 58.8 vs 38.5 |
| Best language model (ALLaM-7B, few-shot) | 25.9, against 60.9 for MARBERTv2 on the same sample |

## License
Code: Apache-2.0. Data: see the dataset card. Contact: add your address.