<h1 align="center">SpecRAG: Hierarchical Retrieval-Augmented LLMs for Molecular Structure Elucidation from Multi-modal Spectra</h1>

<p align="center">
  <strong>Qixin Wang<sup>1,†</sup>, Haitao Yu<sup>2,†</sup>, Ziwen Zhao<sup>2</sup>, Nan Min<sup>3</sup>, Pan Liu<sup>2</sup>,<br>
  Yifan Li<sup>2</sup>, Yuqiang Li<sup>4</sup>, Tong Wang<sup>5</sup>, Jun Xia<sup>2,✉</sup></strong><br>
  <sup>1</sup> School of Computer Science and Technology, Tongji University<br>
  <sup>2</sup> Information Hub, The Hong Kong University of Science and Technology (Guangzhou)<br>
  <sup>3</sup> Institute of Trustworthy Embodied AI, Fudan University<br>
  <sup>4</sup> AI for Science Center, Shanghai Artificial Intelligence Laboratory<br>
  <sup>5</sup> College of Chemistry and Chemical Engineering, Hunan University<br>
  <sup>†</sup> Equal contribution. &nbsp; <sup>✉</sup> Corresponding author.
</p>

<p align="center">
  <a href="https://arxiv.org/"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="Paper · arXiv"></a>
  &nbsp;
  <a href="#usage"><img src="https://img.shields.io/badge/Python-3.10%2B-007ec6?style=flat&amp;logo=python&amp;logoColor=white" alt="Python 3.10 or newer — installation and usage"></a>
  &nbsp;
  <a href="https://github.com/xilinqie/specrag"><img src="https://img.shields.io/badge/Code-GitHub-181717?style=flat&amp;logo=github&amp;logoColor=white" alt="Code on GitHub"></a>
</p>

---

## News

- **[2026/11/13]** 🎉 SpecRAG was accepted for a poster presentation in the KDD 2027 AI for Sciences Track.

## Table of Contents

- [Overview](#overview)
- [Main results](#main-results)
- [Datasets and models](#datasets-and-models)
- [Usage](#usage)

## Overview

Given spectra from an unknown molecule, SpecRAG predicts its structure as a SMILES string. It uses different spectra to answer two chemical questions in sequence. Which molecular skeleton fits the NMR peaks? Which substituents on that skeleton are supported by IR bands and mass fragments?

![SpecRAG builds a spectral reference database, retrieves scaffold and substituent evidence, and reranks generated molecular structures.](assets/specrag_architecture.png)

1. **Build the reference database.** SpecRAG links spectra from 628,152 MSD training molecules to their Bemis–Murcko scaffolds, functional groups, and local carbon environments. Retrieval excludes references with the same canonical SMILES as the query.
2. **Retrieve structural evidence.** The first search matches ¹³C and ¹H NMR peaks and retains up to two scaffolds when the nearest references agree. Within those scaffold families, the second search looks for substituents supported by the query’s IR and MS/MS spectra.
3. **Generate and select a structure.** A fine-tuned Qwen3-32B generates 20 candidate structures from the spectra and retrieved evidence. An independent search uses all available spectra, including HSQC when present. The verifier selects the candidate that best agrees with both the other candidates and the structures of the spectral neighbours.

## Main results

With all available modalities, SpecRAG raises ECFP4 Tanimoto similarity from **0.5500 to 0.7137** on MSD and from **0.1128 to 0.1677** on experimental SDBS spectra. The SDBS comparison uses 928 aligned compounds. Both models were trained on MSD, and SpecRAG uses the same MSD reference database for both evaluations.

| Dataset | Method | Validity ↑ | ECFP4 Tanimoto ↑ | Cosine ↑ | MCES ↓ | FG overlap ↑ | MACCS ↑ | Fraggle ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MSD | SpectraLLM | 0.9797 | 0.5500 | 0.6631 | 11.22 | 0.8564 | 0.7918 | 0.7130 |
| MSD | **SpecRAG** | **0.9998** | **0.7137** | **0.8022** | **6.73** | **0.9333** | **0.8898** | **0.8397** |
| SDBS | SpectraLLM | 0.9881 | 0.1128 | 0.1987 | 13.94 | 0.4094 | 0.2405 | 0.3458 |
| SDBS | **SpecRAG** | **1.0000** | **0.1677** | **0.2791** | **11.71** | **0.4874** | **0.2872** | **0.4314** |

## Datasets and models

All paths below are relative to the repository root. The CPU example in [Usage](#usage) runs on bundled synthetic inputs. To reproduce a paper experiment, prepare the resources for that experiment.

| Resource | Local path used below | How to obtain it |
| --- | --- | --- |
| MSD spectra and structures | `data/msd/` | Download the 18.6 GB archive. [Zenodo record](https://zenodo.org/records/14770232) |
| MSD generator inputs | `data/msd/train_prompts.jsonl`, `data/msd/test_prompts.jsonl` | Supply the paper’s train/test splits in SpectraLLM prompt format. Each line needs a spectral `prompt` and a `response` containing `##SMILES: <smiles>`. Use training molecules for the reference pool. [Upstream preprocessing notebook](https://github.com/OPilgrim/SpectraLLM/blob/main/script/msd_preprocess.ipynb) |
| SDBS experimental spectra | `data/sdbs/src-test.txt`, `data/sdbs/tgt-test.txt` | Supply aligned tokenized spectra and SMILES for the paper’s evaluation split. See the access notes below. [SDBS](https://sdbs.db.aist.go.jp/) · [Google Drive](https://drive.google.com/drive/folders/1NlUpep7qX6tpuEkTtM78r4bxohW_-Oxs?usp=sharing) |
| Qwen3-32B base model | `models/Qwen3-32B/` | Download the base weights and tokenizer. [Official model card](https://huggingface.co/Qwen/Qwen3-32B) |
| SpecRAG LoRA adapter | `adapters/specrag-qwen3-32b/` | Train the adapter in step 2 using the [released configuration](code/configs/specrag_qwen3_32b_lora_sft.yaml). |

<details>
<summary><strong>Download and extract the MSD archive</strong></summary>

```bash
mkdir -p data/msd
curl -fL --retry 3 \
  https://zenodo.org/api/records/14770232/files/multimodal_spectroscopic_dataset.zip/content \
  -o data/msd/multimodal_spectroscopic_dataset.zip
```

Extract the archive and locate its parquet shards.

```bash
unzip data/msd/multimodal_spectroscopic_dataset.zip -d data/msd
find data/msd -name 'aligned_chunk_*.parquet'
```

</details>

<details>
<summary><strong>Access the aligned SDBS benchmark inputs</strong></summary>

AIST provides interactive access to individual spectra. For a research-scale digital export, consult AIST about access and permitted use. Exact reproduction requires the aligned source and target files for the paper’s split. Each source line contains the spectral fields marked `1HNMR`, `13CNMR`, `IR`, and `MS`. The corresponding target line contains the tokenized SMILES. The preprocessing script retains 928 complete cases. Cite SDBS with the date you accessed it. [AIST usage conditions](https://sdbs.db.aist.go.jp/Htmls/disclaimer_eng.html) · [SDBS FAQ](https://sdbs.db.aist.go.jp/Htmls/faq_eng.html)

</details>

## Usage

### 1. Install and try retrieval on a CPU

From the repository root, use Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python -m pip install -e .
python -m pytest -q code/tests/test_end_to_end_smoke.py
```

The test builds an evidence tree for benzene and toluene, excludes the query molecule, and checks that the generated prompt contains peak-linked evidence. A successful run reports **1 passed**. Run `python -m pytest code/tests` for the full suite.

<details>
<summary><strong>Build an evidence index from raw MSD parquet shards</strong></summary>

Set `--input-root` to the directory that directly contains the extracted shards. This example creates a new split grouped by canonical SMILES, builds an index from its training molecules, and exports prompts for its test molecules. For the paper experiments below, use the original generator-format splits.

```bash
python code/scripts/01_prepare_msd_registry.py \
  --input-root data/msd --output artifacts/msd_registry.parquet

python code/scripts/02_build_evidence_nodes.py \
  --registry artifacts/msd_registry.parquet \
  --output artifacts/evidence_nodes.parquet --splits train

python code/scripts/03_build_hierarchical_index.py \
  --nodes artifacts/evidence_nodes.parquet \
  --output-dir artifacts/index --splits train

python code/scripts/05_export_spectrallm_prompts.py \
  --registry artifacts/msd_registry.parquet --index-dir artifacts/index \
  --split test --output artifacts/msd_test_hierarchical.jsonl
```

</details>

### 2. Train the SpecRAG adapter

On a supported Linux accelerator host, install the model dependencies. Build the supervised examples from MSD training prompts, then fit a new LoRA adapter to the frozen Qwen3-32B backbone. Use a new or empty adapter directory.

```bash
python -m pip install -r code/requirements-models.txt

python code/scripts/build_raftcase_dataset.py \
  --base-jsonl data/msd/train_prompts.jsonl \
  --train-file data/msd/train_prompts.jsonl \
  --cache-dir artifacts/reference_cache \
  --out-dir artifacts/evidence_conditioned --tag msd_train

python code/scripts/train_specrag.py \
  --model models/Qwen3-32B \
  --dataset artifacts/evidence_conditioned/msd_train_case.jsonl \
  --output-dir adapters/specrag-qwen3-32b
```

The recipe uses one epoch of supervised fine-tuning. Each target describes the scaffold, the substituents, and the assembled molecule. Append `--dry-run` to the training command to validate the records and inspect the resolved LLaMA-Factory command before starting training.

### 3. Prepare evaluation prompts

For MSD, build prompts from the held-out records and retrieve evidence from the same training reference used in step 2. The audit records which structural hints each query received.

```bash
python code/scripts/build_eval_caserag.py \
  --base-jsonl data/msd/test_prompts.jsonl \
  --train-file data/msd/train_prompts.jsonl --cache-dir artifacts/reference_cache \
  --out artifacts/msd_test_case.jsonl --audit-out artifacts/msd_test_case.audit.jsonl
```

For the SDBS transfer experiment, prepare the aligned spectra and build all-modality prompts against the MSD training reference.

```bash
python code/scripts/prepare_sdbs_sim2real.py \
  --src data/sdbs/src-test.txt --tgt data/sdbs/tgt-test.txt \
  --output-dir artifacts/sdbs

python code/scripts/build_eval_caserag.py \
  --base-jsonl artifacts/sdbs/sdbs_all_928.jsonl \
  --train-file data/msd/train_prompts.jsonl --cache-dir artifacts/reference_cache \
  --out artifacts/sdbs/sdbs_all_928_case.jsonl \
  --audit-out artifacts/sdbs/sdbs_all_928_case.audit.jsonl
```

### 4. Generate candidates and calculate SDBS metrics

Generate 20 candidates per SDBS query with the trained adapter, then select one structure per compound with the spectral verifier.

```bash
python code/scripts/vllm_generate_sdbs.py \
  --input artifacts/sdbs/sdbs_all_928_case.jsonl \
  --base models/Qwen3-32B --adapter adapters/specrag-qwen3-32b \
  --profile candidate --k 20 --output-dir artifacts/sdbs/all_specrag

python code/scripts/evaluate_sdbs_predictions.py \
  --predictions artifacts/sdbs/all_specrag/generated_predictions.jsonl \
  --selected-out artifacts/sdbs/all_specrag/selected_predictions.jsonl \
  --summary-out artifacts/sdbs/all_specrag/metrics.json \
  --method specrag --modality all \
  --train-file data/msd/train_prompts.jsonl --cache-dir artifacts/reference_cache
```

In `artifacts/sdbs/all_specrag/`, `selected_predictions.jsonl` contains the chosen structure and retrieval audit for each compound. `metrics.json` contains the seven aggregate metrics reported above.
