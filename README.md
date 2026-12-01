# WSPAlign-Document-Training

Training code accompanying the master's thesis:

**Extending WSPAlign to Documents: Effects of Input Length and Search Strategy on Word Alignment**

University of Zurich (UZH), 2026

## 1. Overview

This repository contains the training, data preparation, and analysis
code developed and used for the experiments in the thesis.

The implementation is based on WSPAlign, a span-prediction approach
to word alignment. The thesis extends this approach to document-level
word alignment and investigates the effects of encoder choice,
weakly supervised pre-training, supervised fine-tuning, and input
sequence length.

Three encoders are considered:

- XLM-RoBERTa (XLM-R)
- ModernBERT
- mmBERT

The inference and evaluation implementations, including sentence-assisted
and full-document search, are maintained in a separate repository,
WSPAlign-Document-Inference.

## 2. Repository Structure

```text
WSPAlign-Document-Training/
├── xlmr/
│   ├── wspalign/
│   ├── Training and checkpoint evaluation scripts
│   └── requirements.txt
├── modernbert/
│   ├── wspalign/
│   ├── legacy/
│   ├── Training and checkpoint evaluation scripts
│   ├── requirements_ModernBert.txt
│   ├── requirements-lock.txt
│   └── environment.txt
├── mmbert/
│   ├── wspalign/
│   ├── legacy/
│   ├── patches/
│   ├── pseudodoc/
│   │   ├── build_wiki_pseudodocs.py
│   │   └── train_wiki_pseudodoc2048.sh
│   ├── Data preparation scripts
│   ├── Training scripts
│   ├── requirements_mmbert.txt
│   ├── requirements-lock.txt
│   └── environment.txt
├── analysis/
├── LICENSE.txt
└── README.md
```

The implementations are organized by encoder to preserve the
experimental configurations and their corresponding training code.

## 3. XLM-R and ModernBERT Experiments

The `xlmr/` and `modernbert/` directories contain the implementations
used for the initial encoder experiments and training comparisons.

The scripts cover different training data sizes, input sequence
lengths, learning rates, and training durations.

### XLM-R

| File | Description |
| --- | --- |
| `pretrain_original_384_10pct_2gpu.sh` | Pre-training with a subset of the training data |
| `pretrain_xlmr_384_full_1epoch.sh` | Pre-training with the full training dataset |
| `evaluate_checkpoint_trend_xlmr.sh` | Evaluation of intermediate checkpoints |

### ModernBERT

| File | Description |
| --- | --- |
| `create_small_dataset.py` | Construction of smaller training datasets |
| `create_small_dataset.sh` | Dataset construction launcher |
| `pretrain_modernbert.sh` | Initial ModernBERT training |
| `pretrain_modernbert_384_2gpu.sh` | Training with a 384-token input limit |
| `pretrain_modernbert_384_10pct_2gpu.sh` | Subset training with a 384-token input limit |
| `pretrain_modernbert_1024_1gpu.sh` | Training with a 1,024-token input limit |
| `pretrain_modernbert_1024_10pct_2gpu.sh` | Subset training with a 1,024-token input limit |
| `pretrain_384_full_2gpu.sh` | Configurable full-dataset training and learning rate experiments |
| `evaluate_checkpoint_trend_modernbert.sh` | ModernBERT checkpoint evaluation |
| `evaluate_checkpoint_trend_bert.sh` | Additional checkpoint evaluation |

The ModernBERT directory also contains an earlier version of
`run_spanpred.py` under `legacy/`. This version is retained to document
the implementation preceding the later changes to training progress
tracking, evaluation, and logging.

## 4. mmBERT Weakly Supervised Pre-training

The mmBERT implementation uses the multilingual encoder
`jhu-clsp/mmBERT-base`.

Weakly supervised pre-training follows the WSPAlign span-prediction
formulation and uses the multilingual Wikipedia training data
provided by the original WSPAlign project.

The main training launcher is:

```text
mmbert/pretrain_mmbert_384_2gpu.sh
```

The principal mmBERT pre-training configurations discussed in the
thesis are summarized below.

| Parameter | Value |
| --- | --- |
| Encoder | jhu-clsp/mmBERT-base |
| Maximum input length | 384 |
| Learning rate | 3e-6 |
| Per-GPU training batch size | 4 |
| Gradient accumulation steps | 16 |
| Number of GPUs | 2 |
| Training duration | 1 and 3 epochs |
| Random seed | 42 |

The two checkpoints are referred to in the thesis as
`mmBERT-1epoch` and `mmBERT-3epoch`.

The training launcher supports configurable experimental parameters.
Its default values do not necessarily correspond to every experiment
reported in the thesis.

### 4.1 Long-context Weakly Supervised Training with Pseudo-documents

The thesis also reports an exploratory long-context weakly supervised
training experiment using pseudo-documents constructed from the original
WSPAlign Wikipedia training data. Shorter bilingual text pairs are packed
into longer training examples with a target input budget of 2,048 tokens.
Training continues from the mmBERT-1epoch checkpoint.

The corresponding scripts are provided in `mmbert/pseudodoc/`.

| File | Description |
| --- | --- |
| `build_wiki_pseudodocs.py` | Construction of pseudo-document training examples |
| `train_wiki_pseudodoc2048.sh` | Launcher for continued weakly supervised training with 2,048-token inputs |

These scripts are included to document the exploratory experiment reported
in the thesis. The generated pseudo-document dataset, training logs, and
model checkpoints are distributed separately or excluded from this source
code release. The launcher retains its original server configuration.

## 5. Document-Level Supervised Fine-tuning

The `mmbert/` directory contains the main document-level training
implementation.

The model is initialized from the weakly supervised mmBERT checkpoint
and fine-tuned on manually annotated word alignment data.

### 5.1 Datasets

Two bilingual word alignment datasets are used.

| Dataset | Training documents | Test documents |
| --- | --- | --- |
| Romanian-English (Ro-En) | 1, 2, 3, 4, 7, 8, 9, 10 | 5, 6 |
| Japanese-English (KFTT) | 1-8 | 9-15 |

The document preparation scripts convert bilingual documents and
word alignment annotations into span-prediction training examples.

| File | Description |
| --- | --- |
| `prepare_roen_document_qa.py` | Romanian-English document-level training data preparation |
| `prepare_kftt_document_qa.py` | Japanese-English document-level training data preparation |
| `verify_kftt_document_features.py` | Validation of prepared KFTT training features |

The preparation procedure supports configurable input lengths,
overlapping sentence windows, and both alignment directions.

### 5.2 Document Training Implementation

The document-level implementation is separated from the original
short-context training implementation.

| File | Description |
| --- | --- |
| `wspalign/run_spanpred.py` | Short-context training entry point |
| `wspalign/run_spanpred_document.py` | Document training with DataParallel |
| `wspalign/run_spanpred_document_ddp.py` | Document training with DistributedDataParallel |
| `wspalign/utils_document.py` | Document-level data loading and feature handling |
| `wspalign/squad_utils_document.py` | Document-level feature conversion and span handling |
| `wspalign/utils.py` | Shared short-context utilities |
| `wspalign/squad_utils.py` | Short-context feature conversion |
| `wspalign/squad_metrics.py` | Span-prediction evaluation metrics |

The document-specific implementation supports pre-windowed training
examples and uses tokenizer offset information to handle span
boundaries. It also includes checks for invalid answer spans and
input length constraints.

### 5.3 Training Launchers

| File | Description |
| --- | --- |
| `finetune_mmbert_roen_doc_resplit.sh` | Ro-En training with the final document split |
| `finetune_mmbert_kftt_document.sh` | Document training using DataParallel |
| `finetune_mmbert_kftt_document_ddp.sh` | Document training using DistributedDataParallel |

Despite its filename, the DDP launcher supports configurable training
data paths and can be used for both language pairs.

The principal document-level fine-tuning configuration is:

| Parameter | Value |
| --- | --- |
| Initial checkpoint | mmBERT-1epoch |
| Maximum input length | 2,048 |
| Learning rate | 3e-6 |
| Training duration | 1 epoch |
| Per-GPU training batch size | 1 |
| Gradient accumulation steps | 8 |
| Number of GPUs | 2 |
| Random seed | 42 |

Additional document training experiments use input limits of
384 and 4,096 tokens.

The training input length and inference input length are independently
configurable. Inference configurations are documented in the separate
inference and evaluation repository.

## 6. Historical Implementations

Selected historical implementations are retained because the code
evolved during the experimental process.

### KFTT Data Preparation

The `mmbert/legacy/` directory contains:

- `prepare_kftt_document_qa_before_overlap_fix.py`
- `prepare_kftt_document_qa_before_short_sentence.py`

These files preserve the data preparation implementations before
changes to overlapping sentence windows and the handling of
oversized single-sentence training examples.

The latest implementation includes a training-only procedure for
shortening oversized single-sentence examples around the marked
query and annotated answer span.

This procedure uses gold answer information during supervised
training data preparation and is not an inference procedure.

### Historical Patches

The `mmbert/patches/` directory contains:

- `patch_prewindowed_training.py`
- `patch_kftt_short_sentence.py`

These scripts document implementation changes made during development.
They are retained for reference and are not intended to be applied
again as part of the standard training workflow.

The exact association between every historical preprocessing version
and every saved checkpoint has not been independently reconstructed.

## 7. Analysis and Visualization

The `analysis/` directory contains scripts for training data analysis,
checkpoint evaluation analysis, and visualization.

| File | Description |
| --- | --- |
| `measure_lengths.py` | Input length measurement |
| `analyze_training_length.py` | Training example length analysis |
| `plot_checkpoint_trend.py` | Visualization of checkpoint evaluation trends |
| `recalculate_prediction_trend.py` | Recalculation of checkpoint prediction metrics |

Generated statistics, figures, evaluation outputs, and training logs
are not included in this repository.

## 8. Software Environments

The original dependency specifications are retained alongside
environment snapshots where available.

| Dependency | ModernBERT | mmBERT |
| --- | --- | --- |
| Python | 3.11.2 | 3.13.13 |
| PyTorch | 2.6.0+cu124 | 2.7.1 |
| CUDA build | 12.4 | 12.6 |
| Transformers | 5.14.1 | 5.14.1 |
| Tokenizers | 0.22.2 | 0.22.2 |
| NumPy | 2.4.6 | 2.5.4 |
| SentencePiece | 0.2.2 | 0.2.2 |
| TensorBoardX | 2.6.5 | 2.6.5 |

The `requirements-lock.txt` and `environment.txt` files record the
software environments available on the training server at the time
of repository preparation.

They are environment snapshots rather than independently verified
historical environments for every individual experiment.

For XLM-R, the original WSPAlign dependency specification is retained.
The exact historical training environment could not be recovered.

## 9. Model Checkpoints

The weakly supervised mmBERT checkpoint used to initialize the
document-level fine-tuning experiments is available on Hugging Face:

- [WSPAlign-mmBERT-384-1epoch-lr3e-6](https://huggingface.co/JulianaLuo/WSPAlign-mmBERT-384-1epoch-lr3e-6)

Model weights are distributed separately from the source code.

## 10. Repository Scope and Reproducibility Notes

This repository is a source code release accompanying the thesis.

It contains the selected training implementations, data preparation
scripts, experimental launchers, and analysis scripts.

The following materials are not included:

- Training and evaluation datasets
- Model weights and intermediate checkpoints
- Generated training examples
- Training logs and TensorBoard event files
- Cached features and generated predictions
- Virtual environments

Some scripts retain paths and configurations from the original
training server. These paths may need to be adapted when running
the code in a different environment.

The main training source files have undergone syntax checks. A complete
end-to-end reproduction of all historical experiments using the
reorganized repository has not been performed.

## 11. Acknowledgements and License

This work builds on the original WSPAlign implementation by
Qiyu Wu and collaborators.

The original project documentation is retained as
`README_original.md` in the corresponding encoder directories.

The original license is provided in `LICENSE.txt`.
