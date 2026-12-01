Independent mmBERT KFTT document training

Extract this archive into /local/scratch/hualuo/mmbert.
It adds new files only and contains no utils.py, squad_utils.py or run_spanpred.py.
The existing modules remain available for previous experiments.

New entry point: wspalign/run_spanpred_document.py
Imports: utils_document.py -> squad_utils_document.py
New launcher: finetune_mmbert_kftt_document.sh
The launcher uses independent cache, logs and output paths per RUN_NAME.

The document preprocessing uses native fast-tokenizer offsets, keeps both
language directions, and rejects invalid gold spans or oversized inputs.
Queries are never truncated and prepared windows are never split again.
Sentence overlap remains exactly the overlap created in the input dataset.
doc_stride=512 is supplied for compatibility with the original CLI validation;
it is ignored by the document feature converter.

Validate before training:
python verify_kftt_document_features.py \
  --input data/kftt_document_qa_2048_overlap1_checked/train.json \
  --tokenizer jhu-clsp/mmBERT-base \
  --max-seq-length 2048 --max-query-length 1200

Expected counts for the previously described dataset:
English-context QAs: 16856; Japanese-context QAs: 14286; total: 31142.
The validator checks all actual input QAs rather than trusting those counts.

Train with two GPUs:
GPU_IDS=0,1 MAX_STEPS=-1 NUM_EPOCHS=1 \
INIT_MODEL=JulianaLuo/WSPAlign-mmBERT-384-1epoch-lr3e-6 \
bash finetune_mmbert_kftt_document.sh

INIT_MODEL may also be an existing local model directory.
For an explicit smoke test only, use MAX_STEPS=1 and a separate RUN_NAME.
The uploaded original training entry defaults max_steps to -1. This new entry
also changes the max_steps stopping comparison from > to >= so explicit limits
stop at exactly the requested optimizer step.

Model architecture, optimizer, DataParallel and checkpoint format otherwise
follow the uploaded training entry. No automatic development evaluation runs;
a development set disjoint from training articles should be prepared separately.
The launcher disables NCCL P2P and unsets allocator overrides, following the
configuration that passed the earlier two-GPU smoke test.

Checks performed:
- Python compilation of all new Python files.
- Bash syntax check of the launcher.
- AST check that new Python files do not import original utils/squad_utils.
- Native converter matches the previously tested implementation: 404 real
  KFTT word spans with the actual mmBERT tokenizer, plus synthetic budget tests.
The full generated training JSON and the tars CUDA environment are not available
in this workspace. Run the full validator and then a separate smoke test there.
External document-level AER reconstruction/deduplication is not changed here.
