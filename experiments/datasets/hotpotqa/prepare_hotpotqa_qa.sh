#!/usr/bin/env bash

set -euo pipefail


STORAGE_DATA=/home/nishida/storage/projects/kapipe/experiments/datasets


# Results:
#   - STORAGE_DATA/hotpotqa/qa/{train,dev}.json
#   - STORAGE_DATA/hotpotqa/qa/{train,dev}.gold_passages.json
#   - STORAGE_DATA/hotpotqa/qa/{train,dev}.gold_passages_at_sentence_level.json
#   - STORAGE_DATA/hotpotqa/qa/{train,dev}.gold_passages_with_distractors.json
python prepare_hotpotqa_qa.py \
    --output_dir "${STORAGE_DATA}/hotpotqa/qa"
