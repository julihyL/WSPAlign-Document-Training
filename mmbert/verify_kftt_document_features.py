#!/usr/bin/env python3
"""Validate every document QA before starting GPU training."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--project-dir', default='wspalign')
    parser.add_argument('--tokenizer', default='jhu-clsp/mmBERT-base')
    parser.add_argument('--max-seq-length', type=int, default=2048)
    parser.add_argument('--max-query-length', type=int, default=1200)
    args = parser.parse_args()
    os.environ['WSPALIGN_PREWINDOWED'] = '1'
    sys.path.insert(0, str(Path(args.project_dir).resolve()))
    from transformers import AutoTokenizer
    from utils_document import MySquadProcessor
    from squad_utils_document import squad_convert_example_to_features
    from tqdm import tqdm
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    with open(args.input, encoding='utf-8') as source:
        data = json.load(source)['data']
    raw = Counter()
    for entry in data:
        for paragraph in entry['paragraphs']:
            raw[paragraph.get('lang', 'UNK')] += len(paragraph['qas'])
    examples = MySquadProcessor(tokenizer)._create_examples(data, 'train')
    loaded = Counter(e.lang for e in examples)
    if raw != loaded:
        raise RuntimeError(f'QA count mismatch: raw={raw}, loaded={loaded}')
    features = Counter()
    maximum = 0
    for example in tqdm(examples, desc='Validating native document features'):
        result = squad_convert_example_to_features(
            example, args.max_seq_length, 512, args.max_query_length,
            'max_length', True, tokenizer,
        )
        if len(result) != 1:
            raise RuntimeError(f'{example.qas_id}: expected exactly one feature')
        feature = result[0]
        if not example.is_impossible:
            if feature.start_position == feature.cls_index or feature.end_position == feature.cls_index:
                raise RuntimeError(f'{example.qas_id}: positive answer mapped to null')
            if feature.p_mask[feature.start_position] or feature.p_mask[feature.end_position]:
                raise RuntimeError(f'{example.qas_id}: answer token masked out')
        if len(feature.input_ids) != args.max_seq_length:
            raise RuntimeError('Unexpected padded sequence length')
        native = tokenizer(example.question_text, example.context_text, truncation=False)['input_ids']
        if feature.input_ids[:len(native)] != native or sum(feature.attention_mask) != len(native):
            raise RuntimeError(f'{example.qas_id}: input differs from native full-text encoding')
        maximum = max(maximum, len(native))
        features[example.lang] += 1
    if features != raw:
        raise RuntimeError('Feature counts differ from original QA counts')
    print(json.dumps({'raw_qas': dict(raw), 'loaded_qas': dict(loaded),
                      'features': dict(features), 'total': sum(features.values()),
                      'maximum_input_tokens': maximum, 'status': 'passed'}, indent=2))


if __name__ == '__main__':
    main()
