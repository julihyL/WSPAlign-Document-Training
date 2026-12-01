#!/usr/bin/env python3
"""Convert NAACL 2003 Romanian-English articles into WSPAlign document QA.
Input root contains test/test.N.r, test/test.N.e and answers/test.wa.nonullalign.
Original whitespace token units and one-based gold indices are preserved/mapped.
Each file pair is one article; select articles explicitly before window packing.
Defaults match the KFTT training converter: both directions, one-sentence overlap,
positive QAs only, skip noncontiguous targets, whole-text tokenizer length checks.
Requires transformers and the selected tokenizer; no PyTorch required.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys

WHITESPACE_LANGS = {'en', 'fr', 'de', 'ro', 'UNK'}
PREFIX_CLASSES = {'RobertaTokenizer','LongformerTokenizer','BartTokenizer',
                  'RobertaTokenizerFast','LongformerTokenizerFast','BartTokenizerFast'}


def special_handle(tokens, text):
    """Reproduce the supplied SentencePiece whitespace-marker correction."""
    tokens = list(tokens)
    if not tokens or not text:
        return tokens
    if '\u2581' in tokens[0] and not text.startswith(' '):
        if tokens[0] == '\u2581':
            del tokens[0]
        elif tokens[0].startswith('\u2581'):
            tokens[0] = tokens[0][1:]
        else:
            raise ValueError('Unexpected SentencePiece marker')
    if not tokens:
        return tokens
    tokens = [t.replace('\u2581', ' ') for t in tokens]
    tail = text
    while tail and tail[-1] == ' ':
        tokens[-1] += ' '
        tail = tail[:-1]
    return tokens


def discover(root, pattern):
    if pattern.count('{id}') != 1:
        raise ValueError('Each filename pattern needs exactly one {id}')
    left, right = pattern.split('{id}')
    regex = re.compile(re.escape(left) + r'(\d+)' + re.escape(right))
    result = {}
    for path in root.glob(pattern.replace('{id}', '*')):
        match = regex.fullmatch(path.relative_to(root).as_posix())
        if match and path.is_file():
            number = int(match[1])
            if number in result:
                raise ValueError(f'Duplicate document ID {number}: {path}')
            result[number] = path
    return result


def read_article(ro_path, en_path, alignment_path):
    def read_side(path):
        records = []
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            match = re.fullmatch(r'<s snum=(\d+)>\s*(.*?)\s*</s>', line.strip())
            if not match:
                raise ValueError(f'Invalid sentence markup: {path}: {line!r}')
            words = match[2].split()
            if not words or any('¶' in w for w in words):
                raise ValueError(f'Empty sentence or reserved marker: {path}: {match[1]}')
            records.append((int(match[1]), words))
        return records
    ro, en = read_side(ro_path), read_side(en_path)
    if not ro or [i for i,_ in ro] != [i for i,_ in en]:
        raise ValueError(f'Sentence IDs do not match: {ro_path}, {en_path}')
    if len({i for i,_ in ro}) != len(ro):
        raise ValueError(f'Duplicate sentence IDs: {ro_path}')
    annotations = {}
    for line in alignment_path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 4 or fields[3] not in ('S','P'):
            raise ValueError(f'Invalid alignment line: {line!r}')
        sid, x, y = map(int, fields[:3])
        if x < 0 or y < 0:
            raise ValueError(f'Negative alignment position: {line!r}')
        if x and y:
            annotations.setdefault(sid,set()).add((x-1,y-1))
    sentences = []
    ro_offset = en_offset = 0
    for number, ((sid, rw), (_, ew)) in enumerate(zip(ro,en),1):
        links = sorted(annotations.get(sid,()))
        if any(x >= len(rw) or y >= len(ew) for x,y in links):
            raise ValueError(f'Out-of-bounds alignment for sentence {sid}')
        sentences.append({'ro':rw,'en':ew,'links':links,
                          'ro_offset':ro_offset,'en_offset':en_offset,
                          'original_line':number,'sentence_id':sid})
        ro_offset += len(rw)
        en_offset += len(ew)
    return sentences


def render(sentences, lang, separator):
    """Return text and exact character spans for each original alignment unit."""
    chunks, spans = [], []
    offset = 0
    for index, sentence in enumerate(sentences):
        if index:
            chunks.append(separator)
            offset += len(separator)
        for word_index, word in enumerate(sentence[lang]):
            if word_index:
                chunks.append(' ')
                offset += 1
            start = offset
            chunks.append(word)
            offset += len(word)
            spans.append((start, offset))
    return ''.join(chunks), spans


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--split', required=True, choices=['train','dev','test'])
    parser.add_argument('--documents', nargs='+', type=int,
                        help='Explicit article IDs; omit only for a single-split directory')
    parser.add_argument('--ro-pattern', default='test/test.{id}.r')
    parser.add_argument('--en-pattern', default='test/test.{id}.e')
    parser.add_argument('--alignment-file', default='answers/test.wa.nonullalign')
    parser.add_argument('--tokenizer', default='jhu-clsp/mmBERT-base')
    parser.add_argument('--max-seq-length', type=int, default=2048)
    parser.add_argument('--max-query-length', type=int,
                        help='Optional query budget; otherwise use max-seq-length minus special tokens and 1')
    parser.add_argument('--overlap-sentences', type=int, default=1)
    parser.add_argument('--directions', choices=['both','ro-en','en-ro'], default='both')
    parser.add_argument('--separator', choices=['newline','space'], default='newline')
    parser.add_argument('--context-tokenization', choices=['whole-text','legacy'], default='whole-text',
                        help='Whole-text is tokenizer-native; legacy additionally requires the supplied old ro/en helpers')
    parser.add_argument('--marker-reserve', type=int, default=16,
                        help='Initial packing margin only; every final marked QA is checked exactly')
    parser.add_argument('--include-unaligned', action='store_true',
                        help='Treat source units with no annotated links as unanswerable; off by default')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.max_seq_length < 16 or args.overlap_sentences < 0 or args.marker_reserve < 0:
        parser.error('Invalid sequence length, overlap, or reserve')
    if args.max_query_length is not None and args.max_query_length < 1:
        parser.error('max-query-length must be positive')
    return args


def main():
    args = parse_args()
    root, out = Path(args.input_dir), Path(args.output_dir)
    ro_files = discover(root, args.ro_pattern)
    en_files = discover(root, args.en_pattern)
    alignment_path = root / args.alignment_file
    if not alignment_path.is_file():
        raise FileNotFoundError(alignment_path)
    alignment_files = {doc: alignment_path for doc in set(ro_files) | set(en_files)}
    available = set(ro_files) | set(en_files) | set(alignment_files)
    documents = sorted(set(args.documents) if args.documents is not None else available)
    if not documents:
        raise ValueError('No document triplets found')
    for doc in documents:
        if not all(doc in files for files in (ro_files,en_files,alignment_files)):
            raise ValueError(f'Incomplete article {doc}. Supply all three files or select --documents explicitly.')
    out.mkdir(parents=True, exist_ok=True)
    outputs = [out/f'{args.split}.json', out/f'{args.split}.windows.jsonl', out/f'{args.split}.report.json']
    if not args.overwrite and any(path.exists() for path in outputs):
        raise FileExistsError('Output exists. Use a new output directory or --overwrite.')
    os.environ['USE_TORCH'] = '0'
    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True,
                                             local_files_only=args.local_files_only)
    tokenizer.model_max_length = 10**12
    special = tokenizer.num_special_tokens_to_add(pair=True)
    query_limit = args.max_query_length or (args.max_seq_length-special-1)
    separator = '\n' if args.separator == 'newline' else ' '
    directions = [('ro','en'),('en','ro')] if args.directions=='both' else [tuple(args.directions.split('-'))]
    counts, lengths = Counter(), Counter()
    article_reports = []
    unique_sources = set()

    @lru_cache(maxsize=100000)
    def unit_token_count(unit, nonwhitespace):
        kwargs = {'add_prefix_space':True} if type(tokenizer).__name__ in PREFIX_CLASSES else {}
        pieces = tokenizer.tokenize(unit, **kwargs)
        if nonwhitespace and any('\u2581' in token for token in pieces):
            pieces = special_handle(pieces, unit)
        return len(pieces)

    def token_count(text):
        return len(tokenizer.encode(text,add_special_tokens=False,truncation=False))

    def conservative_context_length(text, lang):
        # The old Romanian helper cannot reliably reconstruct modern tokenizer strings.
        # Use native encoding unless legacy preprocessing is explicitly requested.
        whole_length = token_count(text)
        if args.context_tokenization == 'whole-text':
            return whole_length, None
        # Match the supplied legacy helper routing without importing training code.
        if lang in WHITESPACE_LANGS:
            units = []
            previous_whitespace = True
            for char in text:
                if char in (' ','\t','\r','\n','\u202f'):
                    previous_whitespace = True
                else:
                    if previous_whitespace:
                        units.append(char)
                    else:
                        units[-1] += char
                    previous_whitespace = False
        elif lang == 'ro':
            pieces = special_handle(tokenizer.tokenize(text), text)
            units = []
            offset = 0
            for piece in pieces:
                units.append(text[offset:offset+len(piece)])
                offset += len(piece)
            if offset != len(text):
                raise ValueError('Romanian helper segmentation cannot reconstruct the text. '
                                 'Check MySquadProcessor language routing before conversion.')
        else:
            raise ValueError(f'Unsupported language: {lang}')
        legacy = sum(unit_token_count(unit, lang not in WHITESPACE_LANGS) for unit in units)
        return max(token_count(text),legacy), legacy

    def build_window(article, start, end, doc, window_index):
        subset = article[start:end]
        texts, spans, context_lengths, legacy_lengths = {}, {}, {}, {}
        for lang in ('ro','en'):
            texts[lang], spans[lang] = render(subset,lang,separator)
            context_lengths[lang], legacy_lengths[lang] = conservative_context_length(texts[lang],lang)
        paragraphs = []
        local_counts = Counter()
        qa_metadata = []
        largest_query = largest_total = 0
        for source_lang,target_lang in directions:
            links = {}
            src_local_offset = tgt_local_offset = 0
            sentence_for_source = []
            for sent_index,sentence in enumerate(subset,start):
                for x,y in sentence['links']:
                    x,y = (x,y) if source_lang=='ro' else (y,x)
                    links.setdefault(src_local_offset+x,set()).add(tgt_local_offset+y)
                sentence_for_source.extend([sent_index]*len(sentence[source_lang]))
                src_local_offset += len(sentence[source_lang])
                tgt_local_offset += len(sentence[target_lang])
            qas = []
            for source_index,(left,right) in enumerate(spans[source_lang]):
                target_indices = sorted(links.get(source_index,()))
                if not target_indices and not args.include_unaligned:
                    local_counts['unaligned_source_units_not_emitted'] += 1
                    continue
                if target_indices and target_indices != list(range(target_indices[0],target_indices[-1]+1)):
                    # A single span cannot represent a discontinuous alignment faithfully.
                    local_counts['noncontiguous_source_units_skipped'] += 1
                    local_counts['noncontiguous_links_skipped'] += len(target_indices)
                    continue
                question = texts[source_lang][:left] + ' ¶ ' + texts[source_lang][left:right] + ' ¶ ' + texts[source_lang][right:]
                qlen = token_count(question)
                total = qlen + context_lengths[target_lang] + special
                largest_query,largest_total = max(largest_query,qlen),max(largest_total,total)
                if qlen > query_limit or total > args.max_seq_length:
                    return None
                source_global = subset[0][source_lang+'_offset']+source_index
                qid = f'roen_{args.split}_doc{doc:03d}_w{window_index:04d}_{source_lang}-{target_lang}_word{source_global}'
                answers = []
                if target_indices:
                    answer_start = spans[target_lang][target_indices[0]][0]
                    answer_end = spans[target_lang][target_indices[-1]][1]
                    answer = texts[target_lang][answer_start:answer_end]
                    assert answer and answer_end-answer_start == len(answer)
                    answers = [{'text':answer,'answer_start':answer_start,'answer_end':answer_end}]
                qa = {'id':qid,'question':question,'answers':answers,'is_impossible':not bool(answers)}
                qas.append(qa)
                qa_metadata.append({'id':qid,'direction':f'{source_lang}-{target_lang}',
                    'source_word_document_index':source_global,'source_sentence_index':sentence_for_source[source_index],
                    'target_word_document_indices':[subset[0][target_lang+'_offset']+i for i in target_indices],
                    'query_tokens':qlen,'pair_tokens_upper_bound':total})
                local_counts['qa_records'] += 1
                local_counts['positive_qa_records' if answers else 'unanswerable_qa_records'] += 1
            if qas:
                paragraphs.append({'context':texts[target_lang],'lang':target_lang,'qas':qas})
        if not paragraphs:
            raise ValueError(f'No representable QA labels in article {doc}, sentences {start+1}-{end}')
        return {'title':f'roen_{args.split}_doc{doc:03d}_w{window_index:04d}','paragraphs':paragraphs}, {
            'document_id':doc,'window_index':window_index,'sentence_start_0based':start,
            'sentence_end_exclusive':end,'sentence_lines_1based':[s['original_line'] for s in subset],
            'original_sentence_ids':[s['sentence_id'] for s in subset],
            'ro_word_document_start':subset[0]['ro_offset'],'en_word_document_start':subset[0]['en_offset'],
            'ro_word_count':len(spans['ro']),'en_word_count':len(spans['en']),
            'whole_text_tokens':{lang:token_count(texts[lang]) for lang in ('ro','en')},
            'legacy_context_tokens':legacy_lengths,'max_query_tokens':largest_query,
            'max_pair_tokens_upper_bound':largest_total,'qa_mapping':qa_metadata}, local_counts

    # Temporary outputs are promoted only after successful conversion.
    temp_json, temp_map, temp_report = [p.with_name(p.name+'.partial') for p in outputs]
    try:
        with temp_json.open('w',encoding='utf-8') as handle, temp_map.open('w',encoding='utf-8') as mapping:
            handle.write('{"version":"v2.0","data":[\n')
            first = True
            for doc in documents:
                article = read_article(ro_files[doc],en_files[doc],alignment_files[doc])
                counts['original_sentence_pairs'] += len(article)
                counts['original_alignment_links'] += sum(len(s['links']) for s in article)
                start,window_index = 0,0
                article_windows = []
                while start < len(article):
                    # Use inexpensive unmarked lengths for initial packing; exact QA checks follow.
                    end = start
                    while end < len(article):
                        subset = article[start:end+1]
                        tro,_ = render(subset,'ro',separator)
                        ten,_ = render(subset,'en',separator)
                        size = token_count(tro)+token_count(ten)+special+args.marker_reserve
                        if size > args.max_seq_length and end > start:
                            break
                        end += 1
                        if size > args.max_seq_length:
                            break
                    result = build_window(article,start,end,doc,window_index)
                    while result is None and end > start+1:
                        end -= 1
                        result = build_window(article,start,end,doc,window_index)
                    if result is None:
                        raise ValueError(f'Article {doc}, sentence {start+1}: even a single sentence pair '
                                         'exceeds max-seq-length or max-query-length. Increase the budget; no labels were truncated.')
                    item,meta,local_counts = result
                    if end < len(article) and end-start <= args.overlap_sentences:
                        raise ValueError(f'Article {doc}: window {start+1}-{end} is too short for '
                                         f'overlap={args.overlap_sentences}. Reduce overlap or increase the token budget.')
                    if not first:
                        handle.write(',\n')
                    json.dump(item,handle,ensure_ascii=False)
                    first = False
                    mapping.write(json.dumps(meta,ensure_ascii=False)+'\n')
                    counts.update(local_counts)
                    counts['windows'] += 1
                    counts['sentence_pair_occurrences_in_windows'] += end-start
                    lengths['max_query_tokens'] = max(lengths['max_query_tokens'],meta['max_query_tokens'])
                    lengths['max_pair_tokens_upper_bound'] = max(lengths['max_pair_tokens_upper_bound'],meta['max_pair_tokens_upper_bound'])
                    for entry in meta['qa_mapping']:
                        unique_sources.add((doc,entry['direction'],entry['source_word_document_index']))
                    article_windows.append({key:value for key,value in meta.items() if key!='qa_mapping'})
                    window_index += 1
                    if end == len(article):
                        break
                    start = end-args.overlap_sentences
                article_reports.append({'document_id':doc,'sentence_pairs':len(article),'windows':article_windows})
                print(f'Article {doc}: {len(article)} sentence pairs -> {window_index} windows',flush=True)
            handle.write('\n]}\n')
        counts['documents'] = len(documents)
        counts['unique_source_word_queries'] = len(unique_sources)
        counts['repeated_source_word_query_occurrences'] = counts['qa_records']-len(unique_sources)
        input_hashes = {str(files[doc]):hashlib.sha256(files[doc].read_bytes()).hexdigest()
                        for doc in documents for files in (ro_files,en_files,alignment_files)}
        report = {'arguments':vars(args),'document_ids':documents,'counts':dict(counts),
                  'observed_lengths':dict(lengths),'pair_special_tokens':special,
                  'tokenizer_class':type(tokenizer).__name__,'query_budget_used':query_limit,
                  'input_sha256':input_hashes,'articles':article_reports,
                  'notes':[
                      'Every QA is checked under the selected context-tokenization policy.',
                      'Whole-text mode does not certify lengths or answer mapping in an unchanged legacy training processor.',
                      'Run the actual training feature converter and check skipped examples and truncation before training.',
                      'Set training max_seq_length to the conversion budget and max_query_length at least to observed max_query_tokens.',
                      'Retain the original data split; do not mix article windows across train/dev/test.',
                      'Overlap duplicates supervision; this report counts repeated source-word queries.',
                      'Non-contiguous target alignments are skipped rather than filled with unaligned words.',
                      'Unaligned units are excluded by default because missing annotation need not mean no translation.',
                      'Training windows use known sentence alignment; no new cross-sentence gold links are created.',
                      'Prediction merging requires the document-coordinate mapping in the windows JSONL file.']}
        temp_report.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        for temporary,final in zip((temp_json,temp_map,temp_report),outputs):
            temporary.replace(final)
    except Exception:
        for path in (temp_json,temp_map,temp_report):
            path.unlink(missing_ok=True)
        raise
    print(json.dumps({'counts':dict(counts),'observed_lengths':dict(lengths)},indent=2))
    print(f'Training data: {outputs[0].resolve()}')
    print(f'Window mapping: {outputs[1].resolve()}')
    print(f'Conversion report: {outputs[2].resolve()}')


if __name__ == '__main__':
    main()
