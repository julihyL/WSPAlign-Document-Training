#!/usr/bin/env python3
"""Convert KFTT word alignments into overlapping document-context QA windows.

Each japanese-NNN.txt / english-NNN.txt / align-NNN.txt triplet is one article.
Alignment links must be zero-based Japanese-to-English word indices per line.
Only ASCII spaces separate original alignment units; full-width spaces survive.
Output is SQuAD-style WSPAlign JSON with character-exclusive answer_end.

This builds supervised windows using known sentence-pair boundaries. It does
not add cross-sentence gold links or claim sentence-alignment-free inference.
Use explicit document lists when a directory contains more than one split.

Defaults: two directions, one overlapping sentence pair, positive QAs only,
skip non-contiguous target links, retain overlap QAs in every containing window.
Whole-text context tokenization is the default and is checked for every QA.
An optional legacy mode checks the supplied WSPAlign helper algorithm too.
Training must use the same context tokenization policy or validate its actual
feature lengths separately before using this data.

Dependencies: transformers and tokenizer dependencies. No PyTorch is needed.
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


def read_article(ja_path, en_path, alignment_path):
    """Validate every source row and link before constructing any window."""
    files = [p.read_text(encoding='utf-8-sig').splitlines()
             for p in (ja_path, en_path, alignment_path)]
    if len({len(lines) for lines in files}) != 1:
        raise ValueError(f'Unequal line counts for {ja_path.name}')
    sentences = []
    ja_offset = en_offset = 0
    for number, (ja, en, alignment) in enumerate(zip(*files), 1):
        ja_units = [t for t in ja.split(' ') if t != '']
        en_units = [t for t in en.split(' ') if t != '']
        if not ja_units or not en_units:
            raise ValueError(f'Empty sentence at {ja_path.name}:{number}')
        if '¶' in ja or '¶' in en:
            raise ValueError(f'Literal query marker in original text: {ja_path.name}:{number}')
        links = set()
        for item in alignment.split():
            match = re.fullmatch(r'(\d+)-(\d+)', item)
            if not match:
                raise ValueError(f'Invalid link {item!r} at {alignment_path.name}:{number}')
            x, y = map(int, match.groups())
            if x >= len(ja_units) or y >= len(en_units):
                raise ValueError(f'Out-of-bounds link {item} at {alignment_path.name}:{number}')
            links.add((x, y))
        sentences.append({'ja':ja_units, 'en':en_units, 'links':sorted(links),
                          'ja_offset':ja_offset, 'en_offset':en_offset,
                          'original_line':number})
        ja_offset += len(ja_units)
        en_offset += len(en_units)
    if not sentences:
        raise ValueError(f'Empty article: {ja_path}')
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
    parser.add_argument('--ja-pattern', default='japanese-{id}.txt')
    parser.add_argument('--en-pattern', default='english-{id}.txt')
    parser.add_argument('--alignment-pattern', default='align-{id}.txt')
    parser.add_argument('--tokenizer', default='jhu-clsp/mmBERT-base')
    parser.add_argument('--max-seq-length', type=int, default=2048)
    parser.add_argument('--max-query-length', type=int,
                        help='Optional query budget; otherwise use max-seq-length minus special tokens and 1')
    parser.add_argument('--overlap-sentences', type=int, default=1)
    parser.add_argument('--directions', choices=['both','ja-en','en-ja'], default='both')
    parser.add_argument('--separator', choices=['newline','space'], default='newline')
    parser.add_argument('--context-tokenization', choices=['whole-text','legacy'], default='whole-text',
                        help='Whole-text is tokenizer-native; legacy additionally requires the supplied old ja/en helpers')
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
    ja_files = discover(root, args.ja_pattern)
    en_files = discover(root, args.en_pattern)
    alignment_files = discover(root, args.alignment_pattern)
    available = set(ja_files) | set(en_files) | set(alignment_files)
    documents = sorted(set(args.documents) if args.documents is not None else available)
    if not documents:
        raise ValueError('No document triplets found')
    for doc in documents:
        if not all(doc in files for files in (ja_files,en_files,alignment_files)):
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
    directions = [('ja','en'),('en','ja')] if args.directions=='both' else [tuple(args.directions.split('-'))]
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
        # The old Japanese helper cannot reliably reconstruct modern tokenizer strings.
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
        elif lang == 'ja':
            pieces = special_handle(tokenizer.tokenize(text), text)
            units = []
            offset = 0
            for piece in pieces:
                units.append(text[offset:offset+len(piece)])
                offset += len(piece)
            if offset != len(text):
                raise ValueError('Japanese helper segmentation cannot reconstruct the text. '
                                 'Check MySquadProcessor language routing before conversion.')
        else:
            raise ValueError(f'Unsupported language: {lang}')
        legacy = sum(unit_token_count(unit, lang not in WHITESPACE_LANGS) for unit in units)
        return max(token_count(text),legacy), legacy

    def shorten_training_qa(question, context, answers):
        # Gold-assisted cropping is restricted to supervised training.
        def word_bounds(text, begin, end):
            spans = [(m.start(), m.end()) for m in re.finditer(r'[^ \t\r\n]+', text)]
            ids = [i for i, (l, r) in enumerate(spans) if r > begin and l < end]
            if not ids:
                raise ValueError('Required anchor has no alignment units')
            return spans, ids[0], ids[-1] + 1

        qs, qlo, qhi = word_bounds(question, question.index('¶'), question.rindex('¶') + 1)
        if not answers:
            raise ValueError('Oversized unanswerable training QA needs an explicit crop policy')
        cs, clo, chi = word_bounds(context, min(a['answer_start'] for a in answers),
                                  max(a['answer_start'] + len(a['text']) for a in answers))
        bounds = [qlo, qhi, clo, chi]

        def values(b):
            q = question[qs[b[0]][0]:qs[b[1]-1][1]]
            c = context[cs[b[2]][0]:cs[b[3]-1][1]]
            qlen = token_count(q)
            total = len(tokenizer(q, c, truncation=False)['input_ids'])
            return q, c, qlen, total

        q, c, qlen, total = values(bounds)
        if qlen > query_limit or total > args.max_seq_length:
            raise ValueError('Marked word and gold answer alone exceed the token budget')
        # Add neighboring whole alignment units while the native pair still fits.
        while True:
            progressed = False
            for edge, step, limit in ((0,-1,0),(1,1,len(qs)),(2,-1,0),(3,1,len(cs))):
                if bounds[edge] == limit:
                    continue
                proposal = bounds.copy()
                proposal[edge] += step
                nq, nc, nqlen, ntotal = values(proposal)
                if nqlen <= query_limit and ntotal <= args.max_seq_length:
                    bounds = proposal
                    q, c, qlen, total = nq, nc, nqlen, ntotal
                    progressed = True
            if not progressed:
                break
        offset = cs[bounds[2]][0]
        rebased = []
        for answer in answers:
            a = dict(answer)
            a['answer_start'] -= offset
            a['answer_end'] = a['answer_start'] + len(a['text'])
            if c[a['answer_start']:a['answer_end']] != a['text']:
                raise ValueError('Cropped answer mapping is invalid')
            rebased.append(a)
        return q, c, rebased, qlen, total

    def build_window(article, start, end, doc, window_index):
        subset = article[start:end]
        texts, spans, context_lengths, legacy_lengths = {}, {}, {}, {}
        for lang in ('ja','en'):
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
                    x,y = (x,y) if source_lang=='ja' else (y,x)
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
                oversized = qlen > query_limit or total > args.max_seq_length
                if oversized and (end - start != 1 or args.split != 'train' or args.context_tokenization != 'whole-text'):
                    return None
                source_global = subset[0][source_lang+'_offset']+source_index
                qid = f'kftt_{args.split}_doc{doc:03d}_w{window_index:04d}_{source_lang}-{target_lang}_word{source_global}'
                answers = []
                if target_indices:
                    answer_start = spans[target_lang][target_indices[0]][0]
                    answer_end = spans[target_lang][target_indices[-1]][1]
                    answer = texts[target_lang][answer_start:answer_end]
                    assert answer and answer_end-answer_start == len(answer)
                    answers = [{'text':answer,'answer_start':answer_start,'answer_end':answer_end}]
                qa = {'id':qid,'question':question,'answers':answers,'is_impossible':not bool(answers)}
                if oversized:
                    short_q, short_c, short_answers, qlen, total = shorten_training_qa(question, texts[target_lang], answers)
                    qa.update(question=short_q, answers=short_answers)
                    paragraphs.append({'context':short_c,'lang':target_lang,'qas':[qa]})
                    local_counts['oversized_sentence_qa_crops'] += 1
                else:
                    qas.append(qa)
                largest_query,largest_total = max(largest_query,qlen),max(largest_total,total)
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
        return {'title':f'kftt_{args.split}_doc{doc:03d}_w{window_index:04d}','paragraphs':paragraphs}, {
            'document_id':doc,'window_index':window_index,'sentence_start_0based':start,
            'sentence_end_exclusive':end,'sentence_lines_1based':[s['original_line'] for s in subset],
            'ja_word_document_start':subset[0]['ja_offset'],'en_word_document_start':subset[0]['en_offset'],
            'ja_word_count':len(spans['ja']),'en_word_count':len(spans['en']),
            'whole_text_tokens':{lang:token_count(texts[lang]) for lang in ('ja','en')},
            'legacy_context_tokens':legacy_lengths,'max_query_tokens':largest_query,
            'max_pair_tokens_upper_bound':largest_total,'qa_mapping':qa_metadata}, local_counts

    # Temporary outputs are promoted only after successful conversion.
    temp_json, temp_map, temp_report = [p.with_name(p.name+'.partial') for p in outputs]
    try:
        with temp_json.open('w',encoding='utf-8') as handle, temp_map.open('w',encoding='utf-8') as mapping:
            handle.write('{"version":"v2.0","data":[\n')
            first = True
            for doc in documents:
                article = read_article(ja_files[doc],en_files[doc],alignment_files[doc])
                counts['original_sentence_pairs'] += len(article)
                counts['original_alignment_links'] += sum(len(s['links']) for s in article)
                start,window_index = 0,0
                article_windows = []
                while start < len(article):
                    # Use inexpensive unmarked lengths for initial packing; exact QA checks follow.
                    end = start
                    while end < len(article):
                        subset = article[start:end+1]
                        tja,_ = render(subset,'ja',separator)
                        ten,_ = render(subset,'en',separator)
                        size = token_count(tja)+token_count(ten)+special+args.marker_reserve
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
                    # Keep the requested overlap whenever forward progress is possible.
                    actual_overlap = min(args.overlap_sentences, end - start - 1)
                    start = end - actual_overlap
                article_reports.append({'document_id':doc,'sentence_pairs':len(article),'windows':article_windows})
                print(f'Article {doc}: {len(article)} sentence pairs -> {window_index} windows',flush=True)
            handle.write('\n]}\n')
        counts['documents'] = len(documents)
        counts['unique_source_word_queries'] = len(unique_sources)
        counts['repeated_source_word_query_occurrences'] = counts['qa_records']-len(unique_sources)
        input_hashes = {str(files[doc]):hashlib.sha256(files[doc].read_bytes()).hexdigest()
                        for doc in documents for files in (ja_files,en_files,alignment_files)}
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
