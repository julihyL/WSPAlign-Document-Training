#!/usr/bin/env python3
"""Analyze training paragraph lengths and candidate bidirectional paragraph pairs.

Requires ijson and transformers, but no PyTorch or WSPAlign imports.
Pair-ID interpretation is a hypothesis tested against reciprocal text hashes.
Neither a matching pair ID nor a title proves original-document membership.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time

# Hypothesis based on IDs such as train6langs_22220910_0_1_0:
# <prefix>_<pair index>_<direction 1 or 2>_<annotation index>.
ID_PATTERN = re.compile(r'^(?P<pair>.+_\d+)_(?P<direction>[12])_(?P<annotation>\d+)$')
ARTICLE_HINTS = ('article', 'document', 'page', 'url', 'title', 'order', 'position', 'index')


def normalize(text):
    """Normalize whitespace only; retain punctuation, case, and Unicode forms."""
    return ' '.join(text.split())


def digest(text):
    return hashlib.sha256(normalize(text).encode('utf-8')).hexdigest()


def describe(hist):
    count = sum(hist.values())
    if not count:
        return {'count': 0}
    result = {'count': count, 'mean': sum(v*n for v,n in hist.items())/count,
              'min': min(hist), 'max': max(hist)}
    ordered = sorted(hist.items())
    for p in (50,90,95,99,99.9):
        cumulative = 0
        for value, frequency in ordered:
            cumulative += frequency
            if cumulative >= math.ceil(count*p/100):
                result[f'p{p}'] = value
                break
    return result


def iter_paragraphs(path, schema, metadata):
    """Stream paragraphs without loading an entire top-level data item."""
    import ijson
    from ijson.common import ObjectBuilder
    with open(path, 'rb') as handle:
        events = iter(ijson.parse(handle))
        item_title = None
        for prefix, event, value in events:
            if prefix == 'data.item' and event == 'start_map':
                item_title = None
            if event == 'map_key':
                schema[f'{prefix or "ROOT"}.{value}'] += 1
            if prefix == 'data.item.title' and event in ('string','null'):
                item_title = value
            if event in ('string','number','boolean','null') and prefix != 'data.item.paragraphs.item':
                if any(hint in prefix.lower() for hint in ARTICLE_HINTS):
                    samples = metadata[prefix]
                    sample = str(value)[:300]
                    if sample not in samples and len(samples)<10:
                        samples.append(sample)
            if prefix == 'data.item.paragraphs.item' and event == 'start_map':
                builder = ObjectBuilder()
                builder.event(event,value)
                depth = 1
                for subprefix, subevent, subvalue in events:
                    builder.event(subevent,subvalue)
                    if subevent in ('start_map','start_array'):
                        depth += 1
                    elif subevent in ('end_map','end_array'):
                        depth -= 1
                    if depth == 0:
                        break
                yield item_title, builder.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--tokenizer',default='jhu-clsp/mmBERT-base')
    parser.add_argument('--output',default='training_length_results')
    parser.add_argument('--limit',type=int,default=0,help='Prefix limit; 0 scans all records')
    parser.add_argument('--max-query-length',type=int,default=158)
    parser.add_argument('--windows',nargs='+',type=int,default=[384,512,1024,2048,4096,8192])
    parser.add_argument('--local-files-only',action='store_true')
    parser.add_argument('--progress-every',type=int,default=10000)
    args = parser.parse_args()
    if args.limit<0 or min(args.max_query_length,args.progress_every,*args.windows)<1:
        parser.error('Intervals and lengths must be positive; limit must be nonnegative')
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    # Disable optional model backends; only tokenizer utilities are needed.
    os.environ['USE_TORCH']='0'
    os.environ['USE_TF']='0'
    os.environ['USE_FLAX']='0'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer,use_fast=True,
                                              local_files_only=args.local_files_only)
    tokenizer.model_max_length=10**12
    special = tokenizer.num_special_tokens_to_add(pair=True)
    stats = defaultdict(Counter)
    counts = Counter()
    schema = Counter()
    metadata = defaultdict(list)
    samples = defaultdict(list)
    def add(lang,metric,value,weight=1):
        if weight:
            stats['ALL',metric][value]+=weight
            stats[lang,metric][value]+=weight
    def tokens(text):
        return len(tokenizer.encode(text,add_special_tokens=False,truncation=False))
    started=time.monotonic()
    # SQLite bounds RAM usage when analyzing millions of candidate pair IDs.
    with tempfile.TemporaryDirectory(prefix='pair_analysis_',dir=output) as scratch:
        db=sqlite3.connect(str(Path(scratch)/'pairs.sqlite'))
        db.execute('CREATE TABLE records (pair TEXT, direction INTEGER, lang TEXT, context_hash TEXT, query_hash TEXT, valid INTEGER, record_index INTEGER, preview TEXT)')
        db.execute('CREATE TABLE titles (title TEXT PRIMARY KEY)')
        for index,(title,paragraph) in enumerate(iter_paragraphs(args.input,schema,metadata),1):
            text,lang,qas=paragraph['context'],paragraph.get('lang','UNK'),paragraph.get('qas',[])
            counts['context_records']+=1
            counts['qa_records']+=len(qas)
            counts[f'contexts/{lang}']+=1
            if title is not None:
                db.execute('INSERT OR IGNORE INTO titles VALUES (?)',(str(title),))
            for key,value in paragraph.items():
                schema[f'paragraph.{key}']+=1
                if key not in ('context','qas','lang') and len(samples[f'paragraph_metadata/{key}'])<5:
                    samples[f'paragraph_metadata/{key}'].append(str(value)[:300])
            context_tokens=tokens(text)
            add(lang,'paragraph_tokens_whole_text',context_tokens)
            add(lang,'paragraph_characters',len(text))
            add(lang,'qas_per_context',len(qas))
            estimated_sentences=[s for s in re.split(r'(?<=[。！？])|(?<=[.!?])\s+|\n+',text) if s.strip()]
            add(lang,'estimated_sentences_per_paragraph',len(estimated_sentences))
            candidate_keys=set()
            query_hashes=set()
            all_ids_parsed=True
            markers_valid=True
            qlengths={}
            for qa in qas:
                for key,value in qa.items():
                    schema[f'qa.{key}']+=1
                    if any(hint in key.lower() for hint in ARTICLE_HINTS) and key != 'id' and len(samples[f'qa_metadata/{key}'])<5:
                        samples[f'qa_metadata/{key}'].append(str(value)[:300])
                qid=qa.get('id','')
                match=ID_PATTERN.fullmatch(str(qid))
                if match:
                    counts['qa_ids_matching_hypothesis']+=1
                    candidate_keys.add((match['pair'],int(match['direction'])))
                else:
                    counts['qa_ids_not_matching_hypothesis']+=1
                    all_ids_parsed=False
                    if len(samples['unmatched_ids'])<10:
                        samples['unmatched_ids'].append(str(qid))
                question=qa['question']
                # Removing markers is used only to identify the underlying source text.
                # Marker-free text is never used to estimate the marked QA input length.
                query_hashes.add(digest(question.replace('¶','')))
                markers_valid &= question.count('¶')==2
                if question not in qlengths:
                    qlengths[question]=tokens(question)
                qlen=qlengths[question]
                add(lang,'marked_query_tokens',qlen)
                add(lang,'query_truncated_at_limit',int(qlen>args.max_query_length))
                add(lang,'qa_pair_tokens_full_query_whole_text',qlen+context_tokens+special)
                add(lang,'qa_pair_tokens_capped_query_whole_text',min(qlen,args.max_query_length)+context_tokens+special)
            if not markers_valid:
                counts['records_with_unexpected_marker_count']+=1
            coherent=bool(qas) and all_ids_parsed and len(candidate_keys)==1 and len(query_hashes)==1 and markers_valid
            if coherent:
                pair,direction=next(iter(candidate_keys))
                db.execute('INSERT INTO records VALUES (?,?,?,?,?,?,?,?)',
                           (pair,direction,lang,digest(text),next(iter(query_hashes)),1,index,text[:200]))
                counts['coherent_candidate_records']+=1
            else:
                counts['records_excluded_from_pair_id_analysis']+=1
                if len(samples['incoherent_records'])<10:
                    samples['incoherent_records'].append({'record':index,'id_candidates':sorted(candidate_keys),
                                                         'distinct_marker_free_questions':len(query_hashes),
                                                         'all_ids_parsed':all_ids_parsed,'markers_valid':markers_valid})
            if index%args.progress_every==0:
                db.commit()
                print(f'{index:,} contexts; {counts["qa_records"]:,} QAs; {time.monotonic()-started:.1f}s',flush=True)
            if args.limit and index>=args.limit:
                break
        if not counts['context_records']:
            raise ValueError('No records at data[].paragraphs[]')
        db.commit()
        print('Checking candidate ID pairs and reciprocal texts...',flush=True)
        db.execute('CREATE INDEX pair_direction ON records(pair,direction)')
        counts['distinct_top_level_titles']=db.execute('SELECT COUNT(*) FROM titles').fetchone()[0]
        # A pair is unambiguous only when exactly one record exists per direction.
        pair_counts=Counter()
        pair_examples=[]
        for pair,n,n1,n2 in db.execute('SELECT pair,COUNT(*),SUM(direction=1),SUM(direction=2) FROM records GROUP BY pair'):
            pair_counts['candidate_pair_keys']+=1
            if n1==0 or n2==0:
                pair_counts['keys_missing_one_direction']+=1
            elif n1!=1 or n2!=1:
                pair_counts['keys_with_duplicate_direction_records']+=1
            else:
                pair_counts['keys_with_exactly_one_record_per_direction']+=1
        sql='''SELECT a.pair,a.lang,b.lang,a.context_hash,b.context_hash,a.query_hash,b.query_hash,
                      a.record_index,b.record_index,a.preview,b.preview
               FROM records a JOIN records b ON a.pair=b.pair AND a.direction=1 AND b.direction=2
               WHERE (SELECT COUNT(*) FROM records r WHERE r.pair=a.pair)=2'''
        for pair,l1,l2,c1,c2,q1,q2,i1,i2,t1,t2 in db.execute(sql):
            verified=(q1==c2 and q2==c1)
            pair_counts['reciprocal_text_verified_pairs' if verified else 'reciprocal_text_mismatch_pairs']+=1
            if verified:
                pair_counts[f'verified_language_pairs/{"-".join(sorted([l1,l2]))}']+=1
            if len(pair_examples)<20 or (not verified and sum(not p['reciprocal_text_match'] for p in pair_examples)<10):
                pair_examples.append({'pair_key':pair,'languages':[l1,l2],'records':[i1,i2],
                                      'reciprocal_text_match':verified,'context_previews':[t1,t2]})
        db.close()
    rows=[]
    for (lang,metric),hist in sorted(stats.items()):
        row={'context_language':lang,'metric':metric,**describe(hist)}
        if 'tokens' in metric:
            for window in sorted(set(args.windows)):
                fit=sum(n for length,n in hist.items() if length<=window)
                row[f'fit_{window}_percent']=100*fit/row['count']
                row[f'exceed_{window}_count']=row['count']-fit
        if metric=='query_truncated_at_limit':
            row['truncated_percent']=100*row['mean']
        rows.append(row)
    notes=[
        'Paragraph lengths tokenize complete context strings with the selected mmBERT tokenizer.',
        'Each stored context is counted once; globally repeated context texts are not deduplicated.',
        'QA pair statistics are weighted by QA records, not unique paragraph pairs.',
        'QA lengths use whole-text context tokenization; legacy per-unit training tokenization may differ.',
        'A verified reciprocal text match supports a bidirectional paragraph pair, not an original document.',
        'Pair-ID parsing is a hypothesis; never interpret numeric indices as paragraph order.',
        'Metadata names and titles are clues only; document provenance requires semantic verification.',
        'Missing partners in a prefix run may occur outside the scanned prefix.',
        'Sentence counts are punctuation-based estimates; they do not identify original document boundaries.']
    report={'arguments':vars(args),'pair_special_tokens':special,'tokenizer_class':type(tokenizer).__name__,
            'counts':dict(counts),'pair_analysis':dict(pair_counts),'schema_field_counts':dict(schema),
            'metadata_samples':dict(metadata),'diagnostic_samples':dict(samples),
            'pair_examples':pair_examples,'length_statistics':rows,'notes':notes,
            'elapsed_seconds':time.monotonic()-started}
    (output/'training_length_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'length_statistics.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    with (output/'length_histograms.jsonl').open('w',encoding='utf-8') as handle:
        for (lang,metric),hist in sorted(stats.items()):
            handle.write(json.dumps({'context_language':lang,'metric':metric,'histogram':dict(sorted(hist.items()))})+'\n')
    print(json.dumps({'counts':dict(counts),'pair_analysis':dict(pair_counts)},ensure_ascii=False,indent=2))
    for row in rows:
        if row['context_language']=='ALL' and row['metric'] in ('paragraph_tokens_whole_text','qa_pair_tokens_full_query_whole_text'):
            print(json.dumps(row,ensure_ascii=False))
    print(f'Results: {output.resolve()}')


if __name__=='__main__':
    main()
