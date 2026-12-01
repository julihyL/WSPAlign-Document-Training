#!/usr/bin/env python3
"""Patch the existing KFTT converter to retain oversized training sentence QAs."""
import argparse
from pathlib import Path

HELPER = '''    def shorten_training_qa(question, context, answers):
        # Gold-assisted cropping is restricted to supervised training.
        def word_bounds(text, begin, end):
            spans = [(m.start(), m.end()) for m in re.finditer(r'[^ \\t\\r\\n]+', text)]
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

'''

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', type=Path, default=Path('prepare_kftt_document_qa.py'))
    args = parser.parse_args()
    text = args.file.read_text(encoding='utf-8')
    if 'def shorten_training_qa(' in text:
        raise SystemExit('Patch is already installed; no changes made.')
    changes = [
        ('    def build_window(article, start, end, doc, window_index):', HELPER + '    def build_window(article, start, end, doc, window_index):'),
        ("                largest_query,largest_total = max(largest_query,qlen),max(largest_total,total)\n                if qlen > query_limit or total > args.max_seq_length:\n                    return None",
         "                oversized = qlen > query_limit or total > args.max_seq_length\n                if oversized and (end - start != 1 or args.split != 'train' or args.context_tokenization != 'whole-text'):\n                    return None"),
        ("                qas.append(qa)\n                qa_metadata.append(",
         "                if oversized:\n                    short_q, short_c, short_answers, qlen, total = shorten_training_qa(question, texts[target_lang], answers)\n                    qa.update(question=short_q, answers=short_answers)\n                    paragraphs.append({'context':short_c,'lang':target_lang,'qas':[qa]})\n                    local_counts['oversized_sentence_qa_crops'] += 1\n                else:\n                    qas.append(qa)\n                largest_query,largest_total = max(largest_query,qlen),max(largest_total,total)\n                qa_metadata.append("),
        ('                    start = end-args.overlap_sentences',
         '                    actual_overlap = min(args.overlap_sentences, end - start - 1)\n                    start = end - actual_overlap'),
    ]
    # The overlap fix may already have been applied independently.
    for old, new in changes:
        if old not in text:
            if old.endswith('start = end-args.overlap_sentences') and 'actual_overlap = min(args.overlap_sentences, end - start - 1)' in text:
                continue
            raise SystemExit(f'Unexpected converter version; no changes made. Missing: {old[:90]}')
        if text.count(old) != 1:
            raise SystemExit('Ambiguous patch location; no changes made.')
        text = text.replace(old, new, 1)
    old_guard = """                    if end < len(article) and end-start <= args.overlap_sentences:
                        raise ValueError(f'Article {doc}: window {start+1}-{end} is too short for '
                                         f'overlap={args.overlap_sentences}. Reduce overlap or increase the token budget.')
"""
    text = text.replace(old_guard, '', 1)
    compile(text, str(args.file), 'exec')
    backup = args.file.with_name(args.file.name + '.before_short_sentence.bak')
    if backup.exists():
        raise SystemExit(f'Backup already exists: {backup}; no changes made.')
    backup.write_bytes(args.file.read_bytes())
    args.file.write_text(text, encoding='utf-8')
    print(f'Patched {args.file}; backup: {backup}')
    print('Only oversized single-sentence training QAs use answer-preserving crops.')
    print('Document word indices in windows.jsonl retain original coordinates; crop offsets are not an inference mapping.')

if __name__ == '__main__':
    main()
