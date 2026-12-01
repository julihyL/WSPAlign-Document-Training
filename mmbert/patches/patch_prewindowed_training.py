#!/usr/bin/env python3
"""Patch the supplied legacy WSPAlign converter for pre-windowed QA data.

The patch disables query truncation, rejects over-budget inputs, and replaces
its token sliding loop with a single pass. Other feature construction code is
preserved. If utils.py contains the known exception-swallowing wrapper, its
handlers are changed to re-raise exceptions. Existing caches are NOT changed.
Use a fresh training/cache run name after applying this patch.

This does not replace Japanese segmentation or certify processor compatibility.
Only the exact supplied loop structure is supported; unexpected code is rejected.
"""
import argparse
import ast
from datetime import datetime, timezone
from pathlib import Path
import shutil

MARKER = 'PREWINDOWED_QA_SINGLE_FEATURE_V1'


def offsets(source):
    lines = source.encode('utf-8').splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    return starts


def location(node, starts):
    return (starts[node.lineno-1] + node.col_offset,
            starts[node.end_lineno-1] + node.end_col_offset)


def apply_edits(source, edits):
    data = source.encode('utf-8')
    for start, end, replacement in sorted(edits, reverse=True):
        data = data[:start] + replacement.encode('utf-8') + data[end:]
    text = data.decode('utf-8')
    compile(text, '<patched>', 'exec')
    return text


def patch_converter(source):
    if MARKER in source:
        raise ValueError('Converter is already patched; no changes made.')
    tree = ast.parse(source)
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == 'squad_convert_example_to_features']
    if len(matches) != 1:
        raise ValueError('Expected exactly one squad_convert_example_to_features function.')
    function = matches[0]
    nodes = list(ast.walk(function))
    def assignments(name):
        return [n for n in nodes if isinstance(n, ast.Assign)
                and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
                and n.targets[0].id==name]
    queries, spans = assignments('truncated_query'), assignments('spans')
    if len(queries)!=1 or len(spans)!=1:
        raise ValueError('Unexpected query/spans assignments; patch aborted.')
    query, span = queries[0], spans[0]
    if not (isinstance(query.value,ast.Call) and isinstance(query.value.func,ast.Attribute)
            and query.value.func.attr=='encode'):
        raise ValueError('Expected tokenizer.encode for truncated_query.')
    expected_test = ast.dump(ast.parse('len(spans) * doc_stride < len(all_doc_tokens)',mode='eval').body)
    loops = [n for n in nodes if isinstance(n,ast.While) and ast.dump(n.test)==expected_test]
    if len(loops)!=1 or not (query.end_lineno < span.lineno < loops[0].lineno):
        raise ValueError('Expected the supplied query -> spans -> sliding-loop structure.')
    loop = loops[0]
    if loop.orelse:
        raise ValueError('Unexpected while/else; patch aborted.')
    if not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
               and isinstance(n.func.value,ast.Name) and n.func.value.id=='spans'
               and n.func.attr=='append' for n in ast.walk(loop)):
        raise ValueError('Expected spans.append inside the loop.')
    starts = offsets(source)
    indent = ' ' * span.col_offset
    guard = '''# PREWINDOWED_QA_SINGLE_FEATURE_V1
if len(truncated_query) > max_query_length:
    raise ValueError(
        f"Query would be truncated for {example.qas_id}: "
        f"query={len(truncated_query)}, max_query_length={max_query_length}"
    )
if not all_doc_tokens:
    raise ValueError(f"Empty tokenized context for {example.qas_id}")
required_length = (
    len(truncated_query) + len(all_doc_tokens) + sequence_pair_added_tokens
)
if required_length > max_seq_length:
    raise ValueError(
        f"Pre-windowed QA exceeds the sequence budget for {example.qas_id}: "
        f"query={len(truncated_query)}, context={len(all_doc_tokens)}, "
        f"special={sequence_pair_added_tokens}, total={required_length}, "
        f"max_seq_length={max_seq_length}. "
        "Check context tokenization; no second sliding window is allowed."
    )
spans = []'''
    guard = guard.replace('\n','\n'+indent)
    edits = []
    start,end = location(query,starts)
    edits.append((start,end,'truncated_query = tokenizer.encode(\n'
                  + ' '*query.col_offset + '    example.question_text, add_special_tokens=False, truncation=False\n'
                  + ' '*query.col_offset + ')'))
    start,end = location(span,starts)
    edits.append((start,end,guard))
    # Change only the loop header; preserve all existing feature construction.
    header_start = starts[loop.lineno-1] + loop.col_offset
    header_end = starts[loop.body[0].lineno-1]
    header = ('# The dataset already contains sentence-overlapping windows.\n'
              + ' '*loop.col_offset + 'for _prewindowed_once in range(1):\n')
    edits.append((header_start,header_end,header))
    return apply_edits(source,edits)


def patch_wrapper(source):
    """Ensure conversion errors are not silently turned into dropped examples."""
    tree = ast.parse(source)
    matches = [n for n in tree.body if isinstance(n,ast.FunctionDef)
               and n.name=='squad_convert_example_to_features_try']
    if not matches:
        return source, False
    if len(matches)!=1:
        raise ValueError('Ambiguous feature conversion wrapper.')
    starts = offsets(source)
    edits = []
    for node in ast.walk(matches[0]):
        if isinstance(node,ast.ExceptHandler):
            first,last=node.body[0],node.body[-1]
            start,_=location(first,starts)
            _,end=location(last,starts)
            edits.append((start,end,'# Preserve length/tokenization failures instead of dropping examples.\n'
                          + ' '*first.col_offset+'raise'))
    if not edits:
        return source, False
    return apply_edits(source,edits),True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--squad-file',default='wspalign/squad_utils.py')
    parser.add_argument('--utils-file',default='wspalign/utils.py')
    parser.add_argument('--check-only',action='store_true',help='Validate and show the diff without changing files')
    args=parser.parse_args()
    squad=Path(args.squad_file)
    source=squad.read_text(encoding='utf-8')
    updates=[(squad,source,patch_converter(source))]
    utils=Path(args.utils_file)
    if utils.is_file():
        old=utils.read_text(encoding='utf-8')
        new,changed=patch_wrapper(old)
        if changed:
            updates.append((utils,old,new))
    import difflib
    for path,old,new in updates:
        print(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
                                         fromfile=str(path),tofile=str(path)+' (patched)')))
    if args.check_only:
        print('Check passed. No files changed.')
        return
    tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    # Validate every modification before creating backups and writing changes.
    for path,old,new in updates:
        compile(new,str(path),'exec')
    backups=[]
    try:
        for path,old,new in updates:
            backup=path.with_name(path.name+'.before_prewindowed_'+tag)
            shutil.copy2(path,backup)
            backups.append((path,backup))
            path.write_text(new,encoding='utf-8')
            print(f'Patched: {path}; backup: {backup}')
    except Exception:
        for path,backup in backups:
            shutil.copy2(backup,path)
        raise
    print('Use a NEW RUN_NAME/cache. doc_stride is now an unused compatibility parameter for this converter.')
    print('Japanese processor segmentation is unchanged; verify actual feature conversion before full training.')


if __name__=='__main__':
    main()
