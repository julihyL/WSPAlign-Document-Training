import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import ijson
from transformers import AutoTokenizer

from wspalign.squad_utils import (
    MySquadExample,
    divide_by_whitespace_langs,
    special_handle_tokenize,
)


def original_tokens(paragraph, lang, tokenizer):
    context = paragraph["context"]
    if "doc_tokens" in paragraph:
        return MySquadExample.predifined_divide_context_text(
            context, paragraph["doc_tokens"]
        )[0]
    if lang == "ja":
        return MySquadExample.ja_divide_context_text(context, tokenizer)[0]
    if lang == "zh":
        return MySquadExample.zh_divide_context_text(context)[0]
    if lang in divide_by_whitespace_langs:
        return MySquadExample.divide_context_text(context)[0]
    raise ValueError(f"Unsupported context language: {lang}")


def emit_group(blocks, lang, stats):
    if len(blocks) == 1:
        yield blocks[0][0]
        return

    contexts, qas, tokens = [], [], []
    offset = 0
    for paragraph, words in blocks:
        context = paragraph["context"]
        for qa in paragraph["qas"]:
            updated = dict(qa)
            for field in ("answers", "plausible_answers"):
                if field not in qa:
                    continue
                shifted = []
                for answer in qa[field]:
                    start, text = answer["answer_start"], answer["text"]
                    if start < 0 or context[start:start + len(text)] != text:
                        raise ValueError(
                            f"Invalid {field} offset in QA {qa['id']}: {answer!r}"
                        )
                    shifted.append(dict(answer, answer_start=start + offset))
                updated[field] = shifted
            qas.append(updated)
        contexts.append(context)
        tokens.extend(words)
        offset += len(context) + 1

    context = " ".join(contexts)
    document = {"context": context, "lang": lang, "qas": qas}
    uses_whitespace = (
        lang in divide_by_whitespace_langs
        and all("doc_tokens" not in paragraph for paragraph, _ in blocks)
    )
    if not uses_whitespace:
        try:
            MySquadExample.predifined_divide_context_text(context, tokens)
        except (AssertionError, IndexError):
            stats["unpacked_groups"] += 1
            stats["unpacked_blocks"] += len(blocks)
            for paragraph, _ in blocks:
                yield paragraph
            return
        document["doc_tokens"] = tokens

    stats["packed_groups"] += 1
    stats["packed_blocks"] += len(blocks)
    yield document


def iter_documents(source, tokenizer, limit, stats):
    budget = 2048 - 158 - tokenizer.num_special_tokens_to_add(pair=True)
    pending = {}

    @lru_cache(maxsize=65536)
    def count_subwords(word, lang):
        pieces = tokenizer.tokenize(word)
        if lang not in divide_by_whitespace_langs and any("▁" in p for p in pieces):
            pieces = special_handle_tokenize(pieces, word)
        return len(pieces)

    for article in ijson.items(source, "data.item"):
        for paragraph in article["paragraphs"]:
            if limit and stats["input_blocks"] >= limit:
                break
            stats["input_blocks"] += 1

            if not paragraph["context"] or not paragraph["qas"]:
                stats["empty_blocks"] += 1
                continue

            lang = paragraph.get("lang") or "UNK"
            words = original_tokens(paragraph, lang, tokenizer)
            if not words:
                stats["unsegmentable_blocks"] += 1
                continue

            size = sum(count_subwords(word, lang) for word in words)
            if size > budget:
                stats["oversize_blocks"] += 1
                yield paragraph
                continue

            blocks, used = pending.get(lang, ([], 0))
            if blocks and used + size > budget:
                yield from emit_group(blocks, lang, stats)
                blocks, used = [], 0
            blocks.append((paragraph, words))
            pending[lang] = blocks, used + size

        # Keep contexts with no language label within their original article.
        if "UNK" in pending:
            blocks, _ = pending.pop("UNK")
            yield from emit_group(blocks, "UNK", stats)
        if limit and stats["input_blocks"] >= limit:
            break

    for lang, (blocks, _) in pending.items():
        yield from emit_group(blocks, lang, stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-paragraphs", type=int, default=0)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        "jhu-clsp/mmBERT-base", use_fast=False
    )
    stats = Counter()
    partial = args.output.with_suffix(".json.partial")

    with args.input.open("rb") as source, partial.open("w", encoding="utf-8") as dest:
        dest.write('{"version":"2.0","data":[')
        for document in iter_documents(source, tokenizer, args.max_paragraphs, stats):
            if stats["output_blocks"]:
                dest.write(",\n")
            json.dump(
                {"title": "wikipedia", "paragraphs": [document]},
                dest,
                ensure_ascii=False,
            )
            stats["output_blocks"] += 1
            stats["output_qas"] += len(document["qas"])
        dest.write("]}\n")

    print("Conversion stats:", dict(stats), flush=True)
    if not stats["packed_groups"]:
        raise SystemExit("No multi-paragraph pseudo-documents were produced.")
    partial.replace(args.output)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
