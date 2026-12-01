# coding: utf-8

from functools import partial
from multiprocessing import Pool, context, cpu_count

import os
import re
import hashlib
import logging
import json
from pydoc import doc

import h5py
import numpy as np
from tqdm import tqdm

import transformers
from transformers.data.processors.squad import (
    squad_convert_example_to_features_init,
    # squad_convert_example_to_features,
    # squad_convert_examples_to_features,
    SquadV2Processor,
    SquadFeatures,
    _is_whitespace,
)

from squad_utils_document import squad_convert_example_to_features as new_squad_convert_example_to_features
from squad_utils_document import MySquadExample
from squad_utils_document import divide_by_whitespace_langs

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def load_and_cache_examples(args, tokenizer, evaluate=False):
    if args.local_rank not in [-1, 0] and not evaluate:
        # Make sure only the first process in distributed training process the dataset, and the others will use the cache
        torch.distributed.barrier()

    # Load data features from cache or dataset file
    input_dir = args.data_dir if args.data_dir else "."
    os.makedirs(input_dir, exist_ok=True)

    cache_split = "dev" if evaluate else "train"
    cache_model_id = args.model_type.lower()

    source_file = args.predict_file if evaluate else args.train_file
    digest = hashlib.sha256()
    with open(source_file, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(str(getattr(tokenizer, "name_or_path", "")).encode())
    digest.update(os.environ.get("WSPALIGN_PREWINDOWED", "auto").encode())
    cache_model_id += "_" + digest.hexdigest()[:16]

    cached_features_file = os.path.join(
        input_dir,
        (
            f"cached_native_doc_v3_{cache_split}_"
            f"{cache_model_id}_"
            f"{args.max_seq_length}_"
            f"{args.max_query_length}_"
            f"{args.doc_stride}"
        ),
    )

    # Init features and dataset from cache if it exists
    if (os.path.exists(cached_features_file) and os.path.exists(cached_features_file + ".complete")
            and os.path.exists(cached_features_file + ".examples") and not args.overwrite_cache):
        logger.info("Loading features from cached file %s", cached_features_file)
    else:
        logger.info("Creating features from dataset file at %s", input_dir)

        assert args.data_dir, "data_dir must be set."
        assert not evaluate or args.predict_file, 'When evalute == true, predict_file must be specified.'
        assert evaluate or args.train_file, "at least one of evaluate and train_file must be specified."

        processor = MySquadProcessor(tokenizer=tokenizer)
        
        if evaluate:
            examples = processor.get_dev_examples("", filename=args.predict_file)
        else:
            examples = processor.get_train_examples("", filename=args.train_file)
        feature_writer = CacheDataWriter(cached_features_file)
        squad_convert_examples_to_features(
            examples=examples,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            doc_stride=args.doc_stride,
            max_query_length=args.max_query_length,
            is_training=not evaluate,
            feature_writer=feature_writer,
            threads=args.threads,
        )

    if args.local_rank == 0 and not evaluate:
        # Make sure only the first process in distributed training process the dataset, and the others will use the cache
        torch.distributed.barrier()

    reader = CacheDataReader(cached_features_file, is_training=not evaluate)
    return reader

def squad_convert_example_to_features_try(example, max_seq_length, doc_stride, max_query_length, is_training):
    try:
        ret = new_squad_convert_example_to_features(example, max_seq_length, doc_stride, max_query_length, "max_length", is_training)
    except Exception as e:
        logger.warning('error on {}'.format(example.qas_id))
        ret = []

    return ret

def squad_convert_examples_to_features(examples, tokenizer, max_seq_length, doc_stride, max_query_length, is_training, feature_writer, threads=1):


    # Defining helper methods
    # threads = min(threads, cpu_count())
    threads = 1 # single thread is much faster.
    if threads <= 1:
        unique_id = 1000000000
        example_index = 0
        tmp_features = []
        for example_index, example in enumerate(tqdm(examples, total=len(examples), desc="convert squad examples to features")):
            example_features = new_squad_convert_example_to_features(
                example=example,
                max_seq_length=max_seq_length,
                doc_stride=doc_stride,
                max_query_length=max_query_length,
                padding_strategy='max_length',
                is_training=is_training,
                tokenizer=tokenizer,
            )

            if getattr(example, "prewindowed", False) and len(example_features) != 1:
                raise ValueError(f"Expected one feature for {example.qas_id}")
            if not example_features:
                continue

            for example_feature in example_features:
                example_feature.example_index = example_index
                example_feature.unique_id = unique_id
                unique_id += 1
                tmp_features.append(example_feature)

            if len(tmp_features) > 10000:
                feature_writer.write_features(tmp_features)
                tmp_features.clear()
        if tmp_features:
            feature_writer.write_features(tmp_features)
            tmp_features.clear()
    else:
        with Pool(threads, initializer=squad_convert_example_to_features_init, initargs=(tokenizer,)) as p:
            annotate_ = partial(
                new_squad_convert_example_to_features,
                max_seq_length=max_seq_length,
                doc_stride=doc_stride,
                max_query_length=max_query_length,
                padding_strategy='max_length',
                is_training=is_training,
                tokenizer=tokenizer,
            )

            unique_id = 1000000000
            example_index = 0
            tmp_features = []
            for example_features in tqdm(p.imap(annotate_, examples, chunksize=32), total=len(examples), desc="convert squad examples to features"):
                if not example_features:
                    continue

                for example_feature in example_features:
                    example_feature.example_index = example_index
                    example_feature.unique_id = unique_id
                    unique_id += 1
                    tmp_features.append(example_feature)

                example_index += 1
                if len(tmp_features) > 10000:
                    feature_writer.write_features(tmp_features)
                    tmp_features.clear()
            if tmp_features:
                feature_writer.write_features(tmp_features)
                tmp_features.clear()

    feature_writer.write_examples(examples)
    # An interrupted conversion must never be reused as a complete cache.
    with open(feature_writer.features_file + ".complete", "w", encoding="utf-8") as marker:
        marker.write("native_doc_v3\n")


class CacheDataWriter():
    def __init__(self, cache_file):
        self.examples_file = cache_file + ".examples"
        self.features_file = cache_file

        self.vl_int_dt = h5py.vlen_dtype("i8")
        self.str_dt = h5py.string_dtype(encoding="utf-8")
        self.tok_is_max_cntxt_dt = np.dtype([("tok_id", "i"), ("flag", "?")])
        self.vl_timc_dt = h5py.vlen_dtype(self.tok_is_max_cntxt_dt)
        self.tok_to_orig_map_dt = np.dtype([("tok_id", "i"), ("orig_txt_id", "i")])
        self.vl_ttom_dt = h5py.vlen_dtype(self.tok_to_orig_map_dt)

        self.feature_vals = {"input_ids": [], "attention_mask": [], "token_type_ids": [],
                             "cls_index": [], "p_mask": [], "example_index": [], "unique_id": [],
                             "paragraph_len": [], "token_is_max_context": [], "tokens": [],
                             "token_to_orig_map": [], "start_position": [], "end_position": [], "is_impossible": []}

        with h5py.File(self.features_file, "w") as hdf:
            g_features = hdf.create_group("features")
            g_features.create_dataset("input_ids", shape=(1,), dtype=self.vl_int_dt, maxshape=(None,))
            g_features.create_dataset("attention_mask", shape=(1,), dtype=self.vl_int_dt, maxshape=(None,))
            g_features.create_dataset("token_type_ids", shape=(1,), dtype=self.vl_int_dt, maxshape=(None,))
            g_features.create_dataset("cls_index", shape=(1,), dtype="i8", maxshape=(None,))
            g_features.create_dataset("p_mask", shape=(1,), dtype=self.vl_int_dt, maxshape=(None,))
            g_features.create_dataset("example_index", shape=(1,), dtype="i8", maxshape=(None,))
            g_features.create_dataset("unique_id", shape=(1,), dtype="i8", maxshape=(None,))
            g_features.create_dataset("paragraph_len", shape=(1,), dtype="i8", maxshape=(None,))
            g_features.create_dataset("token_is_max_context", shape=(1,), dtype=self.vl_timc_dt, maxshape=(None,))
            g_features.create_dataset("tokens", shape=(1,), dtype=self.str_dt, maxshape=(None,))
            g_features.create_dataset("token_to_orig_map", shape=(1,), dtype=self.vl_ttom_dt, maxshape=(None,))
            g_features.create_dataset("start_position", shape=(1,), dtype="i8", maxshape=(None,))
            g_features.create_dataset("end_position", shape=(1,), dtype="i8", maxshape=(None,))
            g_features.create_dataset("is_impossible", shape=(1,), dtype="?", maxshape=(None,))
            g_features.create_dataset("feature_index", shape=(1,), dtype="i8", maxshape=(None,))
            g_features.attrs["size"] = 0
            g_features.attrs["offset"] = 0

            # features が要素毎にリスト化して持っているので、それが dataset になる
            g_dataset = hdf.create_group("dataset")
            g_train_dataset = g_dataset.create_group("train")
            g_eval_dataset = g_dataset.create_group("eval")

            g_dataset.attrs["size"] = g_features.attrs["size"]
            g_train_dataset.attrs["size"] = g_dataset.attrs["size"]
            g_eval_dataset.attrs["size"] = g_dataset.attrs["size"]

            g_train_dataset["all_input_ids"] = g_features["input_ids"]
            g_train_dataset["all_attention_masks"] = g_features["attention_mask"]
            g_train_dataset["all_token_type_ids"] = g_features["token_type_ids"]
            g_train_dataset["all_start_positions"] = g_features["start_position"]
            g_train_dataset["all_end_positions"] = g_features["end_position"]
            g_train_dataset["all_cls_index"] = g_features["cls_index"]
            g_train_dataset["all_p_mask"] = g_features["p_mask"]
            g_train_dataset["all_is_impossible"] = g_features["is_impossible"]

            g_eval_dataset["all_input_ids"] = g_features["input_ids"]
            g_eval_dataset["all_attention_masks"] = g_features["attention_mask"]
            g_eval_dataset["all_token_type_ids"] = g_features["token_type_ids"]
            g_eval_dataset["all_cls_index"] = g_features["cls_index"]
            g_eval_dataset["all_p_mask"] = g_features["p_mask"]
            # all_example_index は 個々の feature の example_index の集約ではなく
            # feature の index ＝ 何番目の feature かを表す
            g_eval_dataset["all_example_index"] = g_features["feature_index"]

    def write_examples(self, examples):
        torch.save(examples, self.examples_file)

    def _set_dataset_size(self, hdf, size):
        gp_dataset = hdf["/dataset"]
        gp_eval_dataset = hdf["/dataset/eval"]
        gp_train_dataset = hdf["/dataset/train"]

        gp_dataset.attrs["size"] = size
        gp_eval_dataset.attrs["size"] = size
        gp_train_dataset.attrs["size"] = size

    def write_features(self, features):
        with h5py.File(self.features_file, "a") as hdf:
            gp_features = hdf["/features"]
            offset = gp_features.attrs["offset"]
            limit = offset + len(features)
            new_size = gp_features.attrs["size"] + len(features)

            for _k, ds in gp_features.items():
                ds.resize(size=(new_size, ))

            for f in features:
                self.feature_vals["input_ids"].append(f.input_ids)
                self.feature_vals["attention_mask"].append(f.attention_mask)
                self.feature_vals["token_type_ids"].append(f.token_type_ids)
                self.feature_vals["cls_index"].append(f.cls_index)
                self.feature_vals["p_mask"].append(f.p_mask)
                self.feature_vals["example_index"].append(f.example_index)
                self.feature_vals["unique_id"].append(f.unique_id)
                self.feature_vals["paragraph_len"].append(f.paragraph_len)
                self.feature_vals["token_is_max_context"].append(np.array([(k, v) for k,v in f.token_is_max_context.items()],
                                                                          dtype=self.tok_is_max_cntxt_dt))
                self.feature_vals["tokens"].append(json.dumps(f.tokens, ensure_ascii=False))
                self.feature_vals["token_to_orig_map"].append(np.array([(k, v) for k,v in f.token_to_orig_map.items()],
                                                                        dtype=self.tok_to_orig_map_dt))
                self.feature_vals["start_position"].append(f.start_position)
                self.feature_vals["end_position"].append(f.end_position)
                self.feature_vals["is_impossible"].append(f.is_impossible)

            for k, v in self.feature_vals.items():
                # limit = offset + len(v)
                gp_features[k][offset:limit] = v
                v.clear()

            f_idxs = [x for x in range(offset, limit)]
            gp_features["feature_index"][offset:limit] = f_idxs

            gp_features.attrs["size"] = new_size
            gp_features.attrs["offset"] = new_size
            self._set_dataset_size(hdf, new_size)


class CacheDataReader():
    def __init__(self, cache_file, is_training=False):
        self.examples_file = cache_file + ".examples"
        self.cache_data = h5py.File(cache_file, "r", swmr=True)
        if is_training:
            self.dataset_group = self.cache_data["/dataset/train"]
            self.data_keys = ["all_input_ids",
                              "all_attention_masks",
                              "all_token_type_ids",
                              "all_start_positions",
                              "all_end_positions",
                              "all_cls_index",
                              "all_p_mask",
                              "all_is_impossible"
                              ]
        else:
            self.dataset_group = self.cache_data["/dataset/eval"]
            self.data_keys = ["all_input_ids",
                              "all_attention_masks",
                              "all_token_type_ids",
                              "all_example_index",
                              "all_cls_index",
                              "all_p_mask",
                              ]

    def __del__(self):
        self.cache_data.close()

        s = super()
        if hasattr(s, "__del__"):
            s.__del__(self)

    def get_item(self, index):
        items = []

        for key in self.data_keys:
            value = self.dataset_group[key][index]

            # h5py returns boolean scalars as numpy.bool_.
            # PyTorch DataLoader cannot collate them directly.
            # The original SQuAD implementation represents
            # is_impossible as a float tensor.
            if isinstance(value, (np.bool_, bool)):
                value = np.float32(value)

            items.append(value)

        return tuple(items)

    def get_size(self):
        return self.dataset_group.attrs["size"]

    def load_examples(self):
        examples = torch.load(self.examples_file, weights_only=False)
        return examples

    def get_features(self):
        features = [self.get_feature(index) for index in range(self.get_size())]
        return features

    def get_feature(self, index):
        token_is_max_context = dict(self.cache_data["/features/token_is_max_context"][index])
        tokens = json.loads(self.cache_data["/features/tokens"][index])
        token_to_orig_map = dict(self.cache_data["/features/token_to_orig_map"][index])

        feature = SquadFeatures(
                      self.cache_data["/features/input_ids"][index],
                      self.cache_data["/features/attention_mask"][index],
                      self.cache_data["/features/token_type_ids"][index],
                      self.cache_data["/features/cls_index"][index],
                      self.cache_data["/features/p_mask"][index],
                      example_index=self.cache_data["/features/example_index"][index],
                      unique_id=self.cache_data["/features/unique_id"][index],
                      paragraph_len=self.cache_data["/features/paragraph_len"][index],
                      token_is_max_context=token_is_max_context,
                      tokens=tokens,
                      token_to_orig_map=token_to_orig_map,
                      start_position=self.cache_data["/features/start_position"][index],
                      end_position=self.cache_data["/features/end_position"][index],
                      is_impossible=self.cache_data["/features/is_impossible"][index],
                  )

        return feature

    def get_feature_value(self, key, index):
        path = "/features/{}".format(key)
        value = self.cache_data[path][index]
        return value


class HDF5Dataset(Dataset):
    def __init__(self, cache_reader):
        self.cache_reader = cache_reader

    def __getitem__(self, index):
        return self.cache_reader.get_item(index)

    def __len__(self):
        return self.cache_reader.get_size()


class MySquadProcessor(SquadV2Processor):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def _create_examples(self, input_data, set_type):
        is_training = set_type == "train"
        examples = []
        num_skipped_examples = 0
        for entry in tqdm(input_data):
            title = entry["title"] if "title" in entry.keys() else "no_title"
            for paragraph in tqdm(entry["paragraphs"]):
                context_text = paragraph["context"]
                if "lang" in paragraph.keys():
                    lang = paragraph["lang"]
                else:
                    lang = "UNK"
                prewindowed = (
                    os.environ.get("WSPALIGN_PREWINDOWED") == "1"
                    or paragraph.get("prewindowed", False)
                    or bool(re.search(r"kftt.*_w\d+", title, re.IGNORECASE))
                )
                if prewindowed:
                    # Preserve fullwidth spaces inside original KFTT word units.
                    spans = list(re.finditer(r"[^ \t\r\n]+", context_text))
                    if not spans:
                        raise ValueError(f"Empty document context: {title}")
                    doc_tokens = [m.group() for m in spans]
                    char_to_word_offset = [-1] * len(context_text)
                    for word_index, match in enumerate(spans):
                        char_to_word_offset[match.start():match.end()] = [word_index] * (match.end() - match.start())
                elif "doc_tokens" in paragraph.keys(): # Pre-divided tokens take priority.
                    doc_tokens = paragraph["doc_tokens"]
                    doc_tokens, char_to_word_offset = MySquadExample.predifined_divide_context_text(context_text, doc_tokens)
                elif lang == 'ja':
                    doc_tokens, char_to_word_offset = MySquadExample.ja_divide_context_text(context_text, self.tokenizer)
                elif lang == 'zh':
                    doc_tokens, char_to_word_offset = MySquadExample.zh_divide_context_text(context_text)
                elif lang in divide_by_whitespace_langs or lang == 'UNK':
                    doc_tokens, char_to_word_offset = MySquadExample.divide_context_text(context_text)
                else:
                    raise NotImplementedError
                
                if doc_tokens is None:
                    num_skipped_examples += 1
                    continue

                for qa in paragraph["qas"]:
                    qas_id = qa["id"]
                    question_text = qa["question"]
                    start_position_character = None
                    answer_text = None
                    answers = []

                    if "is_impossible" in qa:
                        is_impossible = qa["is_impossible"]
                    else:
                        is_impossible = False

                    if not is_impossible:
                        if is_training:
                            answer = qa["answers"][0]
                            answer_text = answer["text"]
                            start_position_character = answer["answer_start"]
                        else:
                            answers = qa["answers"]

                    if start_position_character is not None and not is_impossible:

                        start_position = char_to_word_offset[start_position_character]
                        end_position = char_to_word_offset[
                            min(start_position_character + len(answer_text) - 1, len(char_to_word_offset) - 1)
                        ]
                    else:
                        start_position = -1
                        end_position = -1

                    example = MySquadExample(
                        qas_id=qas_id,
                        question_text=question_text,
                        doc_tokens=doc_tokens,
                        answer_text=answer_text,
                        start_position=start_position,
                        end_position=end_position,
                        title=title,
                        answers=answers,
                        is_impossible=is_impossible,
                        lang=lang,
                        context_text=context_text,
                    )

                    example.prewindowed = prewindowed
                    if prewindowed:
                        example.char_to_word_offset = char_to_word_offset
                        example.answer_start_character = start_position_character
                        if is_training and not is_impossible:
                            begin = start_position_character
                            if not answer_text or context_text[begin:begin + len(answer_text)] != answer_text:
                                raise ValueError(f"Invalid gold character span: {qas_id}")
                    examples.append(example)
        print('{} examples skipped.'.format(num_skipped_examples))
        return examples