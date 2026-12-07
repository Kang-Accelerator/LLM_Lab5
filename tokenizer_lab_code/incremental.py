"""增量版 BPE。用索引找到包含当前字节对的词，只更新这些词的统计。"""

from collections import Counter

from . import naive
from .agenda import PairAgenda
from .common import MergeStep, Pair, TrainingResult, Word, adjacent_pairs, check_record, initialize

PairIndex = dict[Pair, set[int]]


def build_index(words: list[Word]) -> PairIndex:
    """B1：记录每个相邻字节对出现在哪些词里。"""
    index = {}
    for word_id, word in enumerate(words):
        for pair in adjacent_pairs(word.tokens):
            index.setdefault(pair, set()).add(word_id)
    return index


def update_counts(
    pair_counts: Counter[Pair],
    before: Counter[Pair],
    after: Counter[Pair],
    frequency: int,
) -> None:
    """B2：把这个词合并前后的计数差，按它在语料中的出现次数计入总数。"""
    for pair in before.keys() | after.keys():
        pair_counts[pair] += (after[pair] - before[pair]) * frequency
        if pair_counts[pair] == 0:
            del pair_counts[pair]


def update_index(index: PairIndex, word_id: int, before: Counter[Pair], after: Counter[Pair]) -> None:
    """B3：从索引中移除消失的字节对，为新出现的字节对登记这个词。"""
    #表示以前有现在消失的对
    for pair in before.keys() - after.keys():
        index[pair].remove(word_id)
        if not index[pair]:
            #从索引中删除
            del index[pair]
    for pair in after.keys() - before.keys():
        #新出现的对
        index.setdefault(pair, set()).add(word_id)


def assert_consistent(words: list[Word], counts: Counter[Pair], index: PairIndex) -> None:
    """教师提供：调试模式下用 A1 全量重算，定位局部更新偏差。"""
    assert counts == naive.count_pairs(words), "B2: 局部更新与 A1 全量统计不一致"
    assert all(c > 0 for c in counts.values()), "B2: 全局计数中存在非正数"
    for word_id, word in enumerate(words):
        for pair in adjacent_pairs(word.tokens):
            assert word_id in index.get(pair, set()), "B1/B3: 索引漏掉 word_id"
    for pair, ids in index.items():
        assert ids, "B3: 索引中存在空集合"
        for word_id in ids:
            assert 0 <= word_id < len(words), "B1/B3: word_id 越界"
            assert pair in adjacent_pairs(words[word_id].tokens), "B3: 索引保留了过期 word_id"


def train(
    counts: Counter[bytes],
    vocab_size: int,
    special_tokens: list[str] | None = None,
    *,
    trace: bool = False,
    debug: bool = False,
) -> TrainingResult:
    words, result = initialize(counts, vocab_size, special_tokens)
    if len(result.vocab) == vocab_size:
        return result
    pair_counts = naive.count_pairs(words)
    index = build_index(words)
    agenda = PairAgenda(pair_counts)
    if debug:
        assert_consistent(words, pair_counts, index)
    while len(result.vocab) < vocab_size:
        pair = agenda.pop_best()
        if pair is None:
            break
        selected_count = pair_counts[pair]
        affected = sorted(index.get(pair, set()))  # 快照：循环中 B3 会修改 index。
        if not affected:
            raise AssertionError("B1/B3: 候选 pair 在索引中没有受影响的 word")
        changed = set()
        for word_id in affected:
            word = words[word_id]
            before = adjacent_pairs(word.tokens)
            updated = naive.merge_sequence(word.tokens, pair)
            if len(updated) >= len(word.tokens):
                raise AssertionError("A3/B3: 受影响的 word 没有缩短")
            after = adjacent_pairs(updated)
            update_counts(pair_counts, before, after, word.frequency)
            update_index(index, word_id, before, after)
            word.tokens = updated
            changed.update(before)
            changed.update(after)
        agenda.refresh(changed)
        previous = len(result.merges)
        naive.record_merge(result, pair)
        check_record(result, pair, previous)
        if trace:
            result.trace.append(MergeStep(previous, pair, selected_count))
        if debug:
            assert_consistent(words, pair_counts, index)
    return result
