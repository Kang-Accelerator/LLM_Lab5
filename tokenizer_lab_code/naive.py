"""基础版 BPE。每轮重新统计所有词，再合并最常见的相邻片段。"""

from collections import Counter
from itertools import pairwise

from .common import MergeStep, Pair, Sequence, TrainingResult, Word, check_record, initialize


def count_pairs(words: list[Word]) -> Counter[Pair]:
    """A1：如果 aaa 在语料中出现 3 次，它给 aa 贡献 2 × 3 次。"""
    counts = Counter()
    #每个word在内部计数
    for word in words:
        for pair in pairwise(word.tokens):
            #word frequency，word在语料里出现的次数
            counts[pair] += word.frequency
    return counts


def select_pair(pair_counts: Counter[Pair]) -> Pair | None:
    """A2：先比频次，平局时选字节对中字典序较大的那个。"""
    highest = max(pair_counts.values(), default=0)
    if highest <= 0:
        return None
    return max(pair for pair, count in pair_counts.items() if count == highest)


def merge_sequence(sequence: Sequence, pair: Pair) -> Sequence:
    """A3：从左往右合并。遇到 aaa 时，前两个 a 合并，第三个留到下一轮。"""
    merged = []
    i = 0
    while i < len(sequence):
        if sequence[i:i + 2] == pair:
            merged.append(pair[0] + pair[1])
            i += 2
        else:
            merged.append(sequence[i])
            i += 1
    return tuple(merged)


def record_merge(result: TrainingResult, pair: Pair) -> None:
    """A4：登记合并后的词条，并按训练顺序保存这条规则。"""
    #登记合并之后的token，负责分配连续 ID、复用已有词条和同步反向索引
    result.register_token(pair[0] + pair[1])
    result.merges.append(pair)


def train(
    counts: Counter[bytes],
    vocab_size: int,
    special_tokens: list[str] | None = None,
    *,
    trace: bool = False,
) -> TrainingResult:
    """每轮做一次合并，直到词表达到目标大小或所有词都无法继续合并。"""
    words, result = initialize(counts, vocab_size, special_tokens)
    while len(result.vocab) < vocab_size:
        pair_counts = count_pairs(words)
        pair = select_pair(pair_counts)
        if pair is None:
            break
        old_length = sum(len(word.tokens) for word in words)
        for word in words:
            word.tokens = merge_sequence(word.tokens, pair)
        if sum(len(word.tokens) for word in words) >= old_length:
            raise AssertionError("A2/A3 没有产生有效合并，请检查候选和序列更新")
        previous = len(result.merges)
        record_merge(result, pair)
        check_record(result, pair, previous)
        if trace:
            result.trace.append(MergeStep(previous, pair, pair_counts[pair]))
    return result
