// OWT 全量 BPE 的低内存实现。输入为“词的十六进制字节 出现次数”，输出有序合并规则。
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Token = uint16_t;
using Pair = uint32_t;
using Count = int64_t;
using Sequence = std::vector<Token>;

Pair make_pair_id(Token a, Token b) { return (Pair(a) << 16) | b; }
Token left(Pair p) { return p >> 16; }
Token right(Pair p) { return p & 65535; }

struct Word { Sequence tokens; Count frequency; };
struct Stats { Count count = 0; std::vector<uint32_t> words; };
struct Candidate { Count count; Pair pair; };

// 频次相同时，按两个 token 的实际字节比较（ID 的大小没有字典序含义）。
struct LowerPriority {
    const std::vector<std::string>* vocab;
    bool operator()(Candidate a, Candidate b) const {
        if (a.count != b.count) return a.count < b.count;
        auto& v = *vocab;
        if (left(a.pair) != left(b.pair)) return v[left(a.pair)] < v[left(b.pair)];
        return v[right(a.pair)] < v[right(b.pair)];
    }
};

int nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    throw std::runtime_error("invalid hex");
}

std::vector<Pair> sorted_pairs(const Sequence& tokens) {
    std::vector<Pair> pairs;
    pairs.reserve(tokens.size());
    for (size_t i = 1; i < tokens.size(); ++i)
        pairs.push_back(make_pair_id(tokens[i-1], tokens[i]));
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

bool merge_word(Sequence& tokens, Pair best, Token merged) {
    size_t out = 0;
    for (size_t i = 0; i < tokens.size();) {
        if (i+1 < tokens.size() && make_pair_id(tokens[i], tokens[i+1]) == best) {
            tokens[out++] = merged;
            i += 2;
        } else {
            tokens[out++] = tokens[i++];
        }
    }
    bool changed = out < tokens.size();
    tokens.resize(out);
    return changed;
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    std::ifstream input(argv[1]);
    std::ofstream output(argv[3]);
    int target = std::stoi(argv[2]);
    if (!input || !output || target < 257 || target > 65536) return 2;
    std::vector<std::string> vocab;
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, char(i));
    vocab.emplace_back("<|endoftext|>");
    std::unordered_map<std::string, Token> ids;
    for (size_t i = 0; i < vocab.size(); ++i) ids.emplace(vocab[i], Token(i));

    std::vector<Word> words;
    std::unordered_map<Pair, Stats> index;
    auto start = std::chrono::steady_clock::now();
    std::string hex;
    Count frequency;
    while (input >> hex >> frequency) {
        if (hex.size() % 2 || frequency <= 0) throw std::runtime_error("invalid count row");
        if (hex.size() <= 2) continue;
        Sequence tokens;
        tokens.reserve(hex.size()/2);
        for (size_t i = 0; i < hex.size(); i+=2)
            tokens.push_back(16*nibble(hex[i]) + nibble(hex[i+1]));
        auto word_id = static_cast<uint32_t>(words.size());
        for (auto pair : sorted_pairs(tokens)) {
            auto& s = index[pair];
            s.count += frequency;
            if (s.words.empty() || s.words.back() != word_id) s.words.push_back(word_id);
        }
        words.push_back({std::move(tokens), frequency});
    }
    if (!input.eof()) return 2;
    auto indexed = std::chrono::steady_clock::now();
    using Queue = std::priority_queue<Candidate, std::vector<Candidate>, LowerPriority>;
    Queue queue(LowerPriority{&vocab});
    auto rebuild = [&]() {
        Queue fresh(LowerPriority{&vocab});
        for (const auto& [pair, s] : index) fresh.push({s.count, pair});
        queue.swap(fresh);
    };
    rebuild();
    while (int(vocab.size()) < target && !queue.empty()) {
        auto best = queue.top();
        queue.pop();
        auto found = index.find(best.pair);
        if (found == index.end() || found->second.count != best.count) continue;
        auto bytes = vocab[left(best.pair)] + vocab[right(best.pair)];
        auto [entry, added] = ids.emplace(bytes, Token(vocab.size()));
        Token merged = entry->second;
        if (added) vocab.push_back(bytes);
        output << left(best.pair) << ' ' << right(best.pair) << ' ' << merged << '\n';
        auto affected = std::move(found->second.words);
        std::sort(affected.begin(), affected.end());
        affected.erase(std::unique(affected.begin(), affected.end()), affected.end());
        std::unordered_set<Pair> changed;
        for (auto id : affected) {
            auto& w = words[id];
            auto before = sorted_pairs(w.tokens);
            if (!merge_word(w.tokens, best.pair, merged)) continue; // 旧索引可能包含已消失的词对。
            auto after = sorted_pairs(w.tokens);
            size_t i = 0, j = 0;
            while (i < before.size() || j < after.size()) {
                Pair p = i == before.size() ? after[j] : before[i];
                if (j < after.size()) p = std::min(p, after[j]);
                auto a = i, b = j;
                while (i < before.size() && before[i] == p) ++i;
                while (j < after.size() && after[j] == p) ++j;
                Count old_n = i-a, new_n = j-b;
                if (old_n == new_n) continue;
                auto& stats = index[p];
                stats.count += (new_n-old_n)*w.frequency;
                if (old_n == 0) stats.words.push_back(id);
                changed.insert(p);
            }
        }
        for (auto p : changed) {
            Count count = index.at(p).count;
            if (count < 0) throw std::runtime_error("negative count");
            if (count == 0) index.erase(p);
            else queue.push({count,p});
        }
        if (queue.size() > 4*index.size()+1024) rebuild();
        if (vocab.size() % 4000 == 0) std::cerr << "vocab " << vocab.size() << '\n';
    }
    output.close();
    auto finished = std::chrono::steady_clock::now();
    using Seconds = std::chrono::duration<double>;
    std::ofstream timings(std::string(argv[3]) + ".timing");
    timings << "load_and_index_seconds " << Seconds(indexed-start).count() << '\n'
            << "merge_seconds " << Seconds(finished-indexed).count() << '\n';
    return int(vocab.size()) == target && output ? 0 : 1;
}
