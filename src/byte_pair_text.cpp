/* Shared pretokenizer rules. Upstream notice retained conservatively. See NOTICE.md.
Original engine portions
MIT License

Copyright (c) 2026 Ekansh Jain

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Upstream material
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "qwen35b/byte_pair_text.hpp"

#include <unicode/regex.h>
#include <unicode/unistr.h>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace qwen35b {
namespace {

std::uint64_t pair_key(std::uint32_t left, std::uint32_t right) {
    return (std::uint64_t(left) << 32) | right;
}

std::unique_ptr<icu::RegexPattern> pretokenizer() {
    const std::string pattern =
        R"((?i:'(?:s|t|re|ve|m|ll|d))|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N})"
        R"(|[ ]?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexPattern> regex(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, status));
    if (U_FAILURE(status)) {
        throw std::runtime_error(std::string("could not create Unicode pretokenizer: ") + u_errorName(status));
    }
    return regex;
}

bool literal_byte(unsigned byte) {
    return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
}

}

struct BytePairText::Data {
    explicit Data(const ModelArchive & model) :
        vocabulary(model.strings("tokenizer.ggml.tokens")), types(model.integers("tokenizer.ggml.token_type")),
        pattern(pretokenizer()) {
        if (model.string("tokenizer.ggml.pre") != "qwen4" || vocabulary.size() != types.size()) {
            throw std::runtime_error("expected the Qwen4 byte-pair tokenizer");
        }
        by_spelling.reserve(vocabulary.size());
        for (std::uint32_t i = 0; i < vocabulary.size(); ++i) {
            by_spelling.try_emplace(vocabulary[i], i);
        }
        byte_of.fill(-1);
        unsigned extension = 256;
        for (unsigned value = 0; value < 256; ++value) {
            const unsigned symbol = literal_byte(value) ? value : extension++;
            byte_of.at(symbol) = value;
            std::string utf8;
            icu::UnicodeString(static_cast<UChar32>(symbol)).toUTF8String(utf8);
            byte_ids[value] = by_spelling.at(utf8);
        }
        const auto & rules = model.strings("tokenizer.ggml.merges");
        merges.reserve(rules.size());
        for (std::uint32_t rank = 0; rank < rules.size(); ++rank) {
            const std::string_view rule = rules[rank];
            const auto split = rule.find(' ');
            if (split == std::string_view::npos) {
                throw std::runtime_error("invalid GGUF tokenizer merge");
            }
            const auto left = rule.substr(0, split);
            const auto right = rule.substr(split + 1);
            const auto result = by_spelling.find(std::string(left) + std::string(right));
            if (result == by_spelling.end()) {
                continue;
            }
            merges.try_emplace(pair_key(by_spelling.at(left), by_spelling.at(right)), Rule{rank, result->second});
        }
    }

    struct Node { std::uint32_t token, version; std::size_t prev, next; };
    struct Choice {
        std::uint32_t rank;
        std::size_t left, right;
        std::uint32_t left_version, right_version, merged;
    };
    // Reuse storage across regex matches, never across requests or threads.
    struct Scratch {
        std::vector<Node> nodes;
        std::vector<Choice> queue;
    };

    void merge(std::string_view text, std::vector<std::uint32_t> & result, Scratch & scratch) const {
        if (text.empty()) return;
        if (text.size() == 1) {
            result.push_back(byte_ids[static_cast<std::uint8_t>(text.front())]);
            return;
        }
        auto & [nodes, queue] = scratch;
        nodes.clear();
        nodes.reserve(text.size());
        const auto end = text.size();
        for (std::size_t i = 0; i < end; ++i) {
            nodes.push_back({byte_ids[static_cast<std::uint8_t>(text[i])], 0, i == 0 ? end : i - 1, i + 1});
        }
        const auto worse = [](const Choice & a, const Choice & b) {
            return a.rank != b.rank ? a.rank > b.rank : a.left > b.left;
        };
        const auto enqueue = [&](std::size_t left) {
            if (left == end || nodes[left].next == end) {
                return;
            }
            const auto right = nodes[left].next;
            const auto rule = merges.find(pair_key(nodes[left].token, nodes[right].token));
            if (rule != merges.end()) {
                queue.push_back({rule->second.rank, left, right, nodes[left].version, nodes[right].version, rule->second.token});
                std::push_heap(queue.begin(), queue.end(), worse);
            }
        };
        for (std::size_t i = 0; i + 1 < end; ++i) {
            enqueue(i);
        }
        while (!queue.empty()) {
            std::pop_heap(queue.begin(), queue.end(), worse);
            const auto choice = queue.back();
            queue.pop_back();
            auto & left = nodes[choice.left];
            auto & right = nodes[choice.right];
            if (left.next != choice.right || left.version != choice.left_version || right.version != choice.right_version) {
                continue;
            }
            left.token = choice.merged;
            left.next = right.next;
            ++left.version;
            ++right.version;
            if (left.next != end) {
                nodes[left.next].prev = choice.left;
            }
            enqueue(left.prev);
            enqueue(choice.left);
        }
        for (std::size_t node = 0; node < end; node = nodes[node].next) {
            result.push_back(nodes[node].token);
        }
    }

    struct Rule { std::uint32_t rank; std::uint32_t token; };
    const Strings & vocabulary;
    const Numbers & types;
    std::unique_ptr<icu::RegexPattern> pattern;
    std::unordered_map<std::string_view, std::uint32_t> by_spelling;
    std::unordered_map<std::uint64_t, Rule> merges;
    std::array<std::uint32_t, 256> byte_ids{};
    std::array<int, 324> byte_of{};
};

BytePairText::BytePairText(const ModelArchive & model) : data_(std::make_unique<Data>(model)) {}
BytePairText::~BytePairText() = default;

std::vector<std::uint32_t> BytePairText::encode(std::string_view text) const {
    if (text.size() > std::size_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("prompt exceeds Unicode input limit");
    }
    const auto unicode = icu::UnicodeString::fromUTF8(icu::StringPiece(text.data(), static_cast<int>(text.size())));
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> matcher(data_->pattern->matcher(unicode, status));
    if (U_FAILURE(status)) {
        throw std::runtime_error("could not tokenize Unicode input");
    }
    std::vector<std::uint32_t> result;
    Data::Scratch scratch;
    std::string section;
    while (matcher->find(status)) {
        section.clear();
        matcher->group(status).toUTF8String(section);
        data_->merge(section, result, scratch);
    }
    if (U_FAILURE(status)) {
        throw std::runtime_error("Unicode prompt pretokenizer failed");
    }
    return result;
}

std::string BytePairText::decode_bytes(std::span<const std::uint32_t> ids) const {
    std::string output;
    for (const auto id : ids) {
        if (data_->types.at(id) == 3) {
            continue;
        }
        const auto token = icu::UnicodeString::fromUTF8(data_->vocabulary.at(id));
        for (int32_t offset = 0; offset < token.length(); ++offset) {
            const auto ch = token[offset];
            const auto value = ch < data_->byte_of.size() ? data_->byte_of[ch] : -1;
            if (value < 0) {
                throw std::runtime_error("unrecognized byte in tokenizer output");
            }
            output.push_back(static_cast<char>(value));
        }
    }
    return output;
}

std::string BytePairText::decode(std::span<const std::uint32_t> ids) const {
    const auto output = decode_bytes(ids);
    std::string utf8;
    icu::UnicodeString::fromUTF8(output).toUTF8String(utf8);
    return utf8;
}

std::uint32_t BytePairText::special(std::string_view spelling) const {
    const auto id = data_->by_spelling.at(spelling);
    if (data_->types.at(id) != 3) {
        throw std::invalid_argument("requested token is not a special token");
    }
    return id;
}

}
