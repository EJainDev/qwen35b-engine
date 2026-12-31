#pragma once

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen35b {

// One cache per server tokenizer. Only reuse a whole input to encode():
// a common byte prefix can tokenize differently after an edit at its end.
class PromptEncodingCache {
    using Tokens = std::vector<std::uint32_t>;
    struct Entry {
        std::string text;
        std::shared_ptr<const Tokens> ids;
        std::size_t bytes() const { return text.capacity() + ids->capacity() * sizeof(std::uint32_t); }
    };
    const std::size_t budget_;
    std::size_t used_ = 0;
    std::mutex mutex_;
    std::list<Entry> recent_;
    std::unordered_map<std::string_view, std::list<Entry>::iterator> index_;

    std::shared_ptr<const Tokens> find(std::string_view text) {
        const auto it = index_.find(text);
        if (it == index_.end()) return {};
        recent_.splice(recent_.begin(), recent_, it->second);
        return it->second->ids;
    }

public:
    explicit PromptEncodingCache(std::size_t budget = 8 * 1024 * 1024) : budget_(budget) {}

    template<class Tokenizer, class Consume>
    void encode(const Tokenizer & tokenizer, std::string_view text, Consume consume) {
        if (text.size() < 32 || text.size() > 512 * 1024 || text.size() > budget_) {
            consume(tokenizer.encode(text), false);
            return;
        }
        std::shared_ptr<const Tokens> hit;
        {
            std::lock_guard lock(mutex_);
            hit = find(text);
        }
        if (hit) {
            consume(*hit, true);
            return;
        }
        // Never hold the index lock across tokenization or prompt assembly.
        auto ids = std::make_shared<const Tokens>(tokenizer.encode(text));
        consume(*ids, false);
        Entry entry{std::string(text), std::move(ids)};
        if (entry.bytes() > budget_) return;
        std::lock_guard lock(mutex_);
        if (find(text)) return;
        while (recent_.size() >= 4096 || used_ > budget_ - entry.bytes()) {
            used_ -= recent_.back().bytes();
            index_.erase(recent_.back().text);
            recent_.pop_back();
        }
        recent_.push_front(std::move(entry));
        used_ += recent_.front().bytes();
        index_.emplace(recent_.front().text, recent_.begin());
    }
};

} // namespace qwen35b
