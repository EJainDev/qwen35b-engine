#pragma once
#include <string>
#include <string_view>

namespace qwen35b {
std::string seal_reasoning(std::string_view plaintext);
std::string open_reasoning(std::string_view encoded);
}
