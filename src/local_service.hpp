#pragma once

#include "qwen35b/text_inference.hpp"

namespace qwen35b {

void serve_local(const ModelArchive & model, const Engram & engram, const ModelArchive & projector, unsigned port);

}
