#include "../src/route_checkpoint.hpp"
#include <filesystem>
#include <iostream>
#include <fstream>
#include <stdexcept>

using namespace qwen35b;
using namespace std::chrono_literals;
void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }

int main(int argc, char **argv) {
    require(argc == 3, "fixture and checkpoint directory required");
    std::filesystem::path dir(argv[2]);
    std::filesystem::create_directories(dir);
    setenv("QWEN35B_PREDICTOR_DIR", argv[2], 1);
    setenv("QWEN35B_PREDICTOR", "1", 1);
    setenv("QWEN35B_PREDICTOR_ACCURACY", "100", 1);
    ModelArchive model(argv[1]);
    std::array<float, RoutePredictor::width> row{};
    row.fill(0.1f);
    RoutePredictor::Ids labels{};
    std::iota(labels.begin(), labels.end(), 0);
    auto submit = [&](RoutePredictor &p, unsigned step, unsigned layer) {
        const auto deadline = RoutePredictor::Clock::now() + 5s;
        while (!p.offer(step, layer, row, labels, true, deadline)) {
            require(RoutePredictor::Clock::now() < deadline, "mailbox stalled");
            std::this_thread::sleep_for(50us);
        }
    };
    for (const unsigned distance : {1u, 2u, 39u}) {
        auto p = RoutePredictor::create(model, distance);
        require(bool(p) && p->converged() == 0, "fresh learner");
        for (unsigned step = 1; step <= 322; ++step) {
            submit(*p, step, 0);
            submit(*p, step, distance);
        }
        auto deadline = RoutePredictor::Clock::now() + 5s;
        while (!p->converged() && RoutePredictor::Clock::now() < deadline)
            std::this_thread::sleep_for(1ms);
        require(p->converged() == 1, "synthetic head did not freeze");
        p.reset(); // shutdown save
        p = RoutePredictor::create(model, distance);
        require(bool(p) && p->converged() == 1, "frozen head not restored");
        p.reset();
        const auto suffix = "-d" + std::to_string(distance) + ".bin";
        for (auto &entry : std::filesystem::directory_iterator(dir)) {
            if (!entry.path().string().ends_with(suffix)) continue;
            std::ofstream bad(entry.path(), std::ios::binary | std::ios::trunc);
            bad << "invalid";
        }
        p = RoutePredictor::create(model, distance);
        require(bool(p) && p->converged() == 0, "corrupt checkpoint accepted");
    }
    std::cout << "synthetic route predictor freeze, restart and corrupt reset passed at skips 0,1,38\n";
}
