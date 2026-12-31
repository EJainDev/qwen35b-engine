#include "qwen35b/attention_history.hpp"
#include "qwen35b/recurrent_state.hpp"
#include "../src/host_budget.hpp"
#include <iostream>
#include <thread>
#include <barrier>
#include <stdexcept>
using namespace qwen35b;
void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
int main() {
    {
        // Concurrent atomic charges, no actual multi-GB allocation.
        const auto amount = (host::available() - (1ull << 20)) / 4;
        std::barrier sync(5);
        std::atomic_int successful{0};
        std::array<std::jthread,4> threads;
        for (auto &t : threads) t = std::jthread([&] {
            host::acquire(amount);
            ++successful;
            sync.arrive_and_wait();
            sync.arrive_and_wait();
            host::release(amount);
        });
        sync.arrive_and_wait();
        require(successful == 4, "concurrent budget charge");
        bool rejected = false;
        try { host::acquire(host::available() + 1); } catch (const std::bad_alloc &) { rejected = true; }
        require(rejected, "budget overcharge succeeded");
        sync.arrive_and_wait();
    }
    for (size_t prefix : {3, 31, 32, 63, 1023, 1024, 1025}) {
        SparseAttention attention(1100, 32, 1, 32, 4, 16);
        CausalFilter filter(1, 3, 2);
        DeltaMemory recurrent(1, 1, 2);
        auto run = [](SparseAttention &a, CausalFilter &f, DeltaMemory &r, size_t token) {
            std::array<float,32> q{}, k{}, v{}, index{};
            for (size_t i = 0; i < q.size(); ++i) {
                q[i] = float((i + token) % 7) / 7;
                k[i] = float((i + token) % 5) / 5;
                v[i] = float((i + token) % 11) / 11;
                index[i] = float((i + token) % 13) / 13;
            }
            auto out = a.attend(q, k, v, index, index, {}, 32, 10000, 1e-6f, {token, token+2, token+4});
            auto c = f.advance(std::array{out[0]}, std::array{1.f, .5f, .25f});
            std::array<float,6> qkv{q[0],q[1],k[0],k[1],c[0],out[1]};
            return r.advance(qkv, std::array{.9f}, std::array{.5f}, 1e-6f);
        };
        for (size_t i = 0; i < prefix; ++i) run(attention, filter, recurrent, i+1);
        attention.save_text(3);
        require(attention.text_bytes(3) > 0, "checkpoint byte accounting");
        const auto f = filter;
        const auto r = recurrent;
        for (size_t i = 0; i < 8; ++i) run(attention, filter, recurrent, prefix+i+1);
        attention.restore_text(prefix,3,prefix);
        filter = f;
        recurrent = r;
        SparseAttention cold(1100, 32, 1, 32, 4, 16);
        CausalFilter cold_f(1,3,2);
        DeltaMemory cold_r(1,1,2);
        for (size_t i = 0; i < prefix; ++i) run(cold,cold_f,cold_r,i+1);
        for (size_t i = 0; i < 8; ++i) {
            auto x = run(attention,filter,recurrent,prefix+100+i);
            auto y = run(cold,cold_f,cold_r,prefix+100+i);
            require(x == y, "fork vs cold replay differs");
        }
        attention.drop_text(3);
        require(attention.text_bytes(3) == 0, "checkpoint not released");
    }
    std::cout << "concurrent host ledger and hybrid CPU checkpoint/cold replay at 7 boundaries passed\n";
}
