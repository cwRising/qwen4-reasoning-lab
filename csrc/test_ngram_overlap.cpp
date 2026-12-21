// Standalone C++ unit test (no Python). Built with sanitizers by `make -C csrc test`.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

extern "C" int ngram_overlap_flags(const char* const*, size_t, const char* const*, size_t, int, int, uint8_t*);

static std::vector<int> run(std::vector<std::string> test, std::vector<std::string> train, int n, int threads = 1) {
    std::vector<const char*> a, b;
    for (auto& s : test) a.push_back(s.c_str());
    for (auto& s : train) b.push_back(s.c_str());
    std::vector<uint8_t> out(train.size() + 1, 7);   // sentinel: must not be written past n_train
    int rc = ngram_overlap_flags(a.data(), a.size(), b.data(), b.size(), n, threads, out.data());
    assert(rc == 0);
    assert(out.back() == 7);
    return std::vector<int>(out.begin(), out.end() - 1);
}

int main() {
    assert((run({"a b c d e f"}, {"x a b c d y", "a b c", "f e d c b a"}, 4) == std::vector<int>{1, 0, 0}));
    assert((run({}, {"a b c"}, 2) == std::vector<int>{0}));
    assert((run({"a b c"}, {}, 2).empty()));
    assert((run({"a b"}, {"a b"}, 3) == std::vector<int>{0}));
    assert((run({"a b c"}, {"", "   "}, 2) == std::vector<int>{0, 0}));
    assert((run({"a b c"}, {"c b a"}, 2) == std::vector<int>{0}));
    // threaded path (>= 2048 rows) must agree with the single-threaded one
    std::vector<std::string> train;
    for (int i = 0; i < 5000; ++i) train.push_back("w" + std::to_string(i % 97) + " x y z w" + std::to_string(i % 13));
    assert(run({"w5 x y z w5"}, train, 5, 4) == run({"w5 x y z w5"}, train, 5, 1));
    // invalid arguments are rejected, not crashed on
    uint8_t o[1];
    assert(ngram_overlap_flags(nullptr, 1, nullptr, 1, 3, 1, o) == -1);
    assert(ngram_overlap_flags(nullptr, 0, nullptr, 0, 0, 1, o) == -1);
    std::puts("C++ tests passed");
    return 0;
}
