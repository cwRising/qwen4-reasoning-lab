// Fast word n-gram overlap detection for benchmark decontamination.
//
// Given normalised texts (lowercase, words separated by single spaces - see qwen4lab.data.norm_text),
// flag every train text that shares at least one word n-gram with ANY test text.
//
// Exposed through a plain C ABI so Python can load it with ctypes (no pybind11 needed).
// N-grams are compared by 64-bit hash (word hash + O(1) rolling polynomial hash, open-addressing set). A collision
// would produce a false "overlap" (a train row dropped unnecessarily), never a missed leak.
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr uint64_t kBase = 0x100000001B3ULL | 1ULL;  // odd polynomial base

uint64_t splitmix(uint64_t x) {  // finalizer so word hashes are well mixed before the polynomial roll
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t hash_word(std::string_view w) {
    uint64_t h = kFnvOffset;
    for (unsigned char c : w) {
        h ^= c;
        h *= kFnvPrime;
    }
    return splitmix(h);
}

std::vector<uint64_t> word_hashes(const char* text) {
    std::vector<uint64_t> out;
    std::string_view s(text);
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && s[i] == ' ') ++i;
        size_t j = i;
        while (j < s.size() && s[j] != ' ') ++j;
        if (j > i) out.push_back(hash_word(s.substr(i, j - i)));
        i = j;
    }
    return out;
}

// Calls f(hash) for every window of n words using an O(1) rolling polynomial hash (mod 2^64).
// Order-dependent: "a b" and "b a" hash differently. f returns true to stop early.
template <class F>
void for_each_gram(const std::vector<uint64_t>& w, size_t n, F f) {
    if (w.size() < n) return;
    uint64_t pow = 1;
    for (size_t k = 1; k < n; ++k) pow *= kBase;
    uint64_t h = 0;
    for (size_t k = 0; k < n; ++k) h = h * kBase + w[k];
    if (f(h)) return;
    for (size_t i = n; i < w.size(); ++i) {
        h = (h - w[i - n] * pow) * kBase + w[i];
        if (f(h)) return;
    }
}

// Open-addressing hash set of 64-bit keys (0 is the empty marker, so key 0 is remapped to 1).
class HashSet {
public:
    explicit HashSet(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2) cap <<= 1;
        table_.assign(cap, 0);
        mask_ = cap - 1;
    }
    void insert(uint64_t h) {
        if (h == 0) h = 1;
        size_t i = slot(h);
        while (table_[i] != 0 && table_[i] != h) i = (i + 1) & mask_;
        table_[i] = h;
    }
    bool contains(uint64_t h) const {
        if (h == 0) h = 1;
        size_t i = slot(h);
        while (table_[i] != 0) {
            if (table_[i] == h) return true;
            i = (i + 1) & mask_;
        }
        return false;
    }

private:
    size_t slot(uint64_t h) const { return static_cast<size_t>(h ^ (h >> 29)) & mask_; }
    std::vector<uint64_t> table_;
    size_t mask_;
};

}  // namespace

extern "C" {

// Returns 0 on success, -1 on invalid arguments. out_flags[i] = 1 iff train text i overlaps a test n-gram.
// n_threads <= 0 selects hardware_concurrency().
int ngram_overlap_flags(const char* const* test_texts, size_t n_test,
                        const char* const* train_texts, size_t n_train,
                        int n, int n_threads, uint8_t* out_flags) {
    if (n <= 0 || out_flags == nullptr || (n_test && !test_texts) || (n_train && !train_texts)) return -1;
    const size_t gram = static_cast<size_t>(n);

    std::vector<std::vector<uint64_t>> test_words(n_test);
    size_t expected = 0;
    for (size_t t = 0; t < n_test; ++t) {
        test_words[t] = word_hashes(test_texts[t]);
        if (test_words[t].size() >= gram) expected += test_words[t].size() - gram + 1;
    }
    HashSet test_grams(expected);
    for (const auto& w : test_words)
        for_each_gram(w, gram, [&](uint64_t h) { test_grams.insert(h); return false; });
    test_words.clear();

    auto work = [&](size_t lo, size_t hi) {
        for (size_t r = lo; r < hi; ++r) {
            auto w = word_hashes(train_texts[r]);
            uint8_t hit = 0;
            for_each_gram(w, gram, [&](uint64_t h) { hit = test_grams.contains(h) ? 1 : 0; return hit != 0; });
            out_flags[r] = hit;
        }
    };

    size_t threads = n_threads > 0 ? static_cast<size_t>(n_threads) : std::thread::hardware_concurrency();
    if (threads == 0) threads = 1;
    if (threads > n_train) threads = n_train ? n_train : 1;
    if (threads <= 1 || n_train < 2048) {   // thread start-up is not worth it for small inputs
        work(0, n_train);
        return 0;
    }
    std::vector<std::thread> pool;
    const size_t chunk = (n_train + threads - 1) / threads;
    for (size_t t = 0; t < threads; ++t) {
        size_t lo = t * chunk, hi = lo + chunk < n_train ? lo + chunk : n_train;
        if (lo < hi) pool.emplace_back(work, lo, hi);
    }
    for (auto& th : pool) th.join();
    return 0;
}

int qwen4lab_native_abi_version(void) { return 1; }

}  // extern "C"
