// Minimal thin C ABI bridge to dmolina_cec2013lsgo (K2: zero core duplication, zero memory leak).

#include "Header.h"
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

struct CecHandle {
    Benchmarks *bench;
    int dim;
};

static Benchmarks *make_func(int func_id) {
    switch (func_id) {
        case 1: return new F1();
        case 2: return new F2();
        case 3: return new F3();
        case 4: return new F4();
        case 5: return new F5();
        case 6: return new F6();
        case 7: return new F7();
        case 8: return new F8();
        case 9: return new F9();
        case 10: return new F10();
        case 11: return new F11();
        case 12: return new F12();
        case 13: return new F13();
        case 14: return new F14();
        case 15: return new F15();
        default: return nullptr;
    }
}

extern "C" {

void *cec2013_create(int func_id, const char *data_dir) {
    if (data_dir == nullptr || data_dir[0] == '\0' || !std::filesystem::is_directory(data_dir)) return nullptr;
    auto xopt_path = std::filesystem::path(data_dir) / ("F" + std::to_string(func_id) + "-xopt.txt");
    if (!std::filesystem::exists(xopt_path)) return nullptr;
    Benchmarks *b = make_func(func_id);
    if (!b) return nullptr;
    b->set_data_dir(std::string(data_dir));
    int dim = (func_id == 13 || func_id == 14) ? 905 : 1000;
    // Warm-init internal rotation/shift buffers so ~Benchmarks() is always leak-free,
    // then reset run counters via nextRun().
    b->nextRun();
    std::vector<double> zero_buf(static_cast<size_t>(dim), 0.0);
    (void)b->compute(zero_buf.data());
    b->nextRun();
    return new CecHandle{b, dim};
}

int cec2013_dim(void *handle) {
    return handle ? static_cast<CecHandle *>(handle)->dim : 0;
}

int cec2013_bounds(void *handle, double *lo, double *hi) {
    if (!handle || !lo || !hi) return -1;
    auto *h = static_cast<CecHandle *>(handle);
    *lo = static_cast<double>(h->bench->getMinX());
    *hi = static_cast<double>(h->bench->getMaxX());
    return 0;
}

double cec2013_eval(void *handle, double *x) {
    if (!handle || !x) return NAN;
    auto *h = static_cast<CecHandle *>(handle);
    for (int i = 0; i < h->dim; ++i) {
        if (!std::isfinite(x[i])) return NAN;
    }
    return h->bench->compute(x);
}

void cec2013_free(void *handle) {
    if (!handle) return;
    auto *h = static_cast<CecHandle *>(handle);
    delete h->bench;
    delete h;
}

} // extern "C"
