#include "gnco.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t d = 4;
    double x0[4] = {2.5, -1.8, 3.1, -2.2};
    double shift[4] = {0.7, -0.4, 1.1, -0.9};
    double x[4] = {0};
    double g[4] = {0};

    /* Verify error handling on invalid inputs */
    if (gnco_create(NULL, d, 0.05, 53) != NULL) return 10;
    if (gnco_create(x0, d, -0.1, 53) != NULL) return 11;
    double bad[4] = {1.0, NAN, 0.0, 0.0};
    if (!isnan(gnco_pairwise_sum(bad, d))) return 12;
    if (!isnan(gnco_pairwise_dot(x0, bad, d))) return 13;

    GncoHandle *h = gnco_create(x0, d, 0.05, 53);
    if (!h) return 1;
    size_t mem0 = gnco_memory_scalars(h);
    if (mem0 < 5 * d || mem0 > 8 * d) { gnco_free(h); return 2; }
    if (gnco_ask(h, x, d + 1) == 0) { gnco_free(h); return 14; }
    if (gnco_tell(h, 1.0, bad, d, NULL) == 0) { gnco_free(h); return 15; }

    double f_init = 0.0, f_last = 0.0;
    for (int step = 0; step < 60; ++step) {
        if (gnco_ask(h, x, d) != 0) { gnco_free(h); return 3; }
        double f = 0.0;
        for (size_t i = 0; i < d; ++i) {
            double z = x[i] - shift[i];
            f += 0.5 * z * z + 0.1 * z * z * z * z;
            g[i] = z + 0.4 * z * z * z;
        }
        if (step == 0) f_init = f;
        f_last = f;
        GncoDiagnostics diag;
        if (gnco_tell(h, f, g, d, &diag) != 0 || !isfinite(diag.energy_ledger)) {
            gnco_free(h); return 4;
        }
        double pi_sum = 0.0;
        for (int k = 0; k < 5; ++k) pi_sum += diag.phase_weights[k];
        if (fabs(pi_sum - 1.0) > 1e-9) { gnco_free(h); return 16; }
    }

    /* Verify gnco_accept_escape roundtrip */
    if (gnco_accept_escape(h, shift, d, 0.0) != 0) { gnco_free(h); return 17; }
    if (gnco_ask(h, x, d) != 0 || fabs(x[0] - shift[0]) > 1e-12) { gnco_free(h); return 18; }
    size_t mem1 = gnco_memory_scalars(h);
    if (mem1 > 8 * d) { gnco_free(h); return 19; }

    double psum = gnco_pairwise_sum(x, d);
    gnco_free(h);
    if (!isfinite(psum) || !(f_last < 0.1 * f_init)) return 5;
    printf("cabi_smoke OK: f_init=%.6f f_last=%.6f mem=%zu\n", f_init, f_last, mem1);
    return 0;
}
