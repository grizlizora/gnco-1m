#ifndef GNCO_H
#define GNCO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GncoHandle GncoHandle;

typedef struct {
    double rayleigh_lambda;
    double chaos_chi;
    double frenet_coherence;
    double energy_ledger;
    double tau_glass;
    double credit_balance;
    double phase_weights[5];
    int32_t basin_reset;
    int32_t escape_authorized;
    int32_t ledger_accepted;
} GncoDiagnostics;

GncoHandle *gnco_create(const double *x0_ptr, size_t dim, double eps_ovh, uint32_t mantissa_bits);
int32_t gnco_ask(const GncoHandle *handle, double *x_out, size_t dim);
int32_t gnco_tell(GncoHandle *handle, double f_val, const double *grad_ptr, size_t dim, GncoDiagnostics *diag_out);
int32_t gnco_accept_escape(GncoHandle *handle, const double *x_new_ptr, size_t dim, double f_new);
size_t gnco_memory_scalars(const GncoHandle *handle);
void gnco_free(GncoHandle *handle);

double gnco_pairwise_sum(const double *ptr, size_t len);
double gnco_pairwise_dot(const double *a, const double *b, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* GNCO_H */
