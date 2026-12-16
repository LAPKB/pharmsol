/* Directed elementary functions used by the optional regions feature.
 * Inputs are exact binary64 numbers. All calls are reentrant. No change
 * to the host rounding mode or MPFR's default precision is needed.
 */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <mpfr.h>

#if MPFR_VERSION < MPFR_VERSION_NUM(4, 1, 0)
#error "pharmsol regions requires MPFR 4.1 or later"
#endif

int pharmsol_region_ieee(void) {
    volatile double a = DBL_MIN;
    volatile double s = DBL_TRUE_MIN;
    return FLT_RADIX == 2 && DBL_MANT_DIG == 53 && sizeof(double) == 8
        && mpfr_buildopt_tls_p() && mpfr_get_emin() <= -1074
        && mpfr_get_emax() >= 1024 && fegetround() == FE_TONEAREST && a * 0.5 > 0 && s + s > s;
}

double pharmsol_region_round(int op, double x, int upper) {
    /* A caller or one of its workers can change the thread-local exponent
     * range after construction. In that case even the *input* may be
     * rounded before a directed operation. Never use that as an enclosure. */
    if (!isfinite(x) || !pharmsol_region_ieee()) return NAN;
    mpfr_t z;
    mpfr_init2(z, 128);
    mpfr_rnd_t r = upper ? MPFR_RNDU : MPFR_RNDD;
    if (mpfr_set_d(z, x, MPFR_RNDN) != 0) {
        mpfr_clear(z);
        return NAN;
    }
    switch (op) {
        case 0: mpfr_exp(z, z, r); break;
        case 1: mpfr_log(z, z, r); break;
        case 2: mpfr_sqrt(z, z, r); break;
        case 3: mpfr_const_pi(z, r); break;
        case 4: {
            /* log Phi(x). erfc decreases, so the argument rounds the
             * opposite way. sqrt(1/2) is multiplied by -x. */
            mpfr_rnd_t opposite = upper ? MPFR_RNDD : MPFR_RNDU;
            mpfr_set_d(z, 0.5, MPFR_RNDN);
            mpfr_sqrt(z, z, x > 0.0 ? r : opposite);
            mpfr_mul_d(z, z, -x, opposite);
            mpfr_erfc(z, z, r);
            mpfr_div_2ui(z, z, 1, r);
            mpfr_log(z, z, r);
            break;
        }
        case 5: mpfr_sin(z, z, r); break;
        case 6: mpfr_cos(z, z, r); break;
        default: mpfr_set_nan(z);
    }
    double result = mpfr_get_d(z, r);
    mpfr_clear(z);
    return result;
}
