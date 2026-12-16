/* Native test for the exact input of the directed wrappers. Run in its
 * own process so even a failed test cannot affect any application thread. */
#include <float.h>
#include <math.h>
#include <mpfr.h>
#include <stdio.h>

int pharmsol_region_ieee(void);
double pharmsol_region_round(int, double, int);

static int ordinary(void) {
    double x = 0x1p-10;
    double lo = pharmsol_region_round(0, x, 0);
    double hi = pharmsol_region_round(0, x, 1);
    /* 1+x < exp(x) < 1/(1-x) for 0<x<1, with room for rounding. */
    return pharmsol_region_ieee() && lo > 1.0 + x && lo <= hi
        && hi < 1.0 / (1.0 - x)
        && isfinite(pharmsol_region_round(1, DBL_TRUE_MIN, 0))
        && isfinite(pharmsol_region_round(1, DBL_MAX, 1));
}

static int refused(void) {
    if (pharmsol_region_ieee()) return 0;
    for (int op = 0; op <= 6; op++) {
        for (int side = 0; side <= 1; side++) {
            if (!isnan(pharmsol_region_round(op, 0x1p-10, side))) return 0;
        }
    }
    return 1;
}

int main(void) {
    if (!ordinary()) return 1;
    mpfr_exp_t low = mpfr_get_emin(), high = mpfr_get_emax();
    if (mpfr_set_emin(-5) != 0) return 2;
    int bad_low = !refused();
    if (mpfr_set_emin(low) != 0 || !ordinary() || bad_low) return 3;
    if (mpfr_set_emax(10) != 0) return 4;
    int bad_high = !refused();
    if (mpfr_set_emax(high) != 0 || !ordinary() || bad_high) return 5;
    puts("MPFR exponent range guards and restoration passed.");
    return 0;
}
