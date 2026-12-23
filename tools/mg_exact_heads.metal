// The shared three-row source provides the stock QKVG and LM layouts.
// Add the two-row controls to this standalone library.
#define MG_ORDERED_HEADS 1
#include "mg_exact_gate.metal"
#undef MG_ORDERED_HEADS

MG_INT4_QKVG(2, "mg_exact_int4_qkvg_m2n2");
MG_INT4_LM(2, "mg_exact_int4_lm_m2n2");
