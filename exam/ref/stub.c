// Small stand-ins for the few ggml functions that the quantizer file needs, so that it can be tested alone.
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include "ggml.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
void ggml_abort(const char * f, int l, const char * fmt, ...) { va_list a; va_start(a, fmt); fprintf(stderr, "%s:%d: ", f, l); vfprintf(stderr, fmt, a); va_end(a); abort(); }
const char * ggml_type_name(enum ggml_type t) { (void)t; return "type"; }
static void sz(enum ggml_type t, size_t * b, size_t * n) {
    switch (t) {
        case GGML_TYPE_Q4_0: *b = sizeof(block_q4_0); *n = 32; break;
        case GGML_TYPE_Q4_1: *b = sizeof(block_q4_1); *n = 32; break;
        case GGML_TYPE_Q5_0: *b = sizeof(block_q5_0); *n = 32; break;
        case GGML_TYPE_Q5_1: *b = sizeof(block_q5_1); *n = 32; break;
        case GGML_TYPE_Q8_0: *b = sizeof(block_q8_0); *n = 32; break;
        case GGML_TYPE_Q2_K: *b = sizeof(block_q2_K); *n = 256; break;
        case GGML_TYPE_Q3_K: *b = sizeof(block_q3_K); *n = 256; break;
        case GGML_TYPE_Q4_K: *b = sizeof(block_q4_K); *n = 256; break;
        case GGML_TYPE_Q5_K: *b = sizeof(block_q5_K); *n = 256; break;
        case GGML_TYPE_Q6_K: *b = sizeof(block_q6_K); *n = 256; break;
        case GGML_TYPE_IQ4_NL: *b = sizeof(block_iq4_nl); *n = 32; break;
        case GGML_TYPE_IQ4_XS: *b = sizeof(block_iq4_xs); *n = 256; break;
        case GGML_TYPE_IQ2_XXS: *b = sizeof(block_iq2_xxs); *n = 256; break;
        case GGML_TYPE_IQ2_XS: *b = sizeof(block_iq2_xs); *n = 256; break;
        case GGML_TYPE_IQ2_S: *b = sizeof(block_iq2_s); *n = 256; break;
        case GGML_TYPE_IQ3_XXS: *b = sizeof(block_iq3_xxs); *n = 256; break;
        case GGML_TYPE_IQ3_S: *b = sizeof(block_iq3_s); *n = 256; break;
        default: fprintf(stderr, "unknown type %d\n", (int)t); abort();
    }
}
size_t ggml_type_size(enum ggml_type t) { size_t b, n; sz(t, &b, &n); return b; }
size_t ggml_row_size(enum ggml_type t, int64_t ne) { size_t b, n; sz(t, &b, &n); return b * (size_t)ne / n; }
