#ifndef ZH_TN_H
#define ZH_TN_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Mandarin text normalisation (port of qora-voca-zh tiny_voca/zh_tn.normalize).
// UTF-8 in, UTF-8 out, NUL-terminated. Returns 0 on success, -1 when the result
// does not fit in cap bytes (out is then empty) or the input cannot be represented.
int tv_tn_normalize(const char *in, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif
