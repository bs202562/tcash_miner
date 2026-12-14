/*
 * tcash_eh_blake3.h: the BLAKE3 list hash of TCASH's Equihash (200, 9) (docs/plans/PLAN-POW-BLAKE3.md
 * §2), header-only C for every C and C++ consumer: nheqminer's cpu_tromp and cpu_generic, the
 * OpenCL (and later CUDA) host code, and the pool's equihashverify (which carries a copy of this
 * file; its test checks the copies are identical).
 *
 * List call g (0 <= g < 2^20) is the first bytes of BLAKE3's extendable output in derive_key mode
 * with the context string TCASH_EH_BLAKE3_CONTEXT, over the 140-byte Equihash input
 * header (108 bytes) || nonce (32 bytes) followed by le32(g): 144 bytes, one chunk. At the
 * compression level (PLAN-POW-BLAKE3 §2.3):
 *
 *   K   = the context key (a constant, TCASH_EH_BLAKE3_CONTEXT_KEY)
 *   cv1 = C(K,   input[0..64],   t=0, b=64, flags=CHUNK_START|DERIVE_KEY_MATERIAL = 65)[0..8]
 *   cv2 = C(cv1, input[64..128], t=0, b=64, flags=DERIVE_KEY_MATERIAL = 64)[0..8]
 *   call(g) = C(cv2, m, t=0, b=16, flags=CHUNK_END|ROOT|DERIVE_KEY_MATERIAL = 74), output words
 *             out[0..16] little-endian, m[0..3] = input[128..140] (nonce bytes 20..31) as LE words,
 *             m[3] = g, m[4..16] = 0.
 *
 * cv2 and the three tail words depend only on the input, so tcash_eh_blake3_init computes them
 * once per nonce and each call is one compression. Output words 8..15 include the feed-forward of
 * cv2 (out[i + 8] = v[i + 8] ^ cv2[i]); a kernel that forgets it computes wrong second entries.
 *
 * Only (200, 9)'s 50-byte calls are consensus for TCASH; tcash_eh_blake3_call_len gives up to 64
 * bytes for other Equihash parameters (one root compression, as in the Rust crate's generic path).
 * Words are loaded and stored with explicit byte shifts, so the result does not depend on the
 * host's byte order. Unsigned 32-bit arithmetic only.
 *
 * Licence: MIT (The TCASH developers), see infra/nheqminer/LICENSE_MIT. The compression function
 * is adapted from the official BLAKE3 C implementation (c/blake3_portable.c and c/blake3_impl.h,
 * github.com/BLAKE3-team/BLAKE3 1.8.9, by Jack O'Connor and Samuel Neves), released under
 * CC0-1.0, or Apache-2.0, or Apache-2.0 WITH LLVM-exception.
 */
#ifndef TCASH_EH_BLAKE3_H
#define TCASH_EH_BLAKE3_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Selects the list hash at run time (nheqminer --list-hash). */
#define TCASH_EH_LIST_HASH_BLAKE2B 0
#define TCASH_EH_LIST_HASH_BLAKE3 1

/* The context string (PLAN P80, PB-Q2): part of consensus once TCASH networks switch. */
#define TCASH_EH_BLAKE3_CONTEXT "TCASH 2026-12-06 Equihash 200,9 list hash"

/* BLAKE3(TCASH_EH_BLAKE3_CONTEXT) with key IV and flags DERIVE_KEY_CONTEXT, as words.
 * tcash_eh_blake3_selftest recomputes it from the string. */
static const uint32_t TCASH_EH_BLAKE3_CONTEXT_KEY[8] = {
    0x040dc055u, 0xddfd81dfu, 0xd47131e5u, 0x541256bfu,
    0x3f337bd1u, 0xe3c8da3fu, 0xa13b8471u, 0x28cfd7ddu,
};

#define TCASH_EH_BLAKE3_INPUT_LEN 140 /* header (108) || nonce (32) */
#define TCASH_EH_BLAKE3_CALL_LEN 50   /* Equihash (200, 9): two 25-byte entries per call */

enum {
    TCASH_EH_BLAKE3_CHUNK_START = 1,
    TCASH_EH_BLAKE3_CHUNK_END = 2,
    TCASH_EH_BLAKE3_ROOT = 8,
    TCASH_EH_BLAKE3_DERIVE_KEY_CONTEXT = 32,
    TCASH_EH_BLAKE3_DERIVE_KEY_MATERIAL = 64,
};

static const uint32_t TCASH_EH_BLAKE3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

static const uint8_t TCASH_EH_BLAKE3_MSG_SCHEDULE[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

/* Per-nonce state: the chaining value before the last block and nonce bytes 20..31. */
typedef struct {
    uint32_t cv2[8];
    uint32_t tail[3];
} tcash_eh_blake3_ctx;

static inline uint32_t tcash_eh_blake3_load32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void tcash_eh_blake3_store32(uint8_t *p, uint32_t w)
{
    p[0] = (uint8_t)w;
    p[1] = (uint8_t)(w >> 8);
    p[2] = (uint8_t)(w >> 16);
    p[3] = (uint8_t)(w >> 24);
}

static inline uint32_t tcash_eh_blake3_rotr32(uint32_t w, unsigned c)
{
    return (w >> c) | (w << (32 - c));
}

static inline void tcash_eh_blake3_g(uint32_t *s, int a, int b, int c, int d, uint32_t x, uint32_t y)
{
    s[a] = s[a] + s[b] + x;
    s[d] = tcash_eh_blake3_rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = tcash_eh_blake3_rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + y;
    s[d] = tcash_eh_blake3_rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = tcash_eh_blake3_rotr32(s[b] ^ s[c], 7);
}

/* The BLAKE3 compression function: all 16 output words. Block counter 0 (all of TCASH's
 * compressions are in the first chunk, and its output fits one root block). */
static inline void tcash_eh_blake3_compress(const uint32_t cv[8], const uint32_t m[16], uint32_t block_len,
                                            uint32_t flags, uint32_t out[16])
{
    uint32_t s[16];
    int r, i;
    for (i = 0; i < 8; i++) s[i] = cv[i];
    for (i = 0; i < 4; i++) s[8 + i] = TCASH_EH_BLAKE3_IV[i];
    s[12] = 0; /* counter, low */
    s[13] = 0; /* counter, high */
    s[14] = block_len;
    s[15] = flags;
    for (r = 0; r < 7; r++) {
        const uint8_t *sc = TCASH_EH_BLAKE3_MSG_SCHEDULE[r];
        tcash_eh_blake3_g(s, 0, 4, 8, 12, m[sc[0]], m[sc[1]]);
        tcash_eh_blake3_g(s, 1, 5, 9, 13, m[sc[2]], m[sc[3]]);
        tcash_eh_blake3_g(s, 2, 6, 10, 14, m[sc[4]], m[sc[5]]);
        tcash_eh_blake3_g(s, 3, 7, 11, 15, m[sc[6]], m[sc[7]]);
        tcash_eh_blake3_g(s, 0, 5, 10, 15, m[sc[8]], m[sc[9]]);
        tcash_eh_blake3_g(s, 1, 6, 11, 12, m[sc[10]], m[sc[11]]);
        tcash_eh_blake3_g(s, 2, 7, 8, 13, m[sc[12]], m[sc[13]]);
        tcash_eh_blake3_g(s, 3, 4, 9, 14, m[sc[14]], m[sc[15]]);
    }
    for (i = 0; i < 8; i++) {
        out[i] = s[i] ^ s[i + 8];
        out[i + 8] = s[i + 8] ^ cv[i];
    }
}

/* Loads up to 64 bytes as a zero-padded message block. */
static inline void tcash_eh_blake3_block(const uint8_t *bytes, size_t len, uint32_t m[16])
{
    uint8_t padded[64];
    int i;
    memset(padded, 0, sizeof(padded));
    memcpy(padded, bytes, len);
    for (i = 0; i < 16; i++) m[i] = tcash_eh_blake3_load32(padded + 4 * i);
}

/* Sets up the per-nonce state from the 140-byte Equihash input (header || nonce). */
static inline void tcash_eh_blake3_init_input(tcash_eh_blake3_ctx *ctx, const uint8_t input[TCASH_EH_BLAKE3_INPUT_LEN])
{
    uint32_t m[16], out[16], cv1[8];
    int i;
    tcash_eh_blake3_block(input, 64, m);
    tcash_eh_blake3_compress(TCASH_EH_BLAKE3_CONTEXT_KEY, m, 64,
                             TCASH_EH_BLAKE3_CHUNK_START | TCASH_EH_BLAKE3_DERIVE_KEY_MATERIAL, out);
    for (i = 0; i < 8; i++) cv1[i] = out[i];
    tcash_eh_blake3_block(input + 64, 64, m);
    tcash_eh_blake3_compress(cv1, m, 64, TCASH_EH_BLAKE3_DERIVE_KEY_MATERIAL, out);
    for (i = 0; i < 8; i++) ctx->cv2[i] = out[i];
    for (i = 0; i < 3; i++) ctx->tail[i] = tcash_eh_blake3_load32(input + 128 + 4 * i);
}

/* The same, from a 108-byte header and a 32-byte nonce held separately (nheqminer's solvers). */
static inline void tcash_eh_blake3_init(tcash_eh_blake3_ctx *ctx, const uint8_t header[108], const uint8_t nonce[32])
{
    uint8_t input[TCASH_EH_BLAKE3_INPUT_LEN];
    memcpy(input, header, 108);
    memcpy(input + 108, nonce, 32);
    tcash_eh_blake3_init_input(ctx, input);
}

/* All 16 output words of list call g (the form GPU-style code packs into 64-bit words). */
static inline void tcash_eh_blake3_call_words(const tcash_eh_blake3_ctx *ctx, uint32_t g, uint32_t out[16])
{
    uint32_t m[16] = {0};
    m[0] = ctx->tail[0];
    m[1] = ctx->tail[1];
    m[2] = ctx->tail[2];
    m[3] = g;
    tcash_eh_blake3_compress(ctx->cv2, m, 16,
                             TCASH_EH_BLAKE3_CHUNK_END | TCASH_EH_BLAKE3_ROOT | TCASH_EH_BLAKE3_DERIVE_KEY_MATERIAL, out);
}

/* The first out_len (at most 64) output bytes of list call g. */
static inline void tcash_eh_blake3_call_len(const tcash_eh_blake3_ctx *ctx, uint32_t g, uint8_t *out, size_t out_len)
{
    uint32_t words[16];
    uint8_t bytes[64];
    int i;
    tcash_eh_blake3_call_words(ctx, g, words);
    for (i = 0; i < 16; i++) tcash_eh_blake3_store32(bytes + 4 * i, words[i]);
    memcpy(out, bytes, out_len > 64 ? 64 : out_len);
}

/* List call g of Equihash (200, 9): 50 bytes, entries 2g and 2g + 1. */
static inline void tcash_eh_blake3_call(const tcash_eh_blake3_ctx *ctx, uint32_t g, uint8_t out[TCASH_EH_BLAKE3_CALL_LEN])
{
    tcash_eh_blake3_call_len(ctx, g, out, TCASH_EH_BLAKE3_CALL_LEN);
}

/* BLAKE3's context key for a context string of at most 64 bytes, as words. */
static inline int tcash_eh_blake3_context_key(const char *context, uint32_t key[8])
{
    uint32_t m[16], out[16];
    size_t len = strlen(context);
    int i;
    if (len > 64) return -1;
    tcash_eh_blake3_block((const uint8_t *)context, len, m);
    tcash_eh_blake3_compress(TCASH_EH_BLAKE3_IV, m, (uint32_t)len,
                             TCASH_EH_BLAKE3_CHUNK_START | TCASH_EH_BLAKE3_CHUNK_END | TCASH_EH_BLAKE3_ROOT |
                                 TCASH_EH_BLAKE3_DERIVE_KEY_CONTEXT,
                             out);
    for (i = 0; i < 8; i++) key[i] = out[i];
    return 0;
}

/* Vector V1 of tools/pow/equihash-blake3-vectors.json: header byte i = i, this nonce. */
static inline void tcash_eh_blake3_v1_input(uint8_t input[TCASH_EH_BLAKE3_INPUT_LEN])
{
    static const uint8_t nonce[32] = {
        0x00, 0x00, 0x00, 0x00, 0xb1, 0xb4, 0xb7, 0xba, 0xbd, 0xc0, 0xc3, 0xc6, 0xc9, 0xcc, 0xcf, 0xd2,
        0xd5, 0xd8, 0xdb, 0xde, 0xe1, 0xe4, 0xe7, 0xea, 0xed, 0xf0, 0xf3, 0xf6, 0xf9, 0xfc, 0xff, 0x02,
    };
    int i;
    for (i = 0; i < 108; i++) input[i] = (uint8_t)i;
    memcpy(input + 108, nonce, 32);
}

/* V1's calls 0, 1, 2 and 0xfffff (the device self-checks compare against the same four). */
static const uint32_t TCASH_EH_BLAKE3_V1_G[4] = {0, 1, 2, 0xfffff};
static const uint8_t TCASH_EH_BLAKE3_V1_OUT[4][TCASH_EH_BLAKE3_CALL_LEN] = {
    {0x78, 0x18, 0x8c, 0xf2, 0x15, 0xf6, 0x23, 0x5b, 0x09, 0x59, 0xfd, 0xe1, 0x07, 0xc8, 0xb5, 0xba, 0xe6,
     0x3b, 0x67, 0x42, 0xd8, 0xde, 0x2c, 0xeb, 0x77, 0x5e, 0x0e, 0x7d, 0xfc, 0x24, 0x6f, 0x3e, 0x90, 0xe9,
     0xe2, 0x25, 0xd9, 0xf2, 0xff, 0xe6, 0x19, 0x97, 0x40, 0xc2, 0x7c, 0x3e, 0xb4, 0x93, 0xb3, 0xf0},
    {0xd8, 0x71, 0x2f, 0x04, 0x32, 0xad, 0x1e, 0x70, 0x33, 0x6e, 0x1e, 0x78, 0x0c, 0xd9, 0x30, 0x7a, 0xe4,
     0xc0, 0x47, 0xa2, 0x43, 0xf5, 0x17, 0x4d, 0x9b, 0x82, 0x72, 0x4e, 0x4a, 0xa2, 0x7f, 0x41, 0xe8, 0xfb,
     0xe9, 0x1e, 0x73, 0x1a, 0x64, 0xbf, 0x00, 0x65, 0x7e, 0x06, 0x3f, 0xd0, 0x07, 0x76, 0xe6, 0x9c},
    {0x99, 0x01, 0x11, 0x26, 0xf8, 0x5e, 0x68, 0x08, 0x49, 0xc9, 0x1c, 0x8b, 0x7f, 0x02, 0xf3, 0x4b, 0xaa,
     0x70, 0x06, 0x5e, 0x1f, 0xda, 0x96, 0x1a, 0x45, 0xf3, 0x41, 0xca, 0xca, 0xbd, 0x23, 0xfd, 0xdc, 0x91,
     0xc1, 0x56, 0x8c, 0x5c, 0x43, 0x4b, 0xc7, 0xa7, 0x6c, 0xa1, 0xf2, 0xc4, 0xe0, 0x14, 0x17, 0x82},
    {0xe2, 0x38, 0x6e, 0xfb, 0x5c, 0xf1, 0x6d, 0xad, 0x9f, 0x9a, 0x2c, 0x56, 0x57, 0x71, 0x52, 0xa4, 0xd2,
     0xa5, 0x63, 0x5f, 0x2d, 0x24, 0x17, 0xf4, 0xfe, 0x5d, 0xdf, 0x29, 0xc0, 0xb0, 0x56, 0xf1, 0xf9, 0x68,
     0x6b, 0xc9, 0x9f, 0x3a, 0xff, 0x86, 0xe5, 0xd6, 0xde, 0x0a, 0x8b, 0x83, 0x66, 0xfb, 0xca, 0x7c},
};

/* 0 if the context key matches the context string and V1's four calls match; -1 otherwise.
 * Cheap (eight compressions): miners run it at start-up. */
static inline int tcash_eh_blake3_selftest(void)
{
    uint32_t key[8];
    uint8_t input[TCASH_EH_BLAKE3_INPUT_LEN], out[TCASH_EH_BLAKE3_CALL_LEN];
    tcash_eh_blake3_ctx ctx;
    int i;
    if (tcash_eh_blake3_context_key(TCASH_EH_BLAKE3_CONTEXT, key) != 0) return -1;
    if (memcmp(key, TCASH_EH_BLAKE3_CONTEXT_KEY, sizeof(key)) != 0) return -1;
    tcash_eh_blake3_v1_input(input);
    tcash_eh_blake3_init_input(&ctx, input);
    for (i = 0; i < 4; i++) {
        tcash_eh_blake3_call(&ctx, TCASH_EH_BLAKE3_V1_G[i], out);
        if (memcmp(out, TCASH_EH_BLAKE3_V1_OUT[i], sizeof(out)) != 0) return -1;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* TCASH_EH_BLAKE3_H */
