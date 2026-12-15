// Modified 2026-12-15: share the first BLAKE3 column substeps across the CTA.
/*
 * tcash_round0.cuh: TCASH's round-0 code for cuda_djezo that is not BLAKE2b's hand-unrolled kernel:
 * the BLAKE3 Equihash list call (PLAN-POW-BLAKE3 §2.3, CHANGES POW-B3-4b), the entry layout
 * digit_first stores, and the BLAKE2b nonce-tail words (CHANGES POW-B3-4c). Every function
 * compiles both for the GPU (nvcc, __host__ __device__) and as plain C++ on the host, so
 * cuda_djezo/round0_host_test.cpp checks the same source against the pinned vectors and the shared
 * C helper (blake3/tcash_eh_blake3.h) without a GPU.
 *
 * Licence: MIT (The TCASH developers), see infra/nheqminer/LICENSE_MIT. Compiled into cuda_djezo,
 * which is GPL-3.0 as a whole.
 */
#pragma once

#include <stdint.h>

#if defined(__CUDACC__)
#define TCASH_R0_FN __host__ __device__ __forceinline__
#define TCASH_R0_UNROLL _Pragma("unroll")
#else
#define TCASH_R0_FN static inline
#define TCASH_R0_UNROLL
#endif

TCASH_R0_FN uint32_t tcash_r0_rotr32(uint32_t x, unsigned n)
{
#if defined(__CUDA_ARCH__)
	return __funnelshift_r(x, x, n);
#else
	return (x >> n) | (x << (32 - n));
#endif
}

// CUDA's __byte_perm(x, y, s) for selectors without the sign-replicate bit (the only ones used
// here): byte i of the result is byte (s >> 4i) & 7 of the 8 bytes y:x (x is bytes 0..3).
TCASH_R0_FN uint32_t tcash_r0_byte_perm(uint32_t x, uint32_t y, uint32_t s)
{
#if defined(__CUDA_ARCH__)
	return __byte_perm(x, y, s);
#else
	const uint64_t yx = ((uint64_t)y << 32) | x;
	uint32_t r = 0;
	for (int i = 0; i < 4; i++)
		r |= (uint32_t)((yx >> (8 * ((s >> (4 * i)) & 7))) & 0xff) << (8 * i);
	return r;
#endif
}

TCASH_R0_FN void tcash_r0_b3_g_first(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t x)
{
	a = a + b + x;
	d = tcash_r0_rotr32(d ^ a, 16);
	c = c + d;
	b = tcash_r0_rotr32(b ^ c, 12);
}

TCASH_R0_FN void tcash_r0_b3_g_last(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t y)
{
	a = a + b + y;
	d = tcash_r0_rotr32(d ^ a, 8);
	c = c + d;
	b = tcash_r0_rotr32(b ^ c, 7);
}

TCASH_R0_FN void tcash_r0_b3_g(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t x, uint32_t y)
{
	tcash_r0_b3_g_first(a, b, c, d, x);
	tcash_r0_b3_g_last(a, b, c, d, y);
}

TCASH_R0_FN uint32_t tcash_r0_blake3_iv(unsigned column)
{
	constexpr uint32_t iv[] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au};
	return iv[column];
}

TCASH_R0_FN uint32_t tcash_r0_blake3_tail_word(unsigned column)
{
	constexpr uint32_t tail[] = {0, 0, 16, 74};
	return tail[column];
}

// Column 1 is the only first-round column that depends on the per-thread word g.
TCASH_R0_FN void tcash_r0_blake3_column(unsigned column, uint32_t& a, uint32_t& b,
                                      uint32_t& c, uint32_t& d, uint32_t x, uint32_t y)
{
	c = tcash_r0_blake3_iv(column);
	d = tcash_r0_blake3_tail_word(column);
	tcash_r0_b3_g_first(a, b, c, d, x);
	const uint32_t ah = a, bh = b, ch = c, dh = d;
	tcash_r0_b3_g_last(a, b, c, d, y);
	a = column == 1 ? ah : a;
	b = column == 1 ? bh : b;
	c = column == 1 ? ch : c;
	d = column == 1 ? dh : d;
}

// BLAKE3 list call g of TCASH's Equihash (200, 9): the final compression of the one-chunk input
// header || nonce || le32(g) in derive_key mode (PLAN-POW-BLAKE3 §2.3). cv2 is the chaining value
// after the first 128 input bytes and tail the nonce bytes 20..31 as three little-endian words
// (both from tcash_eh_blake3_init on the host). Block length 16, counter 0, flags
// CHUNK_END | ROOT | DERIVE_KEY_MATERIAL = 74. Writes output words 0..12 (bytes 0..51; the call
// uses bytes 0..49). Words 8..12 include the feed-forward of cv2.
//
// In djezo's BLAKE2b layout (u64 h[j] = out[2j] | out[2j + 1] << 32), these are its v32[0..12],
// so digit_first's entry extraction (tcash_r0_entries) applies unchanged.
template <bool columns_ready>
TCASH_R0_FN void tcash_r0_blake3_compress(const uint32_t cv2[8], const uint32_t tail[3],
                                        uint32_t g, uint32_t s[16], uint32_t out[13])
{
	uint32_t m[16] = {tail[0], tail[1], tail[2], g, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
	TCASH_R0_UNROLL
	for (int r = 0; r < 7; r++) {
		if (columns_ready && r == 0)
			tcash_r0_b3_g_last(s[1], s[5], s[9], s[13], g);
		else {
			tcash_r0_b3_g(s[0], s[4], s[8], s[12], m[0], m[1]);
			tcash_r0_b3_g(s[1], s[5], s[9], s[13], m[2], m[3]);
			tcash_r0_b3_g(s[2], s[6], s[10], s[14], m[4], m[5]);
			tcash_r0_b3_g(s[3], s[7], s[11], s[15], m[6], m[7]);
		}
		tcash_r0_b3_g(s[0], s[5], s[10], s[15], m[8], m[9]);
		tcash_r0_b3_g(s[1], s[6], s[11], s[12], m[10], m[11]);
		tcash_r0_b3_g(s[2], s[7], s[8], s[13], m[12], m[13]);
		tcash_r0_b3_g(s[3], s[4], s[9], s[14], m[14], m[15]);
		// BLAKE3's message permutation (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8).
		uint32_t p[16] = {m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13],
		                  m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8]};
		TCASH_R0_UNROLL
		for (int i = 0; i < 16; i++) m[i] = p[i];
	}
	TCASH_R0_UNROLL
	for (int i = 0; i < 8; i++) out[i] = s[i] ^ s[i + 8];
	TCASH_R0_UNROLL
	for (int i = 0; i < 5; i++) out[8 + i] = s[8 + i] ^ cv2[i];
}

TCASH_R0_FN void tcash_r0_blake3_call(const uint32_t cv2[8], const uint32_t tail[3],
                                    uint32_t g, uint32_t out[13])
{
	uint32_t s[16];
	TCASH_R0_UNROLL
	for (unsigned i = 0; i < 4; ++i) {
		s[i] = cv2[i];
		s[4 + i] = cv2[4 + i];
		s[8 + i] = tcash_r0_blake3_iv(i);
		s[12 + i] = tcash_r0_blake3_tail_word(i);
	}
	tcash_r0_blake3_compress<false>(cv2, tail, g, s, out);
}

TCASH_R0_FN void tcash_r0_blake3_from_columns(const uint32_t cv2[8], const uint32_t tail[3],
                                            uint32_t g, const uint32_t first_columns[16], uint32_t out[13])
{
	uint32_t s[16];
	TCASH_R0_UNROLL
	for (unsigned i = 0; i < 16; ++i)
		s[i] = first_columns[i];
	tcash_r0_blake3_compress<true>(cv2, tail, g, s, out);
}

// Round 0's two entries of list call `block` from its output words v[0..12], exactly as djezo's
// BLAKE2b digit_first stores them: entry 0 is call bytes 0..24, entry 1 bytes 25..49. bucket[e]
// is the entry's first 12 bits; slot[e][0..5] hold its remaining bytes (entry 0: word k is bytes
// 4k+4, 4k+3, 4k+2, 4k+1 from low to high; entry 1: 4k+29 .. 4k+26), slot[e][6] = 0 and
// slot[e][7] the entry's index (2 * block + e).
TCASH_R0_FN void tcash_r0_entries(const uint32_t v[13], uint32_t block, uint32_t bucket[2], uint32_t slot[2][8])
{
	uint32_t bexor = tcash_r0_byte_perm(v[0], 0, 0x4012); // first 24 bits, big-endian
	bucket[0] = (bexor >> 12) & 0xfff;
	TCASH_R0_UNROLL
	for (int k = 0; k < 6; k++) slot[0][k] = tcash_r0_byte_perm(v[k], v[k + 1], 0x1234);
	slot[0][6] = 0;
	slot[0][7] = block << 1;

	bexor = tcash_r0_byte_perm(v[6], 0, 0x0123);
	bucket[1] = (bexor >> 12) & 0xfff;
	TCASH_R0_UNROLL
	for (int k = 0; k < 6; k++) slot[1][k] = tcash_r0_byte_perm(v[6 + k], v[7 + k], 0x2345);
	slot[1][6] = 0;
	slot[1][7] = (block << 1) + 1;
}

// The BLAKE2b list hash's last block is input bytes 128..143: nonce bytes 20..31 || le32(g). For
// djezo's digit_first (CHANGES POW-B3-4c): m0 = nonce bytes 20..27 (message word 0) and nn = nonce
// bytes 28..31 (the low half of message word 1, whose high half is g), little-endian.
TCASH_R0_FN void tcash_r0_blake2b_tail(const uint8_t nonce[32], uint64_t* m0, uint32_t* nn)
{
	uint64_t w = 0;
	for (int i = 7; i >= 0; i--) w = (w << 8) | nonce[20 + i];
	*m0 = w;
	*nn = (uint32_t)nonce[28] | ((uint32_t)nonce[29] << 8) | ((uint32_t)nonce[30] << 16) | ((uint32_t)nonce[31] << 24);
}
