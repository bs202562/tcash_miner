// CUDA-DJEZO, GPL-3.0. TCASH 2026-12-12: shared host/device layout.
// Modified 2026-12-14: raise the R8 output cap from 624 to 768 per bucket.
#pragma once
#include <stdint.h>

typedef uint64_t u64;
typedef uint32_t u32;
typedef uint16_t u16;
typedef uint8_t u8;
typedef unsigned char uchar;

struct packer_default;
struct packer_cantor;

#define MAXREALSOLS 9

struct scontainerreal
{
	u32 sols[MAXREALSOLS][512];
	u32 nsols;
};

#define WN	200
#define WK	9
#define NDIGITS		(WK+1)
#define DIGITBITS	(WN/(NDIGITS))
#define PROOFSIZE (1<<WK)
#define BASE (1<<DIGITBITS)
#define NHASHES (2*BASE)
#define HASHESPERBLAKE (512/WN)
#define HASHOUT (HASHESPERBLAKE*WN/8)
#define NBLOCKS ((NHASHES + HASHESPERBLAKE - 1) / HASHESPERBLAKE)
#define BUCKBITS (DIGITBITS - RB)
#define NBUCKETS (1 << BUCKBITS)
#define BUCKMASK (NBUCKETS - 1)
#define SLOTBITS (RB + 2)
#define SLOTRANGE (1 << SLOTBITS)
#define NSLOTS SM
#define SLOTMASK (SLOTRANGE - 1)
#define NRESTS (1 << RB)
#define RESTMASK (NRESTS - 1)
#define CANTORBITS (2 * SLOTBITS - 2)
#define CANTORMASK ((1 << CANTORBITS) - 1)
#define CANTORMAXSQRT (2 * NSLOTS)
#define RB8_NSLOTS 640
#define RB8_NSLOTS_LD 768
#define FD_THREADS 128
// TCASH (GPU1): all 32 lanes of a warp, for the *_sync warp intrinsics (CUDA 9 and newer).
#define FULL_MASK 0xffffffffu

typedef u32 proof[PROOFSIZE];


struct alignas(32) slot
{
	u32 hash[8];
};


struct alignas(16) slotsmall
{
	u32 hash[4];
};


struct alignas(8) slottiny
{
	u32 hash[2];
};


template <u32 RB, u32 SM>
struct equi
{
	slot round0trees[4096][RB8_NSLOTS];
	slot trees[1][NBUCKETS][NSLOTS];
	struct
	{
		slotsmall treessmall[NSLOTS];
		slottiny treestiny[NSLOTS];
	} round2trees[NBUCKETS];
	struct
	{
		slotsmall treessmall[NSLOTS];
		slottiny treestiny[NSLOTS];
	} round3trees[NBUCKETS];
	slotsmall treessmall[4][NBUCKETS][NSLOTS];
	slottiny treestiny[1][4096][RB8_NSLOTS_LD];
	u32 round4bidandsids[NBUCKETS][NSLOTS];
	union
	{
		u64 blake_h[8];
		u32 blake_h32[16];
	};
	struct
	{
		u32 nslots8[4096];
		u32 nslots0[4096];
		u32 nslots[9][NBUCKETS];
		scontainerreal srealcont;
	} edata;
};

// Select the original SM 5.0 configuration only for that target.
template<bool sm50>
struct Geometry {
    static constexpr u32 bits = sm50 ? 8 : 9;
    static constexpr u32 slots = sm50 ? 640 : 1248;
    static constexpr u32 threads = sm50 ? 512 : 640;
    using State = equi<bits, slots>;
};
