// CUDA-DJEZO, GPL-3.0. TCASH 2026-12-12: shared host/device layout.
// Modified 2026-12-14: raise the R8 output cap from 624 to 768 per bucket.
// Modified 2026-12-15: interleaved bucket tiles and new R2/R3 record formats.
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



// Adjacent buckets share an interleaved band of L entries per bucket.
// Keep logical indices unchanged, including indices followed by R9.
template<typename T, u32 Buckets, u32 Slots, u32 L>
struct bands {
    static_assert(Slots % L == 0, "incomplete tile");
    T data[Slots / L][Buckets][L];
#ifdef __CUDACC__
    struct row {
        bands* table;
        u32 bucket;
        __device__ __forceinline__ T& operator[](u32 i) const {
            return table->data[i / L][bucket][i % L];
        }
        __device__ __forceinline__ T* operator+(u32 i) const {
            return &(*this)[i];
        }
    };
    __device__ __forceinline__ row operator[](u32 b) { return row{this,b}; }
#endif
};

template <u32 RB, u32 SM>
struct equi
{
	bands<slot,4096,RB8_NSLOTS,16> round0trees;
	bands<slot,NBUCKETS,NSLOTS,16> trees[1];
	// R2 writes payload and back-reference in the same 32-byte sector.
    struct alignas(32) r2slot { slotsmall data, meta; };
    bands<r2slot,NBUCKETS,NSLOTS,16> round2trees;
	// R3 carries 129 hash bits plus a 31-bit parent reference.
    bands<slotsmall,NBUCKETS,NSLOTS,16> values3;
    bands<u32,NBUCKETS,NSLOTS,32> links3;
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
