#pragma once

#include <cstdint>
#include <cstddef>

namespace akita_cuda {

using Rank = unsigned __int128;

#ifdef __CUDACC__
#define AKITA_RANK_HD __host__ __device__
#else
#define AKITA_RANK_HD
#endif

AKITA_RANK_HD inline Rank read_rank(const uint64_t* words, uint64_t offset, unsigned width) {
    Rank value = 0;
    for (unsigned used = 0; used < width;) {
        const unsigned shift = offset & 63;
        unsigned take = 64 - shift;
        if (take > width - used) take = width - used;
        uint64_t part = words[offset >> 6] >> shift;
        if (take < 64) part &= (uint64_t{1} << take) - 1;
        value |= Rank(part) << used;
        used += take;
        offset += take;
    }
    return value;
}

AKITA_RANK_HD inline bool split_rank(Rank rank, Rank pm1_space, Rank space, unsigned pm2,
                                     Rank& first, Rank& second) {
    if (rank >= space) return false;
    if (!pm2) {
        first = rank;
        second = 0;
    } else if (rank <= UINT64_MAX && pm1_space <= UINT64_MAX) {
        second = uint64_t(rank) / uint64_t(pm1_space);
        first = uint64_t(rank) - uint64_t(second) * uint64_t(pm1_space);
    } else {
        second = rank / pm1_space;
        first = rank - second * pm1_space;
    }
    return true;
}

template<class Term>
AKITA_RANK_HD inline void unrank(Rank rank, const Rank* table, unsigned rows, unsigned n,
                                 unsigned k, Term* out) {
    while (k) {
        const Rank* column = table + size_t(k) * rows;
        unsigned low = k - 1, high = n;
        while (low + 1 < high) {
            const unsigned mid = (low + high) / 2;
            if (column[mid] <= rank) low = mid;
            else high = mid;
        }
        out[--k].position = uint16_t(low);
        rank -= column[low];
        n = low;
    }
}

template<class Term>
AKITA_RANK_HD inline void map_complement(Term* terms, unsigned pm1, unsigned pm2) {
    unsigned skipped = 0;
    for (unsigned i = pm1; i < pm1 + pm2; ++i) {
        unsigned position = terms[i].position + skipped;
        while (skipped < pm1 && terms[skipped].position <= position) {
            ++skipped;
            ++position;
        }
        terms[i].position = uint16_t(position);
    }
}

#undef AKITA_RANK_HD
} // namespace akita_cuda
