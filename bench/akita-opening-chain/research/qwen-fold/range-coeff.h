// One slab. Reordering includes every read and scatter of the packed words.
static uint64_t coefficient(unsigned r, unsigned j, int t) {
    const int base[] = {11025, -12916, 1974, -84, 1};
    int64_t c = 1;
    for (unsigned i = 0; i < j; i++)
        c = c * (2 * r - i) / (i + 1);
    c *= base[r];
    for (unsigned i = 0; i < 2 * r; i++)
        c *= (i < j ? 1 - t : t);
    constexpr uint64_t p = 0xffffffffffffffc5ull;
    return uint64_t((__uint128_t(c < 0 ? p - uint64_t(-c) : uint64_t(c)) * 17509995351216488392ull) % p);
}
