// Host-only dispatch policy for the opt-in GDN prefill adapter.
#pragma once
#include <climits>
#include <cstddef>
#include <cstdint>
namespace strata::kernels {
enum class GdnMmaPath { unavailable, whole_head, slice32_one_block, slice32_two_blocks };
// Match the inspected upstream schedule: GA10x, Ada, Blackwell and DGX Spark.
constexpr bool gdn_mma_arch(int major, int minor) {
#if defined(STRATA_EXPERIMENTAL_SM60)
    // The Volta (sm_70) m8n8k4 arm of the adapter, this experimental build only; the ready-made
    // engine keeps exactly the upstream dispatch.
    if (major == 7 && minor == 0) return true;
#endif
    return (major == 8 && (minor == 6 || minor == 9)) || (major == 12 && (minor == 0 || minor == 1));
}
constexpr bool gdn_mma_hip_arch_match(const char* gcn, const char* target) {
    if (gcn == nullptr) return false;
    std::size_t i = 0;
    while (target[i] != '\0') {
        if (gcn[i] != target[i]) return false;
        ++i;
    }
    return gcn[i] == '\0' || gcn[i] == ':';
}
// AMD Wave32 WMMA architectures supported by gdn_mma_tiles.cuh: RDNA3 / RDNA3.5 (gfx11*) and RDNA4 (gfx1200/1201).
constexpr bool gdn_mma_hip_arch(const char* gcn) {
    return gdn_mma_hip_arch_match(gcn, "gfx1100") || gdn_mma_hip_arch_match(gcn, "gfx1101") ||
           gdn_mma_hip_arch_match(gcn, "gfx1102") || gdn_mma_hip_arch_match(gcn, "gfx1103") ||
           gdn_mma_hip_arch_match(gcn, "gfx1150") || gdn_mma_hip_arch_match(gcn, "gfx1151") ||
           gdn_mma_hip_arch_match(gcn, "gfx1200") || gdn_mma_hip_arch_match(gcn, "gfx1201");
}
constexpr bool gdn_mma_shape(int dim, int heads, int key_heads, int rows, bool snapshots) {
    return dim == 128 && key_heads == 16 && (heads == 16 || heads == 32 || heads == 48 || heads == 64) &&
           rows >= 64 && rows <= INT_MAX / heads && !snapshots;
}
constexpr GdnMmaPath gdn_mma_schedule(int multiprocessors, int heads) {
    if (multiprocessors <= 0 || heads <= 0) return GdnMmaPath::unavailable;
    if (int64_t(heads) * 2 > multiprocessors) return GdnMmaPath::whole_head;
    return int64_t(heads) * 4 <= multiprocessors ? GdnMmaPath::slice32_one_block : GdnMmaPath::slice32_two_blocks;
}
// RDNA3/RDNA4 provide 64 KiB LDS per workgroup; shared<16, 32> (~37.1 KiB) fits one block per CU, while
// whole_head (~91.1 KiB) and slice32_two_blocks (~74.2 KiB) exceed the 64 KiB LDS limit.
constexpr GdnMmaPath gdn_mma_hip_schedule(int multiprocessors, int heads) {
    if (multiprocessors <= 0 || heads <= 0) return GdnMmaPath::unavailable;
    return GdnMmaPath::slice32_one_block;
}
} // namespace strata::kernels
