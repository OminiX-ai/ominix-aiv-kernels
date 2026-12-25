// =============================================================================
// ominix_aiv_all.cpp — Unified Ascend C (dav-c220-vec / Ascend 910B) AIV
//                      kernel suite for OminiX-DS4F-Ascend,
//                      OminiX-Mistral5-Ascend, and OminiX-Ascend.
//
// Zero Python, 100% AclGraph-capturable, compiled into a single standalone
// ELF via `scripts/build_elf.sh` (ccec + ld.lld).
// =============================================================================

#include "common/ominix_aiv_common.h"

using namespace AscendC;
using namespace ominix_aiv;

#include "norm_quant.inl"
#include "activations.inl"
#include "routing_reduction.inl"
#include "mxfp4_ssm.inl"
#include "ulysses_sp.inl"
