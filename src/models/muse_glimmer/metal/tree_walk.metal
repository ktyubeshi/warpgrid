// Included by tree_plan.metal for the optional Metal 4 GPU-only path.
// One serial encoder orders prepare, all verification layers, approval,
// every KV gather and finally the tap compaction. The host must preflight
// all capacities, zero the receipt before submission and check it again
// against an independent CPU walk before publishing anything.
struct MgTreeReceipt {
    TreeDecision walk;
    uint sequence, pos, rows, remaining;
};
static_assert(sizeof(MgTreeReceipt) == 284 && alignof(MgTreeReceipt) == 4 &&
              __builtin_offsetof(MgTreeReceipt, sequence) == 268, "tree receipt ABI");

// ctl = generation, start position, physical rows, remaining output budget.
// The live caller reserves eight logical inputs. Smaller positive remaining
// values are supported for independent walk tests only.
inline bool mg_tree_valid_control(uint4 ctl) {
    return ctl.x && ctl.y && ctl.y <= 0x7ffffff7u && (ctl.z == 8u || ctl.z == 16u) &&
           ctl.w && ctl.w <= 0x7fffffffu;
}

kernel void mg_tree_device_walk(
    device const TreePlan& plan   [[buffer(0)]],
    device const int* ids         [[buffer(1)]],
    device const float* scores    [[buffer(2)]],
    device const int* targets     [[buffer(3)]],
    device const uint* ready      [[buffer(4)]],
    device const int* tokens      [[buffer(5)]],
    device const uint2* paths     [[buffer(6)]],
    device MgTreeReceipt& out   [[buffer(7)]],
    constant TreePlanParams& p    [[buffer(8)]],
    constant uint4& ctl           [[buffer(9)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_width               [[threads_per_simdgroup]],
    uint3 group                   [[threadgroup_position_in_grid]],
    uint3 grid                    [[threadgroups_per_grid]],
    uint3 shape                   [[threads_per_threadgroup]])
{
    if (any(group != uint3(0u))) return;
    if (!tid) out = MgTreeReceipt{};
    if (simd_width != 32u || any(grid != uint3(1u)) || any(shape != uint3(32u, 1u, 1u))) {
        if (!tid) out.walk.error = kMgTreeBadLaunch;
        return;
    }
    uint error = mg_tree_params_error(p, false);
    if (!error && (!mg_tree_valid_control(ctl) || ctl.z != p.budget + 1u)) error = kMgTreeBadSize;
    if (!error) {
        // As in mg_tree_validate_sources, inspect even unvisited parents,
        // ranks and siblings. A single bad source rejects every write.
        bool bad_id = false, duplicate = false, nonfinite = false;
        for (uint i = tid; i < kMgTreeIdCount; i += 32u) {
            const int id = ids[i];
            bad_id |= uint(id) >= p.vocab_size;
            for (uint j = i & ~15u; j < i; ++j) duplicate |= ids[j] == id;
        }
        for (uint i = tid; i < kMgTreeScoreCount; i += 32u)
            nonfinite |= !mg_tree_finite(scores[i]);
        const bool stale = tid < ctl.z && ready[tid] != ctl.x;
        if (simd_any(bad_id)) error = kMgTreeBadId;
        else if (simd_any(duplicate)) error = kMgTreeDuplicateId;
        else if (simd_any(nonfinite)) error = kMgTreeNonfinite;
        else if (simd_any(stale)) error = kMgTreeBadPlan;
    }
    if (tid) return;
    if (error) {
        out.walk.error = error;
        return;
    }
    if (!mg_tree_validate_device(plan, p, false)) {
        out.walk.error = kMgTreeBadPlan;
        return;
    }
    // The complete topology is valid at this point. Check token/rank
    // provenance and the actual token and nibble path used in verification.
    // Integer ordering preserves the CPU guard even for subnormal costs.
    uint last = 0u;
    for (uint i = 0; i < ctl.z; ++i) {
        const TreeNode node = plan.node[i];
        const uint bits = as_type<uint>(plan.cost[i]);
        const uint magnitude = bits & 0x7fffffffu;
        const uint depth = uint(node.depth);
        const uint packed = i ? (paths[uint(node.parent)].y | (i << (4u * depth))) : 0u;
        if ((!i && magnitude) || (magnitude && (bits >> 31u)) || magnitude < last ||
            (i && ids[(depth - 1u) * kMgTreeWidth + uint(node.source_rank)] != node.token) ||
            tokens[i] != node.token || any(paths[i] != uint2(depth, packed))) {
            out.walk.error = kMgTreeBadPlan;
            return;
        }
        last = magnitude;
    }
    mg_tree_walk_validated(plan, targets, out.walk, p, ctl.w);
    if (!out.walk.valid) return;
    out.sequence = ctl.x;
    out.pos = ctl.y;
    out.rows = ctl.z;
    out.remaining = ctl.w;
}

// All errors and stale receipts leave both live rings and compact taps alone.
// The per-command decision is immutable from this point onwards.
inline bool mg_tree_accepted(device const MgTreeReceipt& receipt, uint4 ctl, uint j) {
    return mg_tree_valid_control(ctl) && receipt.sequence == ctl.x && receipt.pos == ctl.y &&
           receipt.rows == ctl.z && receipt.remaining == ctl.w &&
           receipt.walk.valid == 1u && !receipt.walk.error &&
           receipt.walk.count <= min(8u, ctl.w) && j < receipt.walk.count &&
           receipt.walk.path[j] < ctl.z;
}

// Binding 0 and 1 start at this layer's scratch offset. All four tensors
// are arrays of 256 BF16s per row. Use ushort4 to copy exact bits.
kernel void mg_tree_selected_kv(
    device const ushort4* keys           [[buffer(0)]],
    device const ushort4* values         [[buffer(1)]],
    device ushort4* cache_k              [[buffer(2)]],
    device ushort4* cache_v              [[buffer(3)]],
    device const MgTreeReceipt& result [[buffer(4)]],
    constant uint4& ctl                  [[buffer(5)]],
    constant uint& capacity              [[buffer(6)]],
    uint3 tid                            [[thread_position_in_grid]])
{
    if (tid.z || tid.x >= 64u || tid.y >= 8u || capacity < 8u ||
        !mg_tree_accepted(result, ctl, tid.y)) return;
    const uint src = result.walk.path[tid.y] * 64u + tid.x;
    const ulong dst = ulong((ctl.y + tid.y) % capacity) * 64ul + tid.x;
    cache_k[dst] = keys[src];
    cache_v[dst] = values[src];
}

// shape = row stride per tap, width in vectors of four BF16 elements.
// Host-checked shape and grid.z identify the actual tap allocation.
kernel void mg_tree_selected_taps(
    device ushort4* taps                 [[buffer(0)]],
    device const MgTreeReceipt& result [[buffer(1)]],
    constant uint4& ctl                  [[buffer(2)]],
    constant uint2& shape                [[buffer(3)]],
    uint3 tid                            [[thread_position_in_grid]])
{
    if (tid.x >= shape.y || tid.y >= 8u || shape.x < 16u + ctl.z ||
        !mg_tree_accepted(result, ctl, tid.y)) return;
    const ulong base = ulong(tid.z) * shape.x;
    taps[(base + tid.y) * shape.y + tid.x] =
        taps[(base + 16u + result.walk.path[tid.y]) * shape.y + tid.x];
}
