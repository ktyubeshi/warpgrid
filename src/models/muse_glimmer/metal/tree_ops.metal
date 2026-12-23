#include "tree_plan.metal"

// Materialize the conditional selector for all parents, not the raw logits.
// Index 0 owns the anchor. Rows 1..96 are (level-1)*16 + parent_rank + 1.
// Keep the reduction and rounding order of mg_df2_select_top16_greedy.
kernel void mg_tree_scores(
    device const float* top_v       [[buffer(0)]],
    device const int* top_i         [[buffer(1)]],
    device const bfloat* h_sel      [[buffer(2)]],
    device const bfloat* pred_cb    [[buffer(3)]],
    device const bfloat* succ_cb    [[buffer(4)]],
    device float* scores            [[buffer(5)]],
    constant MgDf2SelectParams& p   [[buffer(6)]],
    uint parent                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    if (parent >= kMgTreeScoreCount / 16u || p.nd != kMgTreeDraftDepth ||
        !p.sel_rank || p.sel_rank > 512u) return;
    const uint level = parent ? (parent - 1u) / 16u + 1u : 0u;
    const int pred = parent ? top_i[parent - 1u] : p.anchor_tok;
    const bool valid = pred >= 0 && uint(pred) < p.vocab_size;
    threadgroup float product[512];
    for (uint i = tid; i < p.sel_rank; i += 256u) {
        product[i] = valid ? float(pred_cb[ulong(pred) * p.sel_rank + i]) *
                              float(h_sel[level * p.sel_rank + i]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint offset = level * 16u + tid;
        const int child = top_i[offset];
        float score = as_type<float>(0x7fc00000u);
        if (valid && child >= 0 && uint(child) < p.vocab_size) {
            float correction = 0.0f;
            for (uint i = 0; i < p.sel_rank; ++i)
                correction += product[i] * float(succ_cb[ulong(child) * p.sel_rank + i]);
            score = top_v[offset] + correction;
        }
        scores[parent * 16u + tid] = score;
    }
}

// Resolve the path once. The 8 logical positions fit in a packed uint even
// when the budget is 15. An invalid plan can only compute inert scratch
// rows. It cannot reach gather or an out-of-range embedding address.
kernel void mg_tree_prepare(
    device const TreePlan& plan [[buffer(0)]],
    device int* tokens          [[buffer(1)]],
    device uint2* paths         [[buffer(2)]],
    device uint* ready          [[buffer(3)]],
    constant uint4& p           [[buffer(4)]],  // rows, vocabulary, generation, anchor
    uint i                      [[thread_position_in_grid]])
{
    if (i >= p.x || i >= 16u) return;
    ready[i] = 0;
    paths[i] = uint2(0);
    tokens[i] = 0;
    if (!mg_tree_ready(plan, p.x)) return;
    uint row = i, packed = 0, mask = 0;
    const uint depth = uint(plan.node[i].depth);
    if (depth > kMgTreeDraftDepth) return;
    for (uint n = 0; n <= depth; ++n) {
        device const TreeNode& node = plan.node[row];
        if (uint(node.depth) != depth - n || uint(node.token) >= p.y) return;
        mask |= 1u << row;
        packed |= row << ((depth - n) * 4u);
        if (n == depth) {
            if (row || node.parent != -1 || uint(node.token) != p.w) return;
        } else {
            if (uint(node.parent) >= row) return;
            row = uint(node.parent);
        }
    }
    if (mask != plan.node[i].ancestors_lo || plan.node[i].ancestors_hi) return;
    paths[i] = uint2(depth, packed);
    tokens[i] = plan.node[i].token;
    ready[i] = p.z;
}

// Only the scratch layout is indexed by physical node. Rotation follows
// depth. These keys and values become visible to the next dispatch.
kernel void mg_tree_qk(
    device bfloat* q              [[buffer(0)]],
    device const bfloat* k        [[buffer(1)]],
    device const bfloat* v        [[buffer(2)]],
    device bfloat* scratch_k      [[buffer(3)]],
    device bfloat* scratch_v      [[buffer(4)]],
    constant MgQkRopeParams& p    [[buffer(5)]],
    device const uint2* paths     [[buffer(6)]],
    device bfloat* grouped_q      [[buffer(7)]],
    constant uint& grouped        [[buffer(8)]],
    uint2 group                   [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint h = group.x, row = group.y;
    if (row >= p.T || p.HD != 128u || p.Hq != 32u || p.Hkv != 2u) return;
    const uint pos = p.start_pos + paths[row].x;
    if (h < p.Hq) {
        device bfloat* src = q + (row * p.Hq + h) * 128u;
        device bfloat* dst = grouped ? grouped_q + ((h / 16u * p.T + row) * 16u + h % 16u) * 128u : src;
        mg_head_qk_norm_rope_reg128(src, dst, pos, p.rope_theta, p.eps, p.qk_scale, lane);
    } else if (h < p.Hq + p.Hkv) {
        uint idx = (row * p.Hkv + h - p.Hq) * 128u;
        reinterpret_cast<device bfloat4*>(scratch_v + idx)[lane] =
            reinterpret_cast<device const bfloat4*>(v + idx)[lane];
        mg_head_qk_norm_rope_reg128(k + idx, scratch_k + idx, pos, p.rope_theta, p.eps, 1.0f, lane);
    }
}

struct MgTreeCommit {
    uint count, capacity, pos, rows;
    uint path[8];
};

kernel void mg_tree_gather_kv(
    device const bfloat4* keys     [[buffer(0)]],
    device const bfloat4* values   [[buffer(1)]],
    device bfloat4* cache_k        [[buffer(2)]],
    device bfloat4* cache_v        [[buffer(3)]],
    constant MgTreeCommit& p       [[buffer(4)]],
    uint2 tid                      [[thread_position_in_grid]])
{
    if (tid.x >= 64u || tid.y >= p.count || tid.y >= 8u || !p.capacity) return;
    const uint row = p.path[tid.y];
    if (row >= p.rows) return;
    const uint src = row * 64u + tid.x;
    const ulong dst = ulong((p.pos + tid.y) % p.capacity) * 64ul + tid.x;
    cache_k[dst] = keys[src];
    cache_v[dst] = values[src];
}

// Existing auxiliary storage reserves two non-overlapping spans. The
// incoming deferred commit ran before the draft, so rows [0,8) are free.
kernel void mg_tree_gather_taps(
    device bfloat4* taps         [[buffer(0)]],
    constant MgTreeCommit& p     [[buffer(1)]],
    constant uint2& shape        [[buffer(2)]], // tap stride (rows), width in bfloat4
    uint3 tid                    [[thread_position_in_grid]])
{
    if (tid.x >= shape.y || tid.y >= p.count || tid.y >= 8u) return;
    const uint row = p.path[tid.y];
    if (row >= p.rows) return;
    const ulong base = ulong(tid.z) * shape.x;
    taps[(base + tid.y) * shape.y + tid.x] = taps[(base + 16u + row) * shape.y + tid.x];
}
