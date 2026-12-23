// CPU-only tests. The wrapper, encoders, completion checks, planner and walk
// are real. Only the selector, device plan and target values are synthetic.
// The inherited host storage fits every shared payload (at most 8,192
// bytes). Only the encoded length and offset matter for private buffers.
@interface MgTreeMockBuffer : MgFakeSubmission
@property NSUInteger byteCount;
@property (nonatomic, weak) id<MTLDevice> device;
@property MTLStorageMode storageMode;
@end
@implementation MgTreeMockBuffer
- (NSUInteger)length { return self.byteCount; }
@end

@interface MgTreeMockPipeline : MgFakeSubmission
@property (nonatomic, copy) NSString* name;
@property NSUInteger width;
@end
@implementation MgTreeMockPipeline
- (NSDictionary*)functionConstantsDictionary { return nil; }
- (NSUInteger)threadExecutionWidth { return self.width; }
@end

@interface MgTreeMockQueue : MgFakeSubmission {
@public
    int issued, failAt, failAllocation, allocations, loaded;
    int qkCount, gatherCount, tapsCount, scoreCount, prepareCount, buildCount;
    std::vector<NSUInteger> contextRows;
    std::vector<MTLSize> canonicalGroups;
    Fault failure;
    std::function<void(int)> completed;
    std::vector<std::string> order;
    std::array<uint32_t,12> gather;
    std::array<uint32_t,4> prepare, walkCtl;
    int walks;
    __weak id<MTLBuffer> receipt;
    __weak id<MTLBuffer> bound[8], liveK[52], liveV[52], scratchK, scratchV;
    NSUInteger offset[8];
    NSString* pipeline;
    NSString* missing;
    NSString* narrow;
    NSString* limited;
    std::string eight;
}
@end
@implementation MgTreeMockQueue
- (NSUInteger)currentAllocatedSize { return 0; }
- (NSUInteger)recommendedMaxWorkingSetSize { return 1ull << 30; }
- (id<MTLFunction>)newFunctionWithName:(NSString*)name {
    ++loaded;
    if ([name isEqual:missing]) return nil;
    MgTreeMockPipeline* fn = [MgTreeMockPipeline new];
    fn.name = name;
    if ([name isEqual:limited]) fn.maxThreads = 128;
    fn.width = [name isEqual:narrow] ? 16 : 32;
    return (id<MTLFunction>)fn;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)fn error:(NSError**)error {
    return (id<MTLComputePipelineState>)fn;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (++allocations == failAllocation) return nil;
    MgTreeMockBuffer* buf = [MgTreeMockBuffer new];
    buf.byteCount = length;
    buf.device = (id<MTLDevice>)self;
    buf.storageMode = options == MTLResourceStorageModeShared ? MTLStorageModeShared : MTLStorageModePrivate;
    return (id<MTLBuffer>)buf;
}
- (id<MTLCommandBuffer>)commandBuffer {
    set_fault(self, ++issued == failAt ? failure : Fault::None);
    return [super commandBuffer];
}
- (void)waitUntilCompleted {
    [super waitUntilCompleted];
    if (self.status == MTLCommandBufferStatusCompleted && !self.reportError && completed)
        completed(issued);
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pso {
    [super setComputePipelineState:pso];
    pipeline = [(id)pso isKindOfClass:[MgTreeMockPipeline class]] ? [(MgTreeMockPipeline*)pso name] : nil;
    if (pipeline) {
        order.emplace_back(pipeline.UTF8String);
        for (auto& b : bound) b = nil;
    }
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)off atIndex:(NSUInteger)i {
    if (pipeline && i < 8) {
        bound[i] = buffer;
        offset[i] = off;
    }
}
- (void)setBytes:(const void*)data length:(NSUInteger)len atIndex:(NSUInteger)i {
    if ([pipeline isEqual:@"mg_tree_device_walk"] && i == 9) {
        CHECK(len == sizeof(walkCtl));
        std::memcpy(walkCtl.data(), data, len);
    }
    if ([pipeline isEqual:@"mg_tree_prepare"] && i == 4) {
        CHECK(len == sizeof(prepare));
        std::memcpy(prepare.data(),data,len);
    }
    if (([pipeline isEqual:@"mg_tree_gather_kv"] && i == 4) ||
        ([pipeline isEqual:@"mg_tree_gather_taps"] && i == 1)) {
        CHECK(len == sizeof(gather));
        std::memcpy(gather.data(),data,len);
    }
}
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    [super dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    if ([pipeline hasSuffix:@"_m8"]) {
        // Observe dispatches, not just the PSOs selected by the encoder.
        auto record = [&](char op, NSUInteger x, NSUInteger z, NSUInteger width = 128) {
            CHECK(groups.width == x && groups.height == 1 && groups.depth == z);
            CHECK(threads.width == width && threads.height == 1 && threads.depth == 1);
            eight += op;
        };
        if ([pipeline isEqual:@"mg_int4_qkvg_m8"]) record('Q',272,4);
        else if ([pipeline isEqual:@"mg_int4_o_m8"]) record('O',208,4);
        else if ([pipeline isEqual:@"mg_int4_gate_up_m8"]) record('G',624,1);
        else if ([pipeline isEqual:@"mg_int4_down_m8"]) record('D',208,8);
        else if ([pipeline isEqual:@"mg_splitk_reduce4_m8"]) record('4',104,1);
        else if ([pipeline isEqual:@"mg_splitk_reduce8_m8"]) record('8',104,1);
        else if ([pipeline isEqual:@"mg_post_norm_preload_m8"]) record('P',8,1,256);
        else CHECK(false);
    }
    if ([pipeline hasPrefix:@"mg_abs_"]) {
        CHECK(groups.width == 2 && groups.height <= 8 && groups.depth >= 1 &&
              groups.depth <= ink::kMgMaxAttnSplits && threads.width == 256);
        canonicalGroups.push_back(groups);
    }
    if ([pipeline isEqual:@"mg_tree_scores"]) {
        ++scoreCount;
        CHECK(groups.width == 97 && threads.width == 256);
        CHECK(bound[1].length >= 448 && bound[5].length >= 6208);
    } else if ([pipeline isEqual:@"mg_tree_build"]) {
        ++buildCount;
        CHECK(groups.width == 1 && threads.width == 32 && bound[2].length == sizeof(ink::TreePlan));
    } else if ([pipeline isEqual:@"mg_tree_prepare"]) {
        ++prepareCount;
        CHECK(prepare[2] && bound[0].length == sizeof(ink::TreePlan));
        CHECK(bound[2].length == prepare[0]*8 && bound[3].length == prepare[0]*4);
    } else if ([pipeline isEqual:@"mg_tree_qk"]) {
        const auto layer = qkCount++ % 52;
        if (!layer) { scratchK = bound[3]; scratchV = bound[4]; }
        CHECK(scratchK && scratchV && scratchK != scratchV);
        CHECK(bound[3] == scratchK && bound[4] == scratchV);
        CHECK(offset[3] == layer * prepare[0] * 512 && offset[3] == offset[4]);
        CHECK(groups.height == prepare[0] && threads.width == 32);
    } else if ([pipeline isEqual:@"mg_tree_device_walk"]) {
        ++walks;
        CHECK(groups.width == 1 && threads.width == 32 && walkCtl[0] == prepare[2]);
        CHECK(walkCtl[2] == prepare[0] && walkCtl[3] >= 8 && bound[7].length == 284);
        receipt = bound[7];
        CHECK(!*static_cast<const uint32_t*>(receipt.contents));
        CHECK(static_cast<const int32_t*>(bound[3].contents)[walkCtl[2]-1] == -1);
    } else if ([pipeline isEqual:@"mg_tree_selected_kv"]) {
        const auto layer = gatherCount++ % 52;
        CHECK(groups.height == 8 && threads.width == 64 && bound[4] == receipt);
        CHECK(bound[0] == scratchK && bound[1] == scratchV);
        CHECK(bound[2] == liveK[layer] && bound[3] == liveV[layer]);
        CHECK(offset[0] == layer * prepare[0] * 512 && offset[0] == offset[1]);
    } else if ([pipeline isEqual:@"mg_tree_selected_taps"]) {
        ++tapsCount;
        CHECK(groups.height == 8 && groups.depth == 1 && bound[1] == receipt);
        CHECK(threads.width == 128);
    } else if ([pipeline isEqual:@"mg_tree_gather_kv"]) {
        const auto layer = gatherCount++ % 52;
        CHECK(groups.height == gather[0] && gather[0] && gather[0] <= 8);
        CHECK(gather[3] == prepare[0] && gather[1] * 512 == liveK[layer].length);
        CHECK(bound[0] == scratchK && bound[1] == scratchV);
        CHECK(offset[0] == layer * gather[3] * 512 && offset[0] == offset[1]);
        CHECK(bound[2] == liveK[layer] && bound[3] == liveV[layer] && !offset[2] && !offset[3]);
        CHECK(bound[0] != bound[2] && bound[1] != bound[3]);
    } else if ([pipeline isEqual:@"mg_tree_gather_taps"]) {
        ++tapsCount;
        CHECK(groups.height == gather[0] && groups.depth == 1);
    }
}
- (void)dispatchThreads:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    if ([pipeline isEqual:@"mock_context"]) contextRows.push_back(groups.height);
}
@end

namespace {
using ink::MgTreeRound;
using ink::MgTreeMode;

struct TreeMock {
    MgTreeMockQueue* cmd = [MgTreeMockQueue new];
    MuseGlimmerModel model;
    decltype(MgTestAccess::impl(model)) p = MgTestAccess::impl(model);
    std::atomic<bool> cancelled{false};
    int cancelAt = 0, scoresWritten = 0, outputsWritten = 0;
    enum class Payload { None, Score, Ready, Unwritten, Plan, Target, FirstStop, FullPath };
    Payload payload = Payload::None;
    int corrupt_walk = 0;
    void gpu_storage(NSUInteger token_bytes = 64) {
        p->d_tokens = [cmd newBufferWithLength:token_bytes options:MTLResourceStorageModeShared];
        p->b_aux_taps = [cmd newBufferWithLength:2048*6656*2 options:MTLResourceStorageModePrivate];
        for (const auto& layer : p->layers) {
            ((MgFakeResidentBuffer*)layer.k_cache).device = p->dev;
            ((MgFakeResidentBuffer*)layer.v_cache).device = p->dev;
        }
        cmd->allocations = 0;
    }

    TreeMock() {
        configure(model,cmd,true);
        configure_tiled_int4(model,cmd);
        model.cfg.vocab_size = 202048;
        p->has_int4_weights = true;
        model.target_verify_capacity = 16;
        model.draft_k = 7;
        p->verify_v2_min_m = 9;
        p->gate_up_sg8_mode = ink::MgGateUpSg8Mode::TwoPlane;
        CHECK(p->layers.size() == 52);
        for (size_t i = 0; i < p->layers.size(); ++i) {
            auto& layer = p->layers[i];
            auto k = [MgFakeResidentBuffer new], v = [MgFakeResidentBuffer new];
            k.length = v.length = layer.slot_stride * 2;
            cmd->liveK[i] = layer.k_cache = (id<MTLBuffer>)k;
            cmd->liveV[i] = layer.v_cache = (id<MTLBuffer>)v;
        }
        p->p_attn_gqa_sram32 = (id<MTLComputePipelineState>)cmd;
        p->dev = (id<MTLDevice>)cmd;
        p->lib = (id<MTLLibrary>)cmd;
        p->df2_top_i = [cmd newBufferWithLength:448 options:MTLResourceStorageModeShared];
        p->df2_top_v = (id<MTLBuffer>)cmd;
        p->df2_sel_pred_cb = p->df2_sel_succ_cb = (id<MTLBuffer>)cmd;
        p->df2_sel_hproj = p->df2_h_sel = (id<MTLBuffer>)cmd;
        p->d_out_ids = [cmd newBufferWithLength:64 options:MTLResourceStorageModeShared];
        p->df2_kv_cap = 10240;
        auto tag = [MgTreeMockPipeline new];
        tag.name = @"mock_context";
        tag.width = 32;
        p->p_df2_concat_taps = (id<MTLComputePipelineState>)tag;
        cmd->allocations = 0;
        cmd->completed = [this](int n){ publish(n); };
    }
    ~TreeMock() {
        cmd->completed = {};
        model.set_inflight_hook(nullptr);
    }

    void configure_mode(const char* mode, const char* nodes = "7", bool permit_trace = false) {
        setenv("WARPGRID_MG_TREE_MODE",mode,1);
        setenv("WARPGRID_MG_TREE_NODES",nodes,1);
        model.configure_df2_tree(999,999,permit_trace);
    }
    void start(const char* mode = "cpu", const char* nodes = "7", bool permit_trace = false) {
        configure_mode(mode,nodes,permit_trace);
        CHECK(model.supports_dflash2_tree() && p->tree && cmd->allocations == 6);
        CHECK(p->tree->params.stop_count == 1 && p->tree->params.stop_ids[0] == 999);
    }
    bool run(MgTreeRound& result, int pos=4096, int k=7, int remaining=9, int slot=0, int anchor=42) {
        return model.run_df2_tree_round(anchor,pos,k,remaining,slot,result,&cancelled);
    }
    void publish(int n) {
        auto& x = *p->tree;
        const auto mode = model.df2_tree_config().effective;
        const bool chain = mode == MgTreeMode::Split;
        if (cmd->scoreCount > scoresWritten) {
            ++scoresWritten;
            std::span<int32_t> ids(static_cast<int32_t*>(p->df2_top_i.contents),ink::kMgTreeIdCount);
            std::span<float> scores(static_cast<float*>(x.scores.contents),ink::kMgTreeScoreCount);
            for (uint32_t i=0; i<ids.size(); ++i) ids[i] = int32_t(100+i);
            std::fill(scores.begin(),scores.end(),-100.0f);
            scores[0] = 0;
            if (payload != Payload::FullPath) scores[1] = 0;
            for (uint32_t row=1; row<97; ++row) scores[row*16+(row-1)%16] = 0;
            if (payload == Payload::Score) scores.back() = NAN;
            if (mode == MgTreeMode::Gpu) {
                ink::TreePlan plan{};
                ink::mg_tree_build(plan,x.params,ids,scores);
                std::memcpy(x.plan.contents,&plan,sizeof(plan));
            }
        }
        if (cmd->prepareCount > outputsWritten) {
            ++outputsWritten;
            CHECK(cmd->prepare[0] == x.rows && cmd->prepare[1] == 202048 &&
                  cmd->prepare[2] == x.sequence && cmd->prepare[3] == uint32_t(x.params.anchor));
            auto* ready = static_cast<uint32_t*>(x.ready.contents);
            if (payload != Payload::Unwritten) std::fill_n(ready,x.rows,x.sequence);
            if (payload == Payload::Ready) ready[x.rows-1] = x.sequence - 1;
            if (payload == Payload::Plan)
                static_cast<ink::TreePlan*>(x.plan.contents)->node[2].ancestors_lo ^= 2;
            auto* target = static_cast<int32_t*>(p->d_out_ids.contents);
            std::fill_n(target,x.rows,999);
            target[0] = chain ? 100 : 101;
            target[chain ? 1 : 2] = chain ? 116 : 117;
            target[chain ? 2 : 4] = chain ? 132 : 133;
            if (payload == Payload::FullPath) {
                for (int j=0; j<7; ++j) target[j] = 100+16*j;
                target[7] = 777;
            }
            if (payload == Payload::FirstStop) target[0] = 999;
            if (payload == Payload::Target) target[x.rows-1] = -1;
            if (cmd->receipt) {
                using Impl = std::remove_pointer_t<decltype(p)>;
                Impl::TreeReceipt r{};
                const auto* plan = static_cast<const ink::TreePlan*>(x.plan.contents);
                ink::mg_tree_walk(r.walk, *plan, x.params, {target, x.rows}, cmd->walkCtl[3]);
                std::memcpy(&r.sequence, cmd->walkCtl.data(), sizeof(cmd->walkCtl));
                switch (corrupt_walk) {
                case 1: --r.sequence; break;
                case 2: ++r.pos; break;
                case 3: --r.rows; break;
                case 4: --r.remaining; break;
                case 5: --r.walk.count; break;
                case 6: r.walk.path[1] ^= 1; break;
                case 7: r.walk.output[0] ^= 1; break;
                case 8: r.walk.valid = 0; break;
                case 9: r.walk.error = 1; break;
                case 10: return; // dropped publication
                }
                std::memcpy(x.receipt.contents, &r, sizeof(r));
            }
        }
        if (n == cancelAt) cancelled = true;
    }
};

// No test may change the flags seen by a later submission test.
struct TreeEnvironment {
    struct Var { const char* key; bool present; std::string value; };
    std::vector<Var> saved;
    TreeEnvironment() {
        for (auto key : {"WARPGRID_MG_TREE_GPU_WALK","WARPGRID_MG_TREE_MODE","WARPGRID_MG_TREE_NODES","WARPGRID_MG_TREE_TRACE",
                         "WARPGRID_MG_SPEC_POLICY","WARPGRID_MG_LOOKUP","WARPGRID_MG_W8_ROUTE","WARPGRID_MG_W14_TREE"}) {
            const char* old = std::getenv(key);
            saved.push_back({key,old != nullptr,old ? old : ""});
            unsetenv(key);
        }
        setenv("WARPGRID_MG_SPEC_POLICY","fixed",1);
    }
    ~TreeEnvironment() {
        for (const auto& v : saved) {
            if (v.present) setenv(v.key,v.value.c_str(),1);
            else unsetenv(v.key);
        }
    }
};

template<class F>
void tree_throws(F&& run, std::string_view match = {}) {
    try { run(); }
    catch (const std::exception& e) { CHECK(std::string_view(e.what()).find(match) != std::string_view::npos); return; }
    CHECK(false);
}

void tree_inert(TreeMock& t, const MgTreeRound& r) {
    CHECK(!r.rows && !r.count && !r.branches && !r.depth && !r.nonfirst && !r.accepted());
    CHECK(!t.p->tree || !t.p->tree->busy);
    CHECK(!t.p->tree_cpu_calls && !t.p->tree_gpu_calls && !t.p->tree_split_calls);
    CHECK(!t.p->inflight_hook && t.cmd.waits == t.cmd.commits);
    CHECK(t.model.df2_tree_trace_json().empty());
}

void tree_mode_guards() {
    TreeEnvironment env;
    {
        TreeMock t;
        t.model.configure_df2_tree(999,-1,false);
        CHECK(!t.model.df2_tree_config().explicit_mode);
        CHECK(!t.model.supports_dflash2_tree() && !t.p->tree && !t.cmd->loaded && !t.cmd->allocations);
        t.configure_mode("off");
        CHECK(t.model.df2_tree_config().explicit_mode);
        CHECK(!t.model.supports_dflash2_tree() && !t.p->tree && !t.cmd->loaded && !t.cmd->allocations);
        MgTreeRound r{};
        r.count = r.rows = 8;
        CHECK(!t.run(r) && !t.cmd->issued);
        tree_inert(t,r);
        tree_throws([&]{ t.configure_mode("guess"); });
        tree_throws([&]{ t.configure_mode("split","15"); });
        tree_throws([&]{ t.configure_mode("gpu","31"); });
        tree_throws([&]{ t.configure_mode("shadow"); });
        t.configure_mode("shadow","7",true);
        CHECK(t.model.df2_tree_config().effective == MgTreeMode::Shadow && !t.p->tree && !t.cmd->loaded);
        setenv("WARPGRID_MG_TREE_TRACE","1",1);
        tree_throws([&]{ t.configure_mode("gpu"); });
        unsetenv("WARPGRID_MG_TREE_TRACE");
        setenv("WARPGRID_MG_W14_TREE","1",1);
        tree_throws([&]{ t.configure_mode("cpu"); });
        unsetenv("WARPGRID_MG_W14_TREE");
        tree_throws([&]{ t.model.configure_df2_tree(202048,-1,false); });
        CHECK(!t.p->tree && !t.cmd->loaded);
    }
    auto deny = [](const char* reason, auto mutate) {
        TreeMock t;
        mutate(t);
        t.configure_mode("gpu","15");
        CHECK(!t.model.supports_dflash2_tree() && !t.p->tree && !t.cmd->allocations);
        CHECK(std::string_view(t.model.df2_tree_config().reason) == reason);
        CHECK((t.cmd->loaded > 0) == (std::string_view(reason) == "pipeline"));
        MgTreeRound r{};
        CHECK(!t.run(r) && !t.cmd->issued);
        tree_inert(t,r);
    };
    deny("draft",[](TreeMock& t){ t.p->df2_loaded = false; });
    deny("draft",[](TreeMock& t){ t.model.draft_k = 6; });
    deny("draft",[](TreeMock& t){ t.p->df2_sel_rank = 513; });
    deny("draft",[](TreeMock& t){ t.p->df2_block = 7; });
    deny("draft",[](TreeMock& t){ t.p->gpu_df2_verify_mode = ink::MgGpuDf2VerifyMode::Selector; });
    deny("route",[](TreeMock& t){ t.model.spec_ngram = true; });
    setenv("WARPGRID_MG_LOOKUP","shadow",1);
    deny("route",[](TreeMock&){});
    unsetenv("WARPGRID_MG_LOOKUP");
    setenv("WARPGRID_MG_SPEC_POLICY","draft",1);
    deny("policy",[](TreeMock&){});
    setenv("WARPGRID_MG_SPEC_POLICY","fixed",1);
    deny("projection",[](TreeMock& t){ t.p->linear_multi_m_max = 8; });
    deny("projection",[](TreeMock& t){ t.p->sg8_mode = 0; });
    deny("projection",[](TreeMock& t){ t.p->verify_v2_min_m = 0; });
    deny("projection",[](TreeMock& t){ t.p->verify_v2_min_m = 4; });
    deny("projection",[](TreeMock& t){ t.p->gate_up_sg8_mode = ink::MgGateUpSg8Mode::Off; });
    deny("profile",[](TreeMock& t){ t.p->has_int4_weights = false; });
    deny("profile",[](TreeMock& t){ t.p->has_nvfp4_weights = true; });
    deny("profile",[](TreeMock& t){ t.model.max_slots = 2; });
    deny("profile",[](TreeMock& t){ t.model.num_snapshots = 1; });
    deny("profile",[](TreeMock& t){ t.p->metal4_lib = false; });
    deny("profile",[](TreeMock& t){ t.p->layers[1].q_proj.is_int4 = false; });
    for (auto mode : {"cpu","gpu"}) {
        TreeMock t;
        t.p->p_attn_gqa_sram32 = nil;
        t.configure_mode(mode,"15");
        CHECK(!t.model.supports_dflash2_tree() && !t.cmd->loaded && !t.cmd->allocations);
        CHECK(std::string_view(t.model.df2_tree_config().reason) == "attention");
        MgTreeRound r{};
        CHECK(!t.run(r,1) && !t.cmd->issued);
        t.start(mode,"7");
        CHECK(t.run(r,1) && r.rows == 8);
    }
    deny("capacity",[](TreeMock& t){ t.model.target_verify_capacity = 15; });
    deny("capacity",[](TreeMock& t){ ((MgTreeMockBuffer*)t.p->d_out_ids).byteCount = 63; });
    deny("capacity",[](TreeMock& t){ ((MgTreeMockBuffer*)t.p->df2_top_i).byteCount = 447; });
    deny("pipeline",[](TreeMock& t){ t.cmd->missing = @"mg_tree_gather_taps"; });
    deny("pipeline",[](TreeMock& t){ t.cmd->narrow = @"mg_tree_build"; });
    for (int short_field = 0; short_field < 4; ++short_field) {
        TreeMock t;
        const size_t n = short_field < 2 ? size_t(t.model.cfg.vocab_size) :
                         short_field == 2 ? size_t(t.p->df2_hidden) : 7u;
        auto b = [MgFakeResidentBuffer new];
        b.length = n * t.p->df2_sel_rank * 2 - 1;
        switch (short_field) {
            case 0: t.p->df2_sel_pred_cb = (id<MTLBuffer>)b; break;
            case 1: t.p->df2_sel_succ_cb = (id<MTLBuffer>)b; break;
            case 2: t.p->df2_sel_hproj = (id<MTLBuffer>)b; break;
            case 3: t.p->df2_h_sel = (id<MTLBuffer>)b; break;
        }
        tree_throws([&]{ t.configure_mode("gpu","15"); },"selector storage");
        CHECK(!t.p->tree && !t.cmd->loaded && !t.cmd->allocations && !t.cmd->issued);
    }
    for (int allocation : {1,3,6}) {
        TreeMock t;
        t.cmd->failAllocation = allocation;
        tree_throws([&]{ t.start("gpu"); },"allocation failed");
        CHECK(!t.p->tree && !t.model.supports_dflash2_tree() && !t.cmd->issued);
    }
}

void tree_round_guards() {
    TreeMock t;
    t.start("gpu","15");
    tree_throws([&]{ t.configure_mode("gpu","15"); },"twice");
    MgTreeRound r{};
    r.count = r.rows = 7;
    bool hooked = false;
    t.model.set_inflight_hook([&]{ hooked = true; });
    for (int rem = 0; rem < 8; ++rem) CHECK(!t.run(r,4096,7,rem));
    CHECK(!t.run(r,0) && !t.run(r,16377) && !t.run(r,INT32_MAX));
    CHECK(!t.run(r,4096,6) && !t.run(r,4096,7,8,1));
    CHECK(!t.run(r,4096,7,8,0,-1) && !t.run(r,4096,7,8,0,202048));
    t.model.target_verify_capacity = 15;
    CHECK(!t.run(r));
    t.model.target_verify_capacity = 16;
    t.p->df2_aux_stride = 31;
    CHECK(!t.run(r));
    t.p->df2_aux_stride = 2048;
    CHECK(!t.cmd->issued && !t.p->tree->sequence && !hooked && t.p->inflight_hook && !r.rows && !r.count);
    t.model.set_inflight_hook(nullptr);
    t.p->df2_precommitted_len[0] = 1;
    tree_throws([&]{ t.run(r); },"inconsistent");
    t.p->df2_precommitted_len[0] = 0;
    t.p->short_tile.rows = 128;
    tree_throws([&]{ t.run(r); },"inconsistent");
    t.p->short_tile.rows = 0;
    CHECK(!t.cmd->issued);
    tree_inert(t,r);
    // N15 uses sixteen scratch rows but requires only eight input positions.
    CHECK(t.run(r,16376,7,8) && r.rows == 16 && r.count == 4 && t.cmd->qkCount == 52);
}

void tree_success(const char* mode, const char* nodes) {
    TreeMock t;
    setenv("WARPGRID_MG_TREE_TRACE","1",1);
    t.start(mode,nodes,true);
    unsetenv("WARPGRID_MG_TREE_TRACE");
    auto cmd = t.cmd;
    const bool gpu = std::string_view(mode) == "gpu", chain = std::string_view(mode) == "split";
    const int rows = std::atoi(nodes)+1;
    CHECK(t.model.df2_tree_config().scratch_bytes == size_t(rows)*(52*256*4+12)+6208+920);
    t.model.commit_dspark_context(1,4095);
    CHECK(t.model.has_pending_dspark_commit() && !cmd->issued);
    // A declined attempt must leave the pending descriptor and hook for fallback.
    int calls = 0;
    t.model.set_inflight_hook([&]{
        CHECK(!cmd->gatherCount && cmd.commits == (gpu ? 1 : 2) && cmd.waits == cmd.commits - 1);
        MgTreeRound nested{};
        tree_throws([&]{ t.run(nested); },"inconsistent");
        ++calls;
    });
    MgTreeRound r{};
    CHECK(!t.run(r,4096,7,7) && t.model.has_pending_dspark_commit() && t.p->inflight_hook);
    CHECK(t.run(r) && !r.cancelled && !t.p->tree->busy && !t.model.has_pending_dspark_commit());
    CHECK(!t.p->inflight_hook && calls == 1 && cmd.waits == (gpu ? 2 : 3) && cmd.commits == cmd.waits);
    CHECK(r.rows == rows && r.count == 4 && r.accepted() == 3 && r.next() == 999);
    CHECK(r.input[0] == 42 && r.input[1] == (chain?100:101) && r.output[2] == (chain?132:133));
    CHECK(r.nonfirst == (chain?0:3) && (r.branches > 0) == !chain);
    CHECK(t.p->tree_gpu_calls == uint64_t(gpu) && t.p->tree_cpu_calls == uint64_t(!gpu && !chain) &&
          t.p->tree_split_calls == uint64_t(chain));
    CHECK(cmd->scoreCount == 1 && cmd->buildCount == int(gpu) && cmd->prepareCount == 1);
    CHECK(cmd->qkCount == 52 && cmd->gatherCount == 52 && cmd->tapsCount == 1);
    CHECK(cmd->order.front() == "mock_context" && cmd->order.back() == "mock_context");
    CHECK((cmd->contextRows == std::vector<NSUInteger>{1,4}));
    CHECK(cmd->gather[0] == 4 && cmd->gather[2] == 4096 && cmd->gather[3] == uint32_t(rows));
    for (int i = 0; i < 4; ++i) {
        CHECK(cmd->gather[4+i] == uint32_t(chain ? i : 2*i));
        if (i) CHECK(r.input[i] == r.output[i-1]);
    }
    CHECK(!t.model.df2_tree_trace_json().empty());
    t.payload = TreeMock::Payload::FirstStop;
    CHECK(t.run(r,4100) && r.count == 1 && !r.accepted() && r.next() == 999 && cmd->gather[0] == 1);
    CHECK(cmd->contextRows.back() == 1 && calls == 1 && t.p->tree->sequence == 2);
    t.cancelled = true;
    CHECK(t.run(r,4101) && r.cancelled && !r.rows && !r.count);
    CHECK(t.model.df2_tree_trace_json().empty() && t.p->tree->sequence == 2);
    CHECK(t.p->tree_gpu_calls + t.p->tree_cpu_calls + t.p->tree_split_calls == 2);

    // At the exact end of context, accept all seven children plus a bonus.
    // N15 still has only eight logical rows to gather.
    t.cancelled = false;
    t.payload = TreeMock::Payload::FullPath;
    CHECK(t.run(r,16376,7,8) && !r.cancelled && r.count == 8 && r.accepted() == 7 && r.next() == 777);
    CHECK(cmd->contextRows.back() == 8 && cmd->gather[0] == 8 && cmd->gather[2] == 16376);
    for (uint32_t i=0; i<8; ++i) CHECK(cmd->gather[4+i] == i);
}

void tree_pending_abort() {
    // Before admission to the encoder, a queued descriptor must survive.
    // Once consumed by the encoder it cannot be retried from stale taps.
    for (bool before : {false,true}) {
        TreeMock t;
        t.start();
        t.model.commit_dspark_context(1,4095);
        t.cancelled = before;
        t.cmd->failAt = before ? 0 : 1;
        t.cmd->failure = Fault::Failed;
        MgTreeRound r{};
        if (before) CHECK(t.run(r) && r.cancelled);
        else tree_throws([&]{ t.run(r); });
        tree_inert(t,r);
        CHECK(t.model.has_pending_dspark_commit() == before);
        CHECK(t.cmd->issued == (before ? 0 : 1));
        t.model.flush_pending_dspark_commit();
        t.model.flush_pending_dspark_commit();
        CHECK(!t.model.has_pending_dspark_commit() && t.cmd.waits == 1 && !t.cmd->gatherCount);
        CHECK((t.cmd->contextRows == std::vector<NSUInteger>{1}));
    }
}

void tree_abort_cases(const char* mode) {
    const bool gpu = std::string_view(mode) == "gpu";
    const int verify = gpu ? 1 : 2, gather = verify + 1;
    // Each submitted command, even a failed one, must have been drained.
    for (int stage = 1; stage <= gather; ++stage) {
        for (auto fault : {Fault::Buffer,Fault::Encoder,Fault::Failed,Fault::Incomplete,Fault::Error}) {
            TreeMock t;
            t.start(mode);
            t.cmd->failAt = stage;
            t.cmd->failure = fault;
            t.model.set_inflight_hook([]{});
            MgTreeRound r{};
            tree_throws([&]{ t.run(r); });
            tree_inert(t,r);
            const int submitted = stage - int(fault == Fault::Buffer || fault == Fault::Encoder);
            CHECK(t.cmd->issued == stage && t.cmd.commits == submitted);
            CHECK(t.cmd->gatherCount == (submitted == gather ? 52 : 0));
            CHECK(t.cmd->contextRows.size() == size_t(submitted == gather));
        }
    }
    // A cancellation seen after gather is also terminal. It cannot expose a
    // successful result, though the caller must now invalidate the slot.
    for (int stage = 0; stage <= gather; ++stage) {
        TreeMock t;
        t.start(mode);
        t.cancelled = stage == 0;
        t.cancelAt = stage;
        bool invoked = false;
        t.model.set_inflight_hook([&]{ invoked = true; });
        MgTreeRound r{};
        CHECK(t.run(r) && r.cancelled);
        tree_inert(t,r);
        CHECK(invoked == (stage >= verify) && t.cmd->issued == stage && t.cmd.waits == stage);
        CHECK(t.cmd->gatherCount == (stage == gather ? 52 : 0));
    }
    for (bool failed : {false,true}) {
        TreeMock t;
        t.start(mode);
        t.cmd->failAt = failed ? verify : 0;
        t.cmd->failure = Fault::Failed;
        bool invoked = false;
        t.model.set_inflight_hook([&]{ invoked = true; throw std::runtime_error("tree hook"); });
        MgTreeRound r{};
        tree_throws([&]{ t.run(r); },failed ? "verify failed" : "tree hook");
        CHECK(invoked);
        tree_inert(t,r);
        CHECK(t.cmd.waits == verify && !t.cmd->gatherCount);
    }
    using Payload = TreeMock::Payload;
    for (auto payload : {Payload::Score, Payload::Ready, Payload::Plan, Payload::Target, Payload::Unwritten}) {
        // CPU planning uses an independent host copy. Only the device route
        // consumes the simulated plan readback below.
        if (!gpu && payload == Payload::Plan) continue;
        TreeMock t;
        t.start(mode);
        if (payload == Payload::Unwritten) {
            t.p->tree->sequence = UINT32_MAX;
            std::fill_n(static_cast<uint32_t*>(t.p->tree->ready.contents),8,1u);
        }
        t.payload = payload;
        t.model.set_inflight_hook([]{});
        MgTreeRound r{};
        tree_throws([&]{ t.run(r); },payload == Payload::Target ? "walk" :
                    payload == Payload::Score && !gpu ? "scores" : "plan");
        tree_inert(t,r);
        CHECK(!t.cmd->gatherCount && t.cmd->contextRows.empty() && t.p->tree->sequence == 1);
    }
}

// The verify command owns the per-instance buffers until its checked
// completion. Reject reentry before loading files, touching caller outputs,
// scheduling cache writes or invalidating the outer TreeBuffers reference.
void tree_reentry_guards() {
    for (const char* mode : {"cpu", "gpu", "split"}) {
        TreeMock t;
        t.start(mode);
        auto& m = t.model;
        auto* owner = t.p->tree.get();
        int invoked = 0;
        m.set_inflight_hook([&] {
            ++invoked;
            CHECK(m.supports_dflash2_tree() && owner->busy && !m.has_pending_dspark_commit());
            const int commands = t.cmd->issued;
            auto rejects = [](auto f) { tree_throws(f, "reentrant model access"); };
            int32_t token = 42, sid = 0, pos = 4096, n = 1;
            int32_t out[16]{-17}, other[16]{-18};
            float temp = 0, top_p = 1;
            std::mt19937 rng{7};
            std::mt19937* rngs[]{&rng};
            std::vector<float> logits{1.0f};
            MgTreeRound nested{};
            nested.count = 5;
            rejects([&]{ m.load("/dev/null", 0, 0, 0); });
            rejects([&]{ m.reset_cache(); });
            rejects([&]{ m.configure_df2_tree(999, -1, false); });
            rejects([&]{ m.set_inflight_hook([]{}); });
            rejects([&]{ m.set_slot_block_table(0, &sid, 1); });
            rejects([&]{ (void)m.save_boundary_snapshot(0, 0); });
            rejects([&]{ (void)m.restore_boundary_snapshot(0, 0); });
            rejects([&]{ m.commit_dspark_context(1, pos); });
            rejects([&]{ m.commit_dspark_context_batch(&n, &pos, &sid, nullptr, 1); });
            rejects([&]{ m.flush_pending_dspark_commit(); });
            rejects([&]{ (void)m.spec_seed_history(0, &token, 1); });
            rejects([&]{ m.rollback_conv_states(1); });
            rejects([&]{ m.rollback_conv_states_batch(&n, &sid, 1); });
            rejects([&]{ m.forward_kv_only(&token, 1, pos); });
            rejects([&]{ (void)m.forward_and_greedy(&token, 1, pos); });
            rejects([&]{ (void)m.forward_and_greedy_checked(&token, 0, pos, 0, out[0], 0, nullptr); });
            rejects([&]{ (void)m.try_continue_tree_prefill(&token, 1, pos, sid, 0, out); });
            rejects([&]{ m.forward_logits(&token, 1, pos, logits); });
            rejects([&]{ m.forward_batch_decode_greedy(&token, &sid, &pos, 1, out); });
            rejects([&]{ m.forward_batch_decode_logits(&token, &sid, &pos, 1, logits); });
            rejects([&]{ m.forward_batch_decode_sampled(&token, &sid, &pos, 1, &temp, &top_p, rngs, nullptr, out); });
            rejects([&]{ m.forward_verify_greedy(&token, 1, pos, out); });
            rejects([&]{ m.forward_batch_verify_greedy(&token, &sid, &pos, 1, 1, out); });
            rejects([&]{ (void)m.forward_verify_sampled(&token, 1, pos, temp, top_p, rng); });
            rejects([&]{ m.forward_batch_verify_sampled(&token, &sid, &pos, 1, 1, &temp, &top_p, rngs, nullptr, nullptr); });
            rejects([&]{ (void)m.try_draft_tokens(token, pos, 7, out); });
            rejects([&]{ m.draft_tokens(token, pos, 7, out); });
            rejects([&]{ m.draft_tokens_batch(&token, &pos, &sid, 1, 7, out); });
            rejects([&]{ (void)m.draft_and_verify_greedy_round(token, pos, 7, out, other); });
            rejects([&]{ (void)t.run(nested); });
            rejects([&]{ (void)t.run(nested, pos, 7, 2); });
            rejects([&]{ (void)m.df2_shadow_json(token, 1, &token, [](int32_t) { return false; }); });
            rejects([&]{ (void)m.df2_tree_trace_json(); });
            rejects([&]{ (void)m.last_prefill_logits(); });
            rejects([&]{ (void)m.short_tiled_prefill_scope(0, 1920, 128, 0); });
            rejects([&]{ (void)m.short_final_tiled_prefill_scope(2048, 2560, 128, 0, 2688); });
            rejects([&]{ (void)m.fine_tiled_edit_scope(0, 768, 640, 512, 256, 0, 768); });
            rejects([&]{ (void)m.fine_tiled_append_scope(0, 768, 512, 512, 0, 1024); });
            rejects([&]{ (void)m.direct_tiled_append_scope(0, 768, 512, 512, 0, 1024, 32); });
            rejects([&]{ (void)m.first_tiled_append_scope(0, 768, 512, 512, 0, 1024, 128); });
            rejects([&]{ m.begin_bench_trial(true); });
            rejects([&]{ m.mark_bench_decode_start(); });
            rejects([&]{ (void)m.end_bench_trial(); });
            rejects([&]{ m.reset_profile(); });
            rejects([&]{ m.print_profile(); });
            rejects([&]{ m.run_prepack_microbench("/dev/null/unreachable"); });
            CHECK(owner == t.p->tree.get() && owner->busy && owner->sequence == 1);
            CHECK(!t.p->short_tile.rows && !t.p->inflight_hook && !m.has_pending_dspark_commit());
            CHECK(commands == t.cmd->issued && !t.cmd->gatherCount);
            CHECK(nested.count == 5 && out[0] == -17 && other[0] == -18 && logits.size() == 1 && logits[0] == 1.0f);
        });
        MgTreeRound r{};
        CHECK(t.run(r) && invoked == 1 && r.count == 4 && r.next() == 999);
        CHECK(!owner->busy && t.cmd.waits == t.cmd.commits && t.cmd->gatherCount == 52);
    }

    // A guard exception escaping the callback is rethrown only after the
    // existing wait, without a gather. A subsequent clean invocation works.
    {
        TreeMock t;
        t.start("gpu");
        t.model.set_inflight_hook([&]{ t.model.reset_cache(); });
        MgTreeRound r{};
        tree_throws([&]{ (void)t.run(r); }, "reentrant model access");
        tree_inert(t,r);
        CHECK(t.cmd.waits == 1 && !t.cmd->gatherCount);
        CHECK(t.run(r) && r.count == 4 && t.p->tree->sequence == 2 && t.cmd->gatherCount == 52);
    }

    // The same buffers are shared in the other direction on fallback.
    for (bool chain : {false,true}) {
        TreeMock t;
        t.start("gpu");
        int invoked = 0;
        t.model.set_inflight_hook([&] {
            ++invoked;
            MgTreeRound r{};
            tree_throws([&]{ (void)t.run(r); }, "reentrant model access");
            CHECK(t.cmd->issued == 1 && !t.p->tree->sequence && !t.cmd->gatherCount);
        });
        if (chain) {
            int32_t drafts[7]{}, output[8]{};
            CHECK(t.model.draft_and_verify_greedy_round(42,4096,7,drafts,output));
        } else {
            CHECK(t.p->submit_forward_layers(1,0,1,4096,[](auto, int, int) {}));
        }
        CHECK(invoked == 1 && !t.p->tree->busy && t.cmd.waits == 1 && t.cmd.commits == 1);
    }
}

void tree_device_commit_cases() {
    TreeEnvironment clean;
    setenv("WARPGRID_MG_TREE_GPU_WALK", "1", 1);
    for (auto nodes : {"7","15"}) {
        TreeMock t;
        t.gpu_storage();
        t.configure_mode("gpu", nodes);
        CHECK(t.model.df2_tree_config().gpu_walk && t.cmd->allocations == 7);
        t.payload = TreeMock::Payload::FullPath;
        MgTreeRound r;
        CHECK(t.run(r,4096,7,16) && r.count == 8 && t.model.has_pending_dspark_commit());
        CHECK(t.cmd.waits == 1 && t.cmd->walks == 1 && t.cmd->gatherCount == 52);
        CHECK(t.cmd->tapsCount == 1 && t.cmd->contextRows.empty());
        CHECK(t.run(r,4104,7,8,0,r.next()) && r.count == 8 && !t.model.has_pending_dspark_commit());
        CHECK(t.cmd.waits == 3 && t.cmd.commits == 3 && t.cmd->gatherCount == 104);
        CHECK((t.cmd->contextRows == std::vector<NSUInteger>{8,8}));
        CHECK(t.p->tree_device_walks == 2 && t.p->tree_deferred_commits == 1);
    }
    for (int gap : {0,1}) {
        TreeMock t;
        t.gpu_storage();
        t.configure_mode("gpu");
        t.payload = TreeMock::Payload::FullPath;
        MgTreeRound r;
        CHECK(t.run(r) && r.count == 8 && t.model.has_pending_dspark_commit());
        int32_t anchor = r.next();
        (void)t.model.forward_and_greedy(&anchor, 1, 4104 + gap, 0);
        CHECK(!t.model.has_pending_dspark_commit() && t.cmd.waits == 2 + gap);
        CHECK(t.p->tree_scalar_merges == uint64_t(!gap));
        CHECK((t.cmd->contextRows == std::vector<NSUInteger>{8}));
    }
    for (int fault = 1; fault <= 10; ++fault) {
        TreeMock t;
        t.gpu_storage();
        t.configure_mode("gpu");
        t.corrupt_walk = fault;
        MgTreeRound r;
        tree_throws([&]{ t.run(r); }, "disagrees");
        tree_inert(t,r);
        CHECK(t.cmd.waits == 1 && !t.model.has_pending_dspark_commit());
    }
    for (int which=0; which<3; ++which) {
        TreeMock t;
        t.gpu_storage();
        if (!which) t.cmd->missing = @"mg_tree_device_walk";
        if (which == 1) t.cmd->narrow = @"mg_tree_selected_kv";
        if (which == 2) t.p->d_tokens = t.p->d_out_ids;
        t.configure_mode("gpu");
        CHECK(!t.model.df2_tree_config().gpu_walk);
        MgTreeRound r;
        CHECK(t.run(r) && r.count == 4 && t.cmd.waits == 2);
    }
    {
        TreeMock t;
        t.gpu_storage();
        t.configure_mode("gpu");
        t.payload = TreeMock::Payload::FullPath;
        MgTreeRound r;
        CHECK(t.run(r) && t.model.has_pending_dspark_commit());
        t.model.discard_unsubmitted_tree_context(1);
        CHECK(t.model.has_pending_dspark_commit());
        t.model.discard_unsubmitted_tree_context(0);
        CHECK(!t.model.has_pending_dspark_commit() && t.cmd.waits == 1);
        t.model.commit_dspark_context(1,4096);
        t.model.discard_unsubmitted_tree_context(0);
        CHECK(t.model.has_pending_dspark_commit());
        t.model.flush_pending_dspark_commit();
        CHECK(t.cmd.waits == 2);
    }
    // Prompt-bounded HTTP calls only. EOS and a full path at the exact
    // output cap need no additional command. A live path stays deferred.
    for (auto payload : {TreeMock::Payload::FirstStop, TreeMock::Payload::FullPath}) {
        TreeMock t;
        t.gpu_storage();
        t.configure_mode("gpu");
        t.payload = payload;
        MgTreeRound r;
        CHECK(t.model.run_df2_tree_round(42,4096,7,8,0,r,&t.cancelled,4096));
        CHECK(r.count == (payload == TreeMock::Payload::FullPath ? 8 : 1));
        CHECK(r.prompt_only_terminal && !r.cancelled && t.cmd.waits == 1);
        CHECK(!t.model.has_pending_dspark_commit());
    }
    {
        TreeMock t;
        t.gpu_storage();
        t.configure_mode("gpu");
        t.payload = TreeMock::Payload::FullPath;
        MgTreeRound r;
        CHECK(t.model.run_df2_tree_round(42,4096,7,9,0,r,&t.cancelled,3900));
        CHECK(!r.prompt_only_terminal && r.count == 8 && t.cmd.waits == 1);
        CHECK(t.model.has_pending_dspark_commit());
        t.model.flush_pending_dspark_commit();
        CHECK(t.cmd.waits == 2);
    }
    enum class Limit { Hook, Cancel, NoSignal, Future, NoPrompt, MissingPipeline };
    for (auto limit : {Limit::Hook, Limit::Cancel, Limit::NoSignal, Limit::Future,
                       Limit::NoPrompt, Limit::MissingPipeline}) {
        TreeMock t;
        t.gpu_storage();
        if (limit == Limit::MissingPipeline) t.cmd->missing = @"mg_tree_device_walk";
        t.configure_mode("gpu");
        if (limit == Limit::Hook) t.model.set_inflight_hook([]{});
        if (limit == Limit::Cancel) t.cancelAt = 1;
        MgTreeRound r;
        const auto* signal = limit == Limit::NoSignal ? nullptr : &t.cancelled;
        const int prompt = limit == Limit::Future ? 4097 : limit == Limit::NoPrompt ? 0 : 4096;
        CHECK(t.model.run_df2_tree_round(42,4096,7,9,0,r,signal,prompt));
        CHECK(r.cancelled == (limit == Limit::Cancel));
        CHECK(!r.prompt_only_terminal && t.cmd.waits == (r.cancelled ? 1 : 2));
        CHECK(!t.model.has_pending_dspark_commit());
    }
    for (int which=0; which<4; ++which) {
        TreeMock t;
        t.gpu_storage();
        t.configure_mode("gpu");
        MgTreeRound r;
        if (which == 0) {
            t.cancelAt = 1;
            CHECK(t.run(r) && r.cancelled && !r.count && t.cmd.waits == 1);
        } else if (which == 1) {
            t.cmd->failure = Fault::Failed;
            t.cmd->failAt = 2; // terminal EOS context
            tree_throws([&]{ t.run(r); });
            CHECK(t.cmd.waits == 2 && !r.count);
        } else if (which == 2) {
            t.model.set_inflight_hook([]{});
            CHECK(t.run(r) && r.count == 4 && !t.cmd->walks && t.cmd.waits == 2);
        } else {
            CHECK(t.run(r) && r.count == 4 && t.cmd->walks == 1 && t.cmd.waits == 2);
        }
        CHECK(!t.model.has_pending_dspark_commit());
    }
}

void tree_eight_row() {
    auto prepare = [](TreeMock& t) {
        auto p = t.p;
        p->int4_fast_enabled = p->packed_unpack_enabled = p->int4_subnorm_alu_enabled = true;
        p->df2_fused_linear_enabled = p->norm_2bar_enabled = true;
        auto& b = p->int4_psos;
        b.p_linear_sg8 = b.p_qkvg_sg8 = b.p_gate_up_sg8_2p = p->p_splitk_reduce = (id<MTLComputePipelineState>)t.cmd;
        p->df2_xc = p->df2_mlp_g = p->d_sub_out = (id<MTLBuffer>)t.cmd;
        // Length-only weight descriptors. No real matrix allocations.
        auto bytes = [](size_t n) {
            auto buf = [MgFakeResidentBuffer new];
            buf.length = n;
            return (id<MTLBuffer>)buf;
        };
        for (auto& l : p->layers) {
            for (auto w : {&l.q_proj,&l.k_proj,&l.v_proj,&l.gate_proj,&l.o_proj,
                           &l.mlp_down_proj,&l.mlp_gate_proj,&l.mlp_up_proj}) {
                w->fp4 = bytes(size_t(w->N)*w->K/2);
                w->sc = bytes(size_t(w->N)*w->K/64);
            }
        }
        p->df2_layers[0].gate_proj = p->layers[0].mlp_gate_proj;
        p->df2_layers[0].up_proj = p->layers[0].mlp_up_proj;
        const auto draft = p->df2_layers.front();
        p->df2_num_layers = 5;
        p->df2_layers.assign(5,draft);
        p->df2_k_cache = p->df2_v_cache = std::vector<id<MTLBuffer>>(5,(id<MTLBuffer>)t.cmd);
    };
    auto enable = [](TreeMock& t, bool expected, const char* flag = "1") {
        t.p->configure_eight_row(flag,t.model.cfg,1,7);
        CHECK(t.model.startup_diagnostics().eight_row == expected);
        const auto& b = t.p->int4_psos;
        CHECK(b.df2_gate8_ready == expected);
        for (auto ps : {b.p_qkvg8,b.p_o8,b.p_down8,b.p_gate8,b.p_reduce4_m8,b.p_reduce8_m8,b.p_preload_m8})
            CHECK((ps != nil) == expected);
    };
    for (NSString* name : {@"mg_int4_qkvg_m8",@"mg_int4_o_m8",@"mg_int4_down_m8",@"mg_int4_gate_up_m8",
                           @"mg_splitk_reduce4_m8",@"mg_splitk_reduce8_m8",@"mg_post_norm_preload_m8"}) {
        TreeMock t;
        prepare(t);
        t.cmd->missing = name;
        enable(t,false);
    }
    auto deny = [&](auto change) {
        TreeMock t;
        prepare(t);
        change(t);
        enable(t,false);
    };
    deny([](TreeMock& t){ t.cmd->narrow = @"mg_splitk_reduce4_m8"; });
    deny([](TreeMock& t){ t.cmd->limited = @"mg_post_norm_preload_m8"; });
    deny([](TreeMock& t){ t.p->df2_fused_linear_enabled = false; });
    deny([](TreeMock& t){ t.p->norm_2bar_enabled = false; });
    deny([](TreeMock& t){ t.p->tap_norm_fusion_enabled = true; });
    deny([](TreeMock& t){ t.p->splitk_norm_fusion_enabled = true; });
    deny([](TreeMock& t){ t.p->layers.back().mlp_up_proj.sc = nil; });
    deny([](TreeMock& t){ t.p->df2_layers.back().up_proj.fp4_packed = (id<MTLBuffer>)t.cmd; });

    // Five assistant gates. The final Down keeps its stock epilogue.
    std::string expected(5,'G');
    for (int i=0; i<51; ++i) expected += "QO4PGD8P";
    expected += "QO4PGD";
    {
        TreeMock t;
        prepare(t);
        t.cmd->completed = {};
        enable(t,false,nullptr);
        CHECK(!t.cmd->loaded);
        enable(t,true);
        int32_t draft[7]{}, target[8]{};
        auto chain = [&](int k) {
            t.cmd->eight.clear();
            CHECK(t.model.draft_and_verify_greedy_round(42,4096,k,draft,target));
        };
        chain(7);
        CHECK(t.cmd->eight == expected);
        chain(6);
        CHECK(t.cmd->eight.empty());
        t.model.set_inflight_hook([]{});
        chain(7);
        CHECK(t.cmd->eight.empty());
        auto enc = (id<MTLComputeCommandEncoder>)t.cmd;
        t.p->encode_df2_draft_to_topk(enc,t.model.cfg,42,4096,7,0);
        t.p->encode_forward_single_slot_enc(enc,t.model.cfg,8,4096,0,ink::MgOutputNeed::AllGreedy);
        t.p->encode_forward_single_slot_enc(enc,t.model.cfg,8,4096,0,ink::MgOutputNeed::AllLogits,
                                            0,0,-1,0,false,true);
        CHECK(t.cmd->eight.empty());
    }
    for (auto nodes : {"7","15"}) {
        TreeMock t;
        prepare(t);
        enable(t,true);
        t.start("gpu",nodes);
        MgTreeRound result{};
        CHECK(t.run(result));
        const bool n7 = std::string_view(nodes) == "7";
        CHECK(result.rows == (n7 ? 8 : 16));
        CHECK(t.cmd->eight == (n7 ? expected : ""));
        t.cmd->eight.clear();
        t.model.set_inflight_hook([]{});
        CHECK(t.run(result) && t.cmd->eight.empty());
    }
}

void tree_canonical_gqa() {
    {
        TreeMock t;
        const auto cmd = t.cmd;
        const auto p = t.p;
        auto enable = [&](const char* flag, int slots = 1, int k = 7) {
            p->configure_canonical_gqa(flag,t.model.cfg,slots,k);
            return bool(p->canonical_gqa);
        };
        const int prior = cmd->loaded;
        CHECK(!enable(nullptr) && !enable("0") && !enable("on") && !enable("1x"));
        CHECK(!enable("1",2) && !enable("1",1,2));
        p->gpu_name = "Apple M5 Max";
        CHECK(!enable("1"));
        p->gpu_name = "Apple M3 Ultra";
        p->opt_profile_effective = ink::MgOptProfile::Auto;
        CHECK(!enable("1"));
        p->opt_profile_effective = ink::MgOptProfile::M3Ultra;
        p->gqa_balanced_split_enabled = true;
        CHECK(!enable("1"));
        p->gqa_balanced_split_enabled = false;
        p->gqa_attn_mode = 1;
        CHECK(!enable("1"));
        p->gqa_attn_mode = -1;
        p->attn_split_kv_mode = 16;
        CHECK(!enable("1"));
        p->attn_split_kv_mode = -1;
        p->metal4_lib = false;
        CHECK(!enable("1"));
        p->metal4_lib = true;
        p->df2_loaded = false;
        CHECK(!enable("1"));
        p->df2_loaded = true;
        p->has_int4_weights = false;
        CHECK(!enable("1"));
        p->has_int4_weights = true;
        p->has_nvfp4_weights = true;
        CHECK(!enable("1"));
        p->has_nvfp4_weights = false;
        p->attn_split_kv_mode = ink::kMgDecodeSplits;
        CHECK(!enable("1") && cmd->loaded == prior);
        p->attn_split_kv_mode = -1;
        cmd->missing = @"mg_abs_tree_gqa_sram_32x64";
        CHECK(!enable("1"));
        cmd->missing = nil;
        cmd->narrow = @"mg_abs_gqa_devq_64x64";
        CHECK(!enable("1"));
        cmd->narrow = nil;
        CHECK(enable("1") && !cmd->allocations);

        auto issue = [&](uint32_t pos, int layer, uint32_t rows = 8, bool verify = true) {
            cmd->canonicalGroups.clear();
            p->encode_single_slot_attn((id<MTLComputeCommandEncoder>)cmd, p->layers[layer],
                                       t.model.cfg,rows,pos,0,32,2,128,0,verify);
        };
        issue(8211,0,8,false);  // eight-row prefill tail
        CHECK(cmd->canonicalGroups.empty());
        issue(8211,0,7);        // shortened verify
        CHECK(cmd->canonicalGroups.empty());
        issue(300,0);           // ordinary short decode
        CHECK(cmd->canonicalGroups.empty());
        for (uint32_t offset = 0; offset < 4; ++offset) {
            issue(8212 + offset,0);
            CHECK(cmd->canonicalGroups.size() == 1 && cmd->canonicalGroups[0].height == 4 + offset % 2 &&
                  cmd->canonicalGroups[0].depth == 16 && cmd->order.back() == "mg_abs_gqa_sram_32x64");
            issue(12288 + offset,3);
            CHECK(cmd->canonicalGroups.size() == 1 && cmd->canonicalGroups[0].height == 2 + (offset != 0u) &&
                  cmd->canonicalGroups[0].depth == 32 && cmd->order.back() == "mg_abs_gqa_devq_64x64");
        }
        auto tiny = [MgTreeMockBuffer new];
        tiny.byteCount = 8 * 3 * 32 * 128 * sizeof(float);
        p->d_attn_part_o = (id<MTLBuffer>)tiny;
        issue(8211,0);
        CHECK(cmd->canonicalGroups.size() == 1 && cmd->canonicalGroups[0].height == 5 &&
              cmd->canonicalGroups[0].depth == 3);
        p->attn_split_kv_mode = 0;
        p->d_attn_part_o = p->d_attn_part_ml = nil;
        issue(8211,0);
        CHECK(cmd->canonicalGroups.size() == 1 && cmd->canonicalGroups[0].depth == 1);
        CHECK(!enable("0"));
        issue(8211,0);
        CHECK(cmd->canonicalGroups.empty());
    }
    for (const char* mode : {"cpu","gpu","split"}) {
        TreeMock t;
        t.p->configure_canonical_gqa("1",t.model.cfg,1,7);
        t.start(mode);
        MgTreeRound r{};
        CHECK(t.run(r,12291) && r.count == 4);
        CHECK(t.cmd->canonicalGroups.size() == 52);
        for (size_t i = 0; i < 52; ++i) {
            auto groups = t.cmd->canonicalGroups[i];
            CHECK(groups.height == 8 && groups.depth == (i % 4 == 3 ? 32u : 16u));
        }
    }
    TreeMock wide;
    wide.p->configure_canonical_gqa("1",wide.model.cfg,1,7);
    wide.start("cpu","15");
    MgTreeRound r{};
    CHECK(wide.run(r,8211) && wide.cmd->canonicalGroups.empty());
}

void tree_prefill_merge_cases() {
    TreeEnvironment clean;
    setenv("WARPGRID_MG_TREE_GPU_WALK", "1", 1);
    std::vector<int32_t> tokens(2048, 42);
    const auto seed = [](TreeMock& t, const char* mode = "gpu") {
        t.gpu_storage(8192);
        t.configure_mode(mode);
        // The worker just finished [0,2048) and scheduled its full DF2 commit.
        t.p->slot_prefilled_pos[0] = 2048;
        t.model.commit_dspark_context(2048, 0);
        CHECK(t.model.has_pending_dspark_commit() && t.cmd->issued == 0);
    };
    for (const int rows : {1,1280,2048}) {
        TreeMock t;
        seed(t);
        auto tag = [MgTreeMockPipeline new];
        tag.name = @"mock_embed";
        tag.width = 32;
        t.p->p_embed = t.p->int4_psos.p_embed = (id<MTLComputePipelineState>)tag;
        CHECK(t.model.try_continue_tree_prefill(tokens.data(),2048,2048,0,0,nullptr));
        CHECK(t.cmd.waits == 1 && t.p->slot_prefilled_pos[0] == 4096);
        CHECK((t.cmd->order == std::vector<std::string>{"mock_context","mock_embed"}));
        t.model.commit_dspark_context(2048,2048);
        int32_t first = -1;
        static_cast<int32_t*>(t.p->d_out_ids.contents)[0] = 42;
        CHECK(t.model.try_continue_tree_prefill(tokens.data(),rows,4096,0,2048,&first));
        CHECK(first == 42 && t.cmd.waits == 2 && t.p->slot_prefilled_pos[0] == 4096 + rows);
        CHECK(!t.model.has_pending_dspark_commit());
        t.model.commit_dspark_context(rows,4096);
        t.payload = TreeMock::Payload::FullPath;
        MgTreeRound r;
        CHECK(t.run(r,4096+rows,7,9,0,first) && r.count == 8);
        CHECK(t.cmd.waits == 3 && t.cmd.commits == 3 && t.model.has_pending_dspark_commit());
        CHECK((t.cmd->contextRows == std::vector<NSUInteger>{2048,2048,NSUInteger(rows)}));
        t.model.discard_unsubmitted_tree_context(0);
    }
    for (int which = 0; which < 9; ++which) {
        TreeMock t;
        seed(t,which == 0 ? "cpu" : "gpu");
        int32_t first = -1;
        if (which == 1) t.p->pending_df2_commit.cold_rows = 2048;
        if (which == 2) t.p->pending_df2_commit.from_tree = true;
        if (which == 3) t.p->pending_df2_commit.start_pos++;
        if (which == 4) t.p->slot_prefilled_pos[0]--;
        if (which == 5) t.p->prefill_layers_per_command = 4;
        if (which == 6) t.model.set_inflight_hook([]{});
        if (which == 7) t.p->pending_df2_commit.count = 1024;
        CHECK(!t.model.try_continue_tree_prefill(tokens.data(),1280,2048,0,which == 8 ? 2048 : 0,&first));
        CHECK(first == -1 && t.cmd->issued == 0 && t.model.has_pending_dspark_commit());
        t.p->pending_df2_commit = {};
    }
    for (auto fault : {Fault::Buffer,Fault::Encoder,Fault::Failed,Fault::Incomplete,Fault::Error}) {
        TreeMock t;
        seed(t);
        t.cmd->failAt = 1;
        t.cmd->failure = fault;
        int32_t first = -1;
        tree_throws([&]{ t.model.try_continue_tree_prefill(tokens.data(),1280,2048,0,0,&first); },
                    "Metal forward");
        CHECK(first == -1 && t.p->slot_prefilled_pos[0] == 2048 && !t.model.has_pending_dspark_commit());
        t.model.flush_pending_dspark_commit();
        CHECK(t.cmd->issued == 1 && t.cmd.commits == t.cmd.waits && !t.p->tree->busy);
    }
}

void check_mg_tree_commands() {
    tree_prefill_merge_cases();
    tree_device_commit_cases();
    tree_mode_guards();
    TreeEnvironment env;
    tree_eight_row();
    tree_canonical_gqa();
    tree_round_guards();
    tree_reentry_guards();
    tree_pending_abort();
    tree_success("split","7");
    for (auto mode : {"cpu","gpu"}) {
        tree_success(mode,"7");
        tree_success(mode,"15");
        tree_abort_cases(mode);
    }
}
} // namespace
