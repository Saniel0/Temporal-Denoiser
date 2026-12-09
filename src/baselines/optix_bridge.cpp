// Minimal dynamic OptiX AI Temporal Denoiser bridge for PyTorch CUDA tensors.
// Dynamically loads libcuda.so.1 and libnvoptix.so.1 (no CUDA toolkit headers needed).

#define OPTIX_DONT_INCLUDE_CUDA
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>

typedef struct CUctx_st* CUcontext;
typedef struct CUstream_st* CUstream;

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

namespace {

static void optix_log_cb(unsigned int level, const char* tag, const char* msg, void*) {
    if (level <= 2) {
        std::fprintf(stderr, "[OptiX][%u][%s] %s\n", level, tag ? tag : "", msg ? msg : "");
    }
}

static CUcontext get_current_cuda_ctx() {
    void* libcuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!libcuda) {
        return nullptr;
    }
    using cuCtxGetCurrentFn = int (*)(CUcontext*);
    auto fn = reinterpret_cast<cuCtxGetCurrentFn>(dlsym(libcuda, "cuCtxGetCurrent"));
    CUcontext ctx = nullptr;
    if (fn) {
        fn(&ctx);
    }
    return ctx;
}

struct OptiXState {
    bool initialized = false;
    OptixDeviceContext context = nullptr;
    OptixDenoiser denoiser = nullptr;
    unsigned int width = 0;
    unsigned int height = 0;
    unsigned int model_kind = 0;
    OptixDenoiserSizes sizes{};
};

static OptiXState g_state;

}  // namespace

extern "C" {

int optix_bridge_init(
    unsigned int width,
    unsigned int height,
    unsigned int use_aov_temporal,
    uint64_t stream_ptr,
    size_t* out_state_bytes,
    size_t* out_scratch_bytes,
    size_t* out_internal_px_bytes
) {
    if (!g_state.initialized) {
        if (optixInit() != OPTIX_SUCCESS) {
            return -10;
        }
        CUcontext cu_ctx = get_current_cuda_ctx();
        OptixDeviceContextOptions ctx_opts{};
        ctx_opts.logCallbackFunction = optix_log_cb;
        ctx_opts.logCallbackLevel = 2;
        if (optixDeviceContextCreate(cu_ctx, &ctx_opts, &g_state.context) != OPTIX_SUCCESS) {
            return -11;
        }
        g_state.initialized = true;
    }

    const unsigned int requested_kind = use_aov_temporal
        ? static_cast<unsigned int>(OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV)
        : static_cast<unsigned int>(OPTIX_DENOISER_MODEL_KIND_TEMPORAL);

    if (g_state.denoiser == nullptr || g_state.model_kind != requested_kind) {
        if (g_state.denoiser != nullptr) {
            optixDenoiserDestroy(g_state.denoiser);
            g_state.denoiser = nullptr;
        }
        OptixDenoiserOptions opts{};
        opts.guideAlbedo = 1;
        opts.guideNormal = 1;
        opts.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
        OptixResult res = optixDenoiserCreate(
            g_state.context,
            static_cast<OptixDenoiserModelKind>(requested_kind),
            &opts,
            &g_state.denoiser
        );
        if (res != OPTIX_SUCCESS) {
            return -20 - static_cast<int>(res);
        }
        g_state.model_kind = requested_kind;
        g_state.width = 0;
        g_state.height = 0;
    }

    OptixResult res = optixDenoiserComputeMemoryResources(
        g_state.denoiser, width, height, &g_state.sizes
    );
    if (res != OPTIX_SUCCESS) {
        return -30 - static_cast<int>(res);
    }

    *out_state_bytes = g_state.sizes.stateSizeInBytes;
    *out_scratch_bytes = g_state.sizes.withoutOverlapScratchSizeInBytes;
    *out_internal_px_bytes = g_state.sizes.internalGuideLayerPixelSizeInBytes;
    return 0;
}

int optix_bridge_setup(
    unsigned int width,
    unsigned int height,
    uint64_t state_ptr,
    size_t state_bytes,
    uint64_t scratch_ptr,
    size_t scratch_bytes,
    uint64_t stream_ptr
) {
    if (!g_state.denoiser) return -1;
    OptixResult res = optixDenoiserSetup(
        g_state.denoiser,
        reinterpret_cast<CUstream>(stream_ptr),
        width,
        height,
        static_cast<CUdeviceptr>(state_ptr),
        state_bytes,
        static_cast<CUdeviceptr>(scratch_ptr),
        scratch_bytes
    );
    if (res != OPTIX_SUCCESS) {
        return -40 - static_cast<int>(res);
    }
    g_state.width = width;
    g_state.height = height;
    return 0;
}

int optix_bridge_invoke_frame(
    unsigned int width,
    unsigned int height,
    int use_prev_layers,
    uint64_t color_ptr,
    uint64_t albedo_ptr,
    uint64_t normal_ptr,
    uint64_t flow_ptr,
    uint64_t prev_output_ptr,
    uint64_t output_ptr,
    uint64_t internal_prev_ptr,
    uint64_t internal_curr_ptr,
    uint64_t state_ptr,
    size_t state_bytes,
    uint64_t scratch_ptr,
    size_t scratch_bytes,
    uint64_t stream_ptr
) {
    if (!g_state.denoiser) return -1;

    auto make_img = [&](uint64_t ptr, OptixPixelFormat fmt, unsigned int px_bytes) -> OptixImage2D {
        OptixImage2D im{};
        im.data = static_cast<CUdeviceptr>(ptr);
        im.width = width;
        im.height = height;
        im.rowStrideInBytes = width * px_bytes;
        im.pixelStrideInBytes = px_bytes;
        im.format = fmt;
        return im;
    };

    const unsigned int internal_px = static_cast<unsigned int>(g_state.sizes.internalGuideLayerPixelSizeInBytes);

    OptixDenoiserGuideLayer guide{};
    guide.albedo = make_img(albedo_ptr, OPTIX_PIXEL_FORMAT_FLOAT3, 12);
    guide.normal = make_img(normal_ptr, OPTIX_PIXEL_FORMAT_FLOAT3, 12);
    guide.flow = make_img(flow_ptr, OPTIX_PIXEL_FORMAT_FLOAT2, 8);
    guide.previousOutputInternalGuideLayer = make_img(
        internal_prev_ptr, OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, internal_px
    );
    guide.outputInternalGuideLayer = make_img(
        internal_curr_ptr, OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, internal_px
    );

    OptixDenoiserLayer layer{};
    layer.input = make_img(color_ptr, OPTIX_PIXEL_FORMAT_FLOAT3, 12);
    layer.previousOutput = make_img(prev_output_ptr, OPTIX_PIXEL_FORMAT_FLOAT3, 12);
    layer.output = make_img(output_ptr, OPTIX_PIXEL_FORMAT_FLOAT3, 12);
    layer.type = (g_state.model_kind == static_cast<unsigned int>(OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV))
        ? OPTIX_DENOISER_AOV_TYPE_BEAUTY
        : OPTIX_DENOISER_AOV_TYPE_NONE;

    OptixDenoiserParams params{};
    params.blendFactor = 0.0f;
    params.temporalModeUsePreviousLayers = use_prev_layers ? 1u : 0u;

    OptixResult res = optixDenoiserInvoke(
        g_state.denoiser,
        reinterpret_cast<CUstream>(stream_ptr),
        &params,
        static_cast<CUdeviceptr>(state_ptr),
        state_bytes,
        &guide,
        &layer,
        1u,
        0u,
        0u,
        static_cast<CUdeviceptr>(scratch_ptr),
        scratch_bytes
    );
    if (res != OPTIX_SUCCESS) {
        return -50 - static_cast<int>(res);
    }
    return 0;
}

}  // extern "C"
