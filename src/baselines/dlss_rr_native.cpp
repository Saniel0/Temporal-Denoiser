// Optional benchmark backend for the NVIDIA NGX CUDA Ray Reconstruction API.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cuda.h>
#include <nvsdk_ngx_helpers_dlssd_cuda.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

static void check(CUresult result, const char* operation) {
    if (result != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(result, &message);
        throw std::runtime_error(std::string(operation) + ": " + (message ? message : "CUDA error"));
    }
}

static void check(NVSDK_NGX_Result result, const char* operation) {
    if (NVSDK_NGX_FAILED(result)) {
        std::ostringstream error;
        error << operation << ": NGX result 0x" << std::hex << result;
        throw std::runtime_error(error.str());
    }
}

struct Context {
    CUdevice device{};
    CUcontext context{};
    bool pushed = false;
    bool initialized = false;
    NVSDK_NGX_Parameter* params = nullptr;
    NVSDK_NGX_Handle* feature = nullptr;

    void start(unsigned w, unsigned h, const std::wstring& log_dir) {
        check(cuInit(0), "initialize CUDA");
        check(cuDeviceGet(&device, 0), "select CUDA device");
        check(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
        check(cuCtxPushCurrent(context), "push primary context");
        pushed = true;
        check(NVSDK_NGX_CUDA_Init_with_ProjectID("1c71d321-b048-49fd-ab20-fb45caaba38a",
              NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0", log_dir.c_str()), "initialize NGX");
        initialized = true;
        check(NVSDK_NGX_CUDA_GetCapabilityParameters(&params), "query NGX capabilities");
        int available = 0;
        check(params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &available),
              "query Ray Reconstruction support");
        if (!available) throw std::runtime_error("NGX reports CUDA Ray Reconstruction unavailable");

        NVSDK_NGX_CUDA_DLSSD_Create_Params create{};
        auto& f = create.Feature;
        f.InWidth = f.InTargetWidth = w;
        f.InHeight = f.InTargetHeight = h;
        f.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_DLAA;
        f.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
        f.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Unpacked;
        f.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_Linear;
        f.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
                                 NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
                                 NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
        create.InCUContext = context;
        params->Set(NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);
        check(NGX_CUDA_CREATE_DLSSD_EXT(&feature, params, &create), "create native-resolution RR");
    }

    ~Context() {
        if (feature) NVSDK_NGX_CUDA_ReleaseFeature(feature);
        if (params) NVSDK_NGX_CUDA_DestroyParameters(params);
        if (initialized) NVSDK_NGX_CUDA_Shutdown();
        if (pushed) { CUcontext popped; cuCtxPopCurrent(&popped); }
        if (context) cuDevicePrimaryCtxRelease(device);
    }
};

struct Image {
    CUarray array = nullptr;
    CUtexObject texture = 0;
    CUsurfObject surface = 0;
    size_t width = 0, height = 0, channels = 0;

    void allocate(unsigned w, unsigned h, unsigned n, bool output = false) {
        width = w;
        height = h;
        channels = n;
        CUDA_ARRAY3D_DESCRIPTOR desc{};
        desc.Width = w;
        desc.Height = h;
        desc.Format = CU_AD_FORMAT_FLOAT;
        desc.NumChannels = n;
        desc.Flags = output ? CUDA_ARRAY3D_SURFACE_LDST : 0;
        check(cuArray3DCreate(&array, &desc), "allocate RR image");
        CUDA_RESOURCE_DESC resource{};
        resource.resType = CU_RESOURCE_TYPE_ARRAY;
        resource.res.array.hArray = array;
        if (output) {
            check(cuSurfObjectCreate(&surface, &resource), "create output surface");
        } else {
            CUDA_TEXTURE_DESC tex{};
            tex.filterMode = CU_TR_FILTER_MODE_POINT;
            tex.addressMode[0] = tex.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
            check(cuTexObjectCreate(&texture, &resource, &tex, nullptr), "create input texture");
        }
    }

    void upload(const Array& src) {
        if (src.ndim() != (channels == 1 ? 2 : 3) ||
            size_t(src.shape(0)) != height || size_t(src.shape(1)) != width ||
            (channels != 1 && size_t(src.shape(2)) != channels))
            throw std::invalid_argument("unexpected RR input image dimensions");
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = src.data();
        copy.WidthInBytes = copy.srcPitch = width * channels * sizeof(float);
        copy.Height = height;
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        copy.dstArray = array;
        check(cuMemcpy2D(&copy), "upload RR input");
    }

    void download(float* dst) {
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
        copy.srcArray = array;
        copy.dstMemoryType = CU_MEMORYTYPE_HOST;
        copy.dstHost = dst;
        copy.WidthInBytes = copy.dstPitch = width * channels * sizeof(float);
        copy.Height = height;
        check(cuMemcpy2D(&copy), "read RR output");
    }

    ~Image() {
        if (surface) cuSurfObjectDestroy(surface);
        if (texture) cuTexObjectDestroy(texture);
        if (array) cuArrayDestroy(array);
    }
};

static Array matrix(py::handle value) {
    Array m = py::cast<Array>(value);
    if (m.ndim() != 2 || m.shape(0) != 4 || m.shape(1) != 4)
        throw std::invalid_argument("RR expects a 4x4 matrix");
    return m;
}

struct FrameImages {
    Image color, diffuse, specular, normals, roughness, depth, motion;
    Array view, projection;

    void allocate(int w, int h) {
        color.allocate(w, h, 4);
        diffuse.allocate(w, h, 4);
        specular.allocate(w, h, 4);
        normals.allocate(w, h, 4);
        roughness.allocate(w, h, 1);
        depth.allocate(w, h, 1);
        motion.allocate(w, h, 2);
    }

    void upload(const py::dict& f) {
        color.upload(f["color"].cast<Array>());
        diffuse.upload(f["diffuse"].cast<Array>());
        specular.upload(f["specular"].cast<Array>());
        normals.upload(f["normal"].cast<Array>());
        roughness.upload(f["roughness"].cast<Array>());
        depth.upload(f["depth"].cast<Array>());
        motion.upload(f["motion"].cast<Array>());
        view = matrix(f["view"]);
        projection = matrix(f["projection"]);
    }

    void evaluate(Context& ctx, Image& output, bool reset) {
        NVSDK_NGX_CUDA_DLSSD_Eval_Params eval{};
        eval.pInColor = &color.texture;
        eval.pInDiffuseAlbedo = &diffuse.texture;
        eval.pInSpecularAlbedo = &specular.texture;
        eval.pInNormals = &normals.texture;
        eval.pInRoughness = &roughness.texture;
        eval.pInDepth = &depth.texture;
        eval.pInMotionVectors = &motion.texture;
        eval.pInOutput = &output.surface;
        eval.InMVScaleX = eval.InMVScaleY = 1.f;
        eval.InRenderSubrectDimensions = {unsigned(color.width), unsigned(color.height)};
        eval.pInWorldToViewMatrix = view.mutable_data();
        eval.pInViewToClipMatrix = projection.mutable_data();
        eval.InReset = reset;
        check(NGX_CUDA_EVALUATE_DLSSD_EXT(ctx.feature, ctx.params, &eval), "evaluate RR");
    }
};

static std::mutex ngx_mutex;

static py::array_t<float> reconstruct(int frames, int h, int w, py::function frame_at,
                                      const std::wstring& log_dir) {
    if (frames < 1 || h < 1 || w < 1) throw std::invalid_argument("empty RR sequence");
    // NGX init/shutdown are process-wide. The benchmark owns one sequence at a time.
    std::unique_lock lock(ngx_mutex, std::try_to_lock);
    if (!lock.owns_lock()) throw std::runtime_error("another RR sequence is active");
    Context ctx;
    ctx.start(w, h, log_dir);
    FrameImages frame;
    frame.allocate(w, h);
    Image output;
    output.allocate(w, h, 4, true);

    py::array_t<float> result({frames, h, w, 3});
    const size_t pixels = size_t(h) * w;
    std::vector<float> rgba(4 * pixels);
    for (int t = 0; t < frames; ++t) {
        frame.upload(frame_at(t).cast<py::dict>());
        frame.evaluate(ctx, output, t == 0);
        output.download(rgba.data());
        float* rgb = result.mutable_data(t, 0, 0, 0);
        for (size_t p = 0; p < pixels; ++p)
            std::copy_n(&rgba[4 * p], 3, rgb + 3 * p);
    }
    return result;
}

struct Event {
    CUevent value{};
    Event() { check(cuEventCreate(&value, CU_EVENT_DEFAULT), "create timing event"); }
    ~Event() { cuEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

// Benchmark complete evaluations on the default stream used to create the NGX feature.
// Upload once, warm one pass, and time resident consecutive frames with fresh history per pass.
static std::vector<std::vector<float>> benchmark_resident(
        int frames, int h, int w, py::function frame_at, const std::wstring& log_dir, int passes) {
    if (frames < 1 || h < 1 || w < 1 || passes < 1) throw std::invalid_argument("empty RR benchmark");
    std::unique_lock lock(ngx_mutex, std::try_to_lock);
    if (!lock.owns_lock()) throw std::runtime_error("another RR sequence is active");
    Context ctx;
    ctx.start(w, h, log_dir);
    std::vector<FrameImages> images(frames);
    for (int i = 0; i < frames; ++i) {
        images[i].allocate(w, h);
        images[i].upload(frame_at(i).cast<py::dict>());
    }
    Image output;
    output.allocate(w, h, 4, true);
    std::vector<Event> events(frames + 1);
    std::vector<std::vector<float>> times;
    std::vector<float> rgba(size_t(w) * h * 4);
    for (int pass = -1; pass < passes; ++pass) {
        check(cuEventRecord(events[0].value, nullptr), "start sequence timing");
        for (int t = 0; t < frames; ++t) {
            images[t].evaluate(ctx, output, t == 0);
            check(cuEventRecord(events[t + 1].value, nullptr), "record frame timing");
        }
        check(cuEventSynchronize(events.back().value), "finish sequence timing");
        output.download(rgba.data());
        for (size_t i = 0; i < rgba.size(); i += 4)
            for (size_t c = 0; c < 3; ++c)
                if (!std::isfinite(rgba[i + c])) throw std::runtime_error("non-finite RR result");
        if (pass >= 0) {
            auto& row = times.emplace_back(frames);
            for (int t = 0; t < frames; ++t)
                check(cuEventElapsedTime(&row[t], events[t].value, events[t + 1].value), "read frame timing");
        }
    }
    return times;
}

PYBIND11_MODULE(_dlss_rr, m) {
    m.def("reconstruct", &reconstruct);
    m.def("benchmark_resident", &benchmark_resident);
}
