// Mitsuba 3.9 wavefront sampler for the separate 1/4-spp STBN comparisons.
#include <mitsuba/core/properties.h>
#include <mitsuba/render/sampler.h>
#include <fstream>
#include <vector>

NAMESPACE_BEGIN(mitsuba)

template <typename Float, typename Spectrum>
class STBNSampler final : public Sampler<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sampler, m_dimension_index, m_samples_per_wavefront)
    MI_IMPORT_TYPES()

    STBNSampler(const Properties &props) : Base(props) {
        width = props.get<uint32_t>("width");
        std::ifstream input(props.get<std::string>("atlas"), std::ios::binary);
        std::vector<uint32_t> texels(128 * 128 * 64);
        if (!width || !input.read(reinterpret_cast<char *>(texels.data()),
                                  texels.size() * sizeof(uint32_t)))
            Throw("Invalid film width or packed STBN atlas");
        atlas = dr::load<UInt32>(texels.data(), texels.size());
        dr::eval(atlas);
    }

    ref<Sampler<Float, Spectrum>> clone() override { return new STBNSampler(*this); }
    ref<Sampler<Float, Spectrum>> fork() override { return clone(); }

    void seed(UInt32 seed, uint32_t size) override {
        Base::seed(seed, size);
        if (m_samples_per_wavefront != 1)
            Throw("Render one explicit STBN ray per pixel per pass");
        pixel = dr::arange<UInt32>(size);
        // Caller encodes frame * 4 + ray. No frame-by-frame random scrambling.
        dr::make_opaque(seed);
        frame = seed >> 2;
        ray = seed & 3u;
    }

    Float next_1d(Mask active = true) override {
        auto [hi, lo] = sample(active);
        return decode(hi, lo);
    }

    Point2f next_2d(Mask active = true) override {
        auto [hi, lo] = sample(active);
        return Point2f(decode(hi >> 8, lo >> 8), decode(hi >> 16, lo >> 16));
    }

    std::string to_string() const override { return "STBNSampler[128x128x64]"; }
    MI_DECLARE_CLASS(STBNSampler)

    void traverse_1_cb_ro(void *p, dr::detail::traverse_callback_ro fn) const override {
        if (jit_flag(JitFlag::EnableObjectTraversal))
            Base::traverse_1_cb_ro(p, fn);
        else
            dr::traverse_1_fn_ro(m_dimension_index, p, fn);
        dr::traverse_1_fn_ro(pixel, p, fn);
    }
    void traverse_1_cb_rw(void *p, dr::detail::traverse_callback_rw fn) override {
        if (jit_flag(JitFlag::EnableObjectTraversal))
            Base::traverse_1_cb_rw(p, fn);
        else
            dr::traverse_1_fn_rw(m_dimension_index, p, fn);
        dr::traverse_1_fn_rw(pixel, p, fn);
    }

private:
    uint32_t width;
    UInt32 atlas, pixel, frame, ray;

    static Float decode(UInt32 hi, UInt32 lo) {
        return (Float(((hi & 255u) << 8) | (lo & 255u)) + .5f) * (1.f / 65536.f);
    }

    std::pair<UInt32, UInt32> sample(Mask active) {
        // Each dimension and ray uses a fixed toroidal translation throughout
        // a 64-frame cycle. Change translation on wrap to avoid repeating the clip.
        UInt32 key = (m_dimension_index++ * 4u + ray) ^ ((frame >> 6) * 0x9e3779b9u);
        key ^= key >> 16;
        key *= 0x7feb352du;
        key ^= key >> 15;
        key *= 0x846ca68bu;
        key ^= key >> 16;
        UInt32 x = (pixel % width + key) & 127u;
        UInt32 y = (pixel / width + (key >> 7)) & 127u;
        UInt32 z = (frame + (key >> 14)) & 63u;
        UInt32 hi = dr::gather<UInt32>(atlas, (z * 128u + y) * 128u + x, active);
        // Keep the published samples as the high byte. A second toroidal
        // lookup fills each 8-bit bin, including the tails used by volpath.
        UInt32 lo_index = ((((z + 37u) & 63u) * 128u + ((y + 47u) & 127u)) * 128u
                           + ((x + 71u) & 127u));
        return {hi, dr::gather<UInt32>(atlas, lo_index, active)};
    }
};

// The experiment runs with the existing CUDA RGB integrators on the render host.
extern "C" MI_EXPORT void init_plugin(std::string_view name, PluginRegisterFn fn) {
    using F = dr::DiffArray<JitBackend::CUDA, float>;
    using Plugin = STBNSampler<F, Color<F, 3>>;
    fn(name, "cuda_ad_rgb", Plugin::Type, [](void *, const Properties &p) -> ref<Object> {
        return new Plugin(p);
    });
}
NAMESPACE_END(mitsuba)
