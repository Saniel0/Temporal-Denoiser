// Headless, single-sequence Vulkan runner for NRD 4.18 / NRI 191.
// stdin carries the projection, then a view and four tightly packed textures per frame.
// stdout carries one RGBA16F RELAX output per frame. Diagnostics go to stderr.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "NRI.h"
#include "Extensions/NRIDeviceCreation.h"
#include "Extensions/NRIHelper.h"
#include "NRD.h"
#include "NRDIntegration.hpp"

#define CHECK(call) do { if (static_cast<int>(call) != 0) throw std::runtime_error(#call); } while (0)

static void readBytes(void* data, size_t size) {
    if (std::fread(data, 1, size, stdin) != size)
        throw std::runtime_error("Incomplete NRD input");
}

static uint32_t alignUp(uint32_t size, uint32_t alignment) {
    return (size + alignment - 1) / alignment * alignment;
}

static void run(uint16_t width, uint16_t height, int frames) {
    nri::DeviceCreationDesc creation{};
    creation.graphicsAPI = nri::GraphicsAPI::VK;
    creation.callbackInterface.MessageCallback = [](nri::Message, const char*, uint32_t, const char* msg, void*) {
        std::fprintf(stderr, "NRI: %s\n", msg);
    };
    nri::Device* device = nullptr;
    CHECK(nri::nriCreateDevice(creation, device));
    nri::CoreInterface core{};
    nri::HelperInterface helper{};
    CHECK(nri::nriGetInterface(*device, NRI_INTERFACE(nri::CoreInterface), &core));
    CHECK(nri::nriGetInterface(*device, NRI_INTERFACE(nri::HelperInterface), &helper));
    nri::Queue* queue = nullptr;
    CHECK(core.GetQueue(*device, nri::QueueType::GRAPHICS, 0, queue));
    nri::CommandAllocator* allocator = nullptr;
    nri::CommandBuffer* cmd = nullptr;
    CHECK(core.CreateCommandAllocator(*queue, allocator));
    CHECK(core.CreateCommandBuffer(*allocator, cmd));

    constexpr nrd::Identifier id = 1;
    const nrd::DenoiserDesc denoiser{id, nrd::Denoiser::RELAX_DIFFUSE};
    nrd::IntegrationCreationDesc desc{};
    desc.resourceWidth = width;
    desc.resourceHeight = height;
    desc.queuedFrameNum = 1;
    desc.enableWholeLifetimeDescriptorCaching = true;
    nrd::Integration integration;
    CHECK(integration.Recreate(desc, {{}, &denoiser, 1}, device));
    nrd::RelaxSettings settings{};
    settings.diffusePrepassBlurRadius = 0; // No secondary hit distances in the archive.
    settings.minMaterialForDiffuse = 0; // Separate demodulated surfaces from zero-guide surfaces.
    settings.diffuseMaxAccumulatedFrameNum = nrd::GetMaxAccumulatedFrameNum(0.5f, 24.0f);
    settings.diffuseMaxFastAccumulatedFrameNum = 2;
    settings.historyFixFrameNum = 1;
    CHECK(integration.SetDenoiserSettings(id, &settings));

    using Format = nri::Format;
    using Slot = nrd::ResourceType;
    const std::array formats{Format::RG32_SFLOAT, Format::R10_G10_B10_A2_UNORM,
                             Format::R32_SFLOAT, Format::RGBA16_SFLOAT, Format::RGBA16_SFLOAT};
    const std::array slots{Slot::IN_MV, Slot::IN_NORMAL_ROUGHNESS, Slot::IN_VIEWZ,
                           Slot::IN_DIFF_RADIANCE_HITDIST, Slot::OUT_DIFF_RADIANCE_HITDIST};
    const std::array<uint32_t, 4> bytesPerPixel{8, 4, 4, 8};
    std::array<nri::Texture*, 5> textures{};
    for (size_t i = 0; i < textures.size(); ++i) {
        nri::TextureDesc texture{};
        texture.type = nri::TextureType::TEXTURE_2D;
        texture.format = formats[i];
        texture.usage = nri::TextureUsageBits::SHADER_RESOURCE;
        if (i == 4)
            texture.usage |= nri::TextureUsageBits::SHADER_RESOURCE_STORAGE;
        texture.width = width;
        texture.height = height;
        texture.depth = texture.mipNum = texture.layerNum = texture.sampleNum = 1;
        CHECK(core.CreateCommittedTexture(*device, nri::MemoryLocation::DEVICE, 0, texture, textures[i]));
    }

    auto& alignment = core.GetDeviceDesc(*device).memoryAlignment;
    nri::TextureDataLayoutDesc layout{};
    layout.rowPitch = alignUp(width * 8, alignment.uploadBufferTextureRow);
    layout.slicePitch = alignUp(layout.rowPitch * height, alignment.uploadBufferTextureSlice);
    nri::Buffer* readback = nullptr;
    CHECK(core.CreateCommittedBuffer(*device, nri::MemoryLocation::HOST_READBACK, 0, {layout.slicePitch}, readback));

    const nri::AccessLayoutStage sampled{nri::AccessBits::SHADER_RESOURCE, nri::Layout::SHADER_RESOURCE, nri::StageBits::COMPUTE_SHADER};
    const nri::AccessLayoutStage copySrc{nri::AccessBits::COPY_SOURCE, nri::Layout::COPY_SOURCE, nri::StageBits::COPY};
    nri::AccessLayoutStage outputState{};
    std::array<std::vector<uint8_t>, 4> input;
    std::array<nri::TextureSubresourceUploadDesc, 4> subresources{};
    std::array<nri::TextureUploadDesc, 4> uploads{};
    for (size_t i = 0; i < input.size(); ++i) {
        uint32_t pitch = width * bytesPerPixel[i];
        input[i].resize(size_t(pitch) * height);
        subresources[i] = {input[i].data(), 1, pitch, pitch * height};
        uploads[i] = {&subresources[i], textures[i], sampled, nri::PlaneBits::ALL};
    }
    nrd::CommonSettings common{};
    for (auto size : {common.resourceSize, common.resourceSizePrev, common.rectSize, common.rectSizePrev}) {
        size[0] = width;
        size[1] = height;
    }
    common.motionVectorScale[0] = 1.0f / width;
    common.motionVectorScale[1] = 1.0f / height;
    common.timeDeltaBetweenFrames = 1000.0f / 24.0f;
    common.denoisingRange = 9999.0f;
    readBytes(common.viewToClipMatrix, sizeof(common.viewToClipMatrix));
    std::memcpy(common.viewToClipMatrixPrev, common.viewToClipMatrix, sizeof(common.viewToClipMatrix));
    for (int t = 0; t < frames; ++t) {
        readBytes(common.worldToViewMatrix, sizeof(common.worldToViewMatrix));
        if (t == 0)
            std::memcpy(common.worldToViewMatrixPrev, common.worldToViewMatrix, sizeof(common.worldToViewMatrix));
        common.frameIndex = t;
        common.accumulationMode = t ? nrd::AccumulationMode::CONTINUE : nrd::AccumulationMode::CLEAR_AND_RESTART;
        for (auto& plane : input)
            readBytes(plane.data(), plane.size());
        CHECK(helper.UploadData(*queue, uploads.data(), uploads.size(), nullptr, 0));
        core.ResetCommandAllocator(*allocator);
        CHECK(core.BeginCommandBuffer(*cmd, nullptr));
        integration.NewFrame();
        CHECK(integration.SetCommonSettings(common));
        nrd::ResourceSnapshot snapshot;
        for (size_t i = 0; i < textures.size(); ++i) {
            nrd::Resource resource{};
            resource.nri.texture = textures[i];
            resource.state = i == 4 ? outputState : sampled;
            snapshot.SetResource(slots[i], resource);
        }
        integration.Denoise(&id, 1, *cmd, snapshot);
        nri::TextureBarrierDesc transition{};
        transition.texture = textures.back();
        transition.before = snapshot.slots[size_t(slots.back())]->state;
        transition.after = copySrc;
        transition.mipNum = transition.layerNum = 1;
        transition.planes = nri::PlaneBits::ALL;
        nri::BarrierDesc barrier{};
        barrier.textures = &transition;
        barrier.textureNum = 1;
        core.CmdBarrier(*cmd, barrier);
        outputState = copySrc;
        nri::TextureRegionDesc region{};
        region.width = width;
        region.height = height;
        region.depth = 1;
        region.planes = nri::PlaneBits::ALL;
        core.CmdReadbackTextureToBuffer(*cmd, *readback, layout, *textures.back(), region);
        CHECK(core.EndCommandBuffer(*cmd));
        nri::QueueSubmitDesc submit{};
        submit.commandBuffers = &cmd;
        submit.commandBufferNum = 1;
        CHECK(core.QueueSubmit(*queue, submit));
        CHECK(core.QueueWaitIdle(queue));
        auto* data = static_cast<uint8_t*>(core.MapBuffer(*readback, 0, layout.slicePitch));
        if (!data) throw std::runtime_error("Unable to map NRD readback");
        for (uint32_t y = 0; y < height; ++y)
            if (std::fwrite(data + y * layout.rowPitch, 8, width, stdout) != width)
                throw std::runtime_error("Incomplete NRD readback");
        std::fflush(stdout);
        core.UnmapBuffer(*readback);
        std::memcpy(common.worldToViewMatrixPrev, common.worldToViewMatrix, sizeof(common.worldToViewMatrix));
    }
    integration.Destroy();
    for (auto* tex : textures) core.DestroyTexture(tex);
    core.DestroyBuffer(readback);
    core.DestroyCommandBuffer(cmd);
    core.DestroyCommandAllocator(allocator);
    nri::nriDestroyDevice(device);
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("Usage: relax WIDTH HEIGHT FRAMES");
        int width = std::stoi(argv[1]), height = std::stoi(argv[2]), frames = std::stoi(argv[3]);
        if (width < 1 || width > 16384 || height < 1 || height > 16384 || frames < 1)
            throw std::runtime_error("Invalid NRD dimensions");
        run(width, height, frames);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "NRD RELAX failed: %s\n", e.what());
        return 1;
    }
}
