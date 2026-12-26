// A small Direct3D 11 device: buffers, compiled shaders and one constant block.
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <DirectXMath.h>
#include "common.h"
using Microsoft::WRL::ComPtr;
using namespace DirectX;
using V = XMFLOAT4;
using U = XMUINT4;

inline void check(HRESULT hr, const string &op) {
    if (SUCCEEDED(hr)) return;
    ostringstream s;
    s << op << " (0x" << hex << uint(hr) << ")";
    throw runtime_error(s.str());
}
#define DX(op) check((op), #op)

struct Field {
    ComPtr<ID3D11Resource> res;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
};

struct Device {
    static constexpr uint CONSTANTS = 128;
    ComPtr<IDXGIAdapter3> adapter;
    ComPtr<ID3D11Device> d;
    ComPtr<ID3D11DeviceContext> c;
    ComPtr<ID3D11Buffer> block;
    ComPtr<ID3D11SamplerState> sampler;
    unsigned long long peak = 0; // most local video memory seen in use, bytes

    Device() {
        ComPtr<IDXGIFactory1> factory;
        DX(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        // The hardware adapter with the most memory of its own.
        size_t largest = 0;
        for (uint j = 0;; j++) {
            ComPtr<IDXGIAdapter1> a;
            HRESULT hr = factory->EnumAdapters1(j, &a);
            if (hr == DXGI_ERROR_NOT_FOUND) break;
            DX(hr);
            DXGI_ADAPTER_DESC1 desc{};
            DX(a->GetDesc1(&desc));
            if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && desc.DedicatedVideoMemory > largest) {
                DX(a.As(&adapter));
                largest = desc.DedicatedVideoMemory;
            }
        }
        require(adapter.Get() != nullptr, "a Direct3D 11 graphics card is required");
        D3D_FEATURE_LEVEL got{}, level = D3D_FEATURE_LEVEL_11_0;
        DX(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                             D3D11_CREATE_DEVICE_BGRA_SUPPORT, &level, 1, D3D11_SDK_VERSION, &d, &got, &c));
        D3D11_BUFFER_DESC b{};
        b.ByteWidth = CONSTANTS;
        b.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        DX(d->CreateBuffer(&b, nullptr, &block));
        D3D11_SAMPLER_DESC s{};
        s.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        s.AddressU = s.AddressV = s.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        s.ComparisonFunc = D3D11_COMPARISON_NEVER;
        DX(d->CreateSamplerState(&s, &sampler));
    }
    void sampleMemory() {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        DX(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info));
        peak = max(peak, info.CurrentUsage);
    }
    void bind() {
        c->CSSetConstantBuffers(0, 1, block.GetAddressOf());
        c->VSSetConstantBuffers(0, 1, block.GetAddressOf());
        c->PSSetConstantBuffers(0, 1, block.GetAddressOf());
        c->CSSetSamplers(0, 1, sampler.GetAddressOf());
        c->VSSetSamplers(0, 1, sampler.GetAddressOf());
        c->PSSetSamplers(0, 1, sampler.GetAddressOf());
    }
    // Every shader has one constant block, in register b0.
    template <class T> void constants(const T &data) {
        static_assert(sizeof(T) <= CONSTANTS && is_trivially_copyable_v<T>);
        char bytes[CONSTANTS]{};
        memcpy(bytes, &data, sizeof(T));
        c->UpdateSubresource(block.Get(), 0, nullptr, bytes, 0, 0);
    }

    // With data the buffer is read only, without it shaders can write to it.
    Field buf(uint count, uint stride = 16, const void *data = nullptr) {
        Field r{};
        ComPtr<ID3D11Buffer> b;
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = count * stride;
        desc.StructureByteStride = stride;
        desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | (data ? 0 : D3D11_BIND_UNORDERED_ACCESS);
        desc.Usage = data ? D3D11_USAGE_IMMUTABLE : D3D11_USAGE_DEFAULT;
        D3D11_SUBRESOURCE_DATA init{data, 0, 0};
        DX(d->CreateBuffer(&desc, data ? &init : nullptr, &b));
        r.res = b;
        DX(d->CreateShaderResourceView(b.Get(), nullptr, &r.srv));
        if (!data) DX(d->CreateUnorderedAccessView(b.Get(), nullptr, &r.uav));
        return r;
    }
    ComPtr<ID3D11Buffer> readback(uint bytes) {
        ComPtr<ID3D11Buffer> b;
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = bytes;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        DX(d->CreateBuffer(&desc, nullptr, &b));
        return b;
    }
    // Compiled shaders sit next to the programs.
    template <class T> ComPtr<T> shader(const string &name) {
        wchar_t exe[32768];
        GetModuleFileNameW(nullptr, exe, 32768);
        auto path = filesystem::path(exe).parent_path() / (name + ".cso");
        ifstream file(path, ios::binary | ios::ate);
        require(bool(file), "missing shader " + path.string());
        vector<char> bytes(size_t(file.tellg()));
        file.seekg(0);
        file.read(bytes.data(), bytes.size());
        ComPtr<T> sh;
        if constexpr (is_same_v<T, ID3D11ComputeShader>)
            DX(d->CreateComputeShader(bytes.data(), bytes.size(), nullptr, &sh));
        if constexpr (is_same_v<T, ID3D11VertexShader>)
            DX(d->CreateVertexShader(bytes.data(), bytes.size(), nullptr, &sh));
        if constexpr (is_same_v<T, ID3D11PixelShader>)
            DX(d->CreatePixelShader(bytes.data(), bytes.size(), nullptr, &sh));
        return sh;
    }
    void cleanCS() {
        ID3D11ShaderResourceView *a[16]{};
        ID3D11UnorderedAccessView *b[8]{};
        c->CSSetShaderResources(0, 16, a);
        c->CSSetUnorderedAccessViews(0, 8, b, nullptr);
    }
    void dispatch(ID3D11ComputeShader *cs, uint x, uint y = 1) {
        c->CSSetShader(cs, nullptr, 0);
        c->Dispatch(x, y, 1);
    }
};
