#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <tlhelp32.h>
#include <psapi.h>
#include <new>
#include <wrl/client.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <filesystem>
#include <fstream>
#include <array>
#include <algorithm>
#include <vector>
#include <cstdio>
#include "pool.h"

namespace e1 {
// Optional: set WS_GAME=name.exe to stop the run while that program is open,
// so a long run never competes with a game for the GPU.
inline void cardBoundary(){
    static ULONGLONG next=0;
    auto now=GetTickCount64();
    if(now<next)return;
    HANDLE h=CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS,0);
    if(h==INVALID_HANDLE_VALUE)throw std::runtime_error("process inventory unavailable");
    PROCESSENTRY32W p{};p.dwSize=sizeof p;
    bool busy=false;
    BOOL ok=Process32FirstW(h,&p);
    if(ok)do{
        if(getenv("WS_GAME")&&!_wcsicmp(p.szExeFile,_wgetenv(L"WS_GAME"))){busy=true;break;}
    }while(Process32NextW(h,&p));
    DWORD status=GetLastError();
    CloseHandle(h);
    if(busy||!ok||status!=ERROR_NO_MORE_FILES)
        throw std::runtime_error(busy?"game active (WS_GAME)":"incomplete process inventory");
    next=now+500;
}
inline const char* stage="startup";
inline void memory(const char* label){
    PROCESS_MEMORY_COUNTERS_EX c{};
    if(!GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&c,sizeof c))
        throw std::runtime_error("GetProcessMemoryInfo");
    printf("%s peak_working_set_bytes=%zu peak_commit_bytes=%zu current_commit=%zu\n",
           label,c.PeakWorkingSetSize,c.PeakPagefileUsage,c.PrivateUsage);
}
inline void phase(const char* name){
    stage=name;
    if(GetEnvironmentVariableA("WS_TRACE",nullptr,0)) memory(name);
}
inline void guard(){
    cardBoundary();
    static HANDLE job=CreateJobObjectW(nullptr,nullptr); // keep alive through runtime teardown
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
    lim.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    lim.ProcessMemoryLimit=2500000000ull;
    if(!job || !SetInformationJobObject(job,JobObjectExtendedLimitInformation,&lim,sizeof lim)
            || !AssignProcessToJobObject(job,GetCurrentProcess()))
        throw std::runtime_error("cannot enforce process memory limit");
    setvbuf(stdout,nullptr,_IONBF,0);
    puts("job process_commit_limit=2500000000");
    std::set_new_handler([]{fprintf(stderr,"host allocation failed during %s\n",stage);throw std::bad_alloc();});
}
using Microsoft::WRL::ComPtr;
using Resource=ComPtr<ID3D12Resource>;
using PSO=ComPtr<ID3D12PipelineState>;
using Status=D3D12_RESOURCE_STATES;
constexpr Status common=D3D12_RESOURCE_STATE_COMMON,read=D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    target=D3D12_RESOURCE_STATE_RENDER_TARGET,depthWrite=D3D12_RESOURCE_STATE_DEPTH_WRITE,
    src=D3D12_RESOURCE_STATE_COPY_SOURCE,dst=D3D12_RESOURCE_STATE_COPY_DEST,
    uav=D3D12_RESOURCE_STATE_UNORDERED_ACCESS,indirect=D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
constexpr auto rgba=DXGI_FORMAT_R8G8B8A8_UNORM;
inline void checked(HRESULT hr,const char* where,int line) {
    if(FAILED(hr)) {
        char msg[512];
        snprintf(msg,sizeof(msg),"line %d %s HRESULT 0x%08lx",line,where,hr);
        throw std::runtime_error(msg);
    }
}
#define DX(call) checked((call),#call,__LINE__)
struct Handle {
    HANDLE value=nullptr;
    ~Handle(){if(value) CloseHandle(value);}
};
struct Heap {
    ComPtr<ID3D12DescriptorHeap> ptr;
    UINT size=0;
    void make(ID3D12Device* d,D3D12_DESCRIPTOR_HEAP_TYPE type,UINT n,bool visible=false) {
        D3D12_DESCRIPTOR_HEAP_DESC desc{type,n,visible?D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE:D3D12_DESCRIPTOR_HEAP_FLAG_NONE};
        DX(d->CreateDescriptorHeap(&desc,IID_PPV_ARGS(&ptr)));
        size=d->GetDescriptorHandleIncrementSize(type);
    }
    D3D12_CPU_DESCRIPTOR_HANDLE operator[](UINT i) {
        return {ptr->GetCPUDescriptorHandleForHeapStart().ptr+i*size};
    }
};
struct Device {
    Budget budget{ceiling};
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter3> adapter;
    ComPtr<ID3D12Device> d;
    ComPtr<ID3D12InfoQueue> info;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> cmd;
    ComPtr<ID3D12Fence> done;
    Handle event;
    LUID luid{};
    u64 serial=0,peak=0,freq=0,nonlocalPeak=0;
    explicit Device(bool debug) {
        if(debug) {
            ComPtr<ID3D12Debug> layer;
            if(SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&layer)))) {
                layer->EnableDebugLayer();
                puts("D3D12 debug enabled");
            } else puts("D3D12 debug unavailable");
        }
        DX(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        for(UINT i=0;;i++) {
            ComPtr<IDXGIAdapter1> a;
            DX(factory->EnumAdapters1(i,&a));
            DXGI_ADAPTER_DESC1 desc;
            DX(a->GetDesc1(&desc));
            if(desc.VendorId!=0x10de) continue;
            printf("adapter=%ls\n",desc.Description);
            luid=desc.AdapterLuid;
            DX(a.As(&adapter));
            break;
        }
        DX(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&d)));
        if(debug) d.As(&info);
        D3D12_COMMAND_QUEUE_DESC q{};
        DX(d->CreateCommandQueue(&q,IID_PPV_ARGS(&queue)));
        DX(queue->GetTimestampFrequency(&freq));
        DX(d->CreateCommandAllocator(q.Type,IID_PPV_ARGS(&allocator)));
        DX(d->CreateCommandList(0,q.Type,allocator.Get(),nullptr,IID_PPV_ARGS(&cmd)));
        DX(cmd->Close());
        DX(d->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&done)));
        event.value=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        if(!event.value) throw std::runtime_error("fence event failed");
    }
    void sampleMemory(){
        DXGI_QUERY_VIDEO_MEMORY_INFO m{};
        DX(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&m));
        peak=std::max(peak,m.CurrentUsage);
        DX(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,&m));
        nonlocalPeak=std::max(nonlocalPeak,m.CurrentUsage);
        if(const char* mb=getenv("WS_GPU_LIMIT_MB"))if(peak>=std::stoull(mb)*1000000ull) throw std::runtime_error("GPU memory above WS_GPU_LIMIT_MB, bytes="+std::to_string(peak));
    }
    void validate() {
        if(!info) return;
        u32 errors=0;
        for(u64 j=0;j<info->GetNumStoredMessages();j++){
            SIZE_T size=0;
            DX(info->GetMessage(j,nullptr,&size));
            std::vector<char> bytes(size);
            auto m=reinterpret_cast<D3D12_MESSAGE*>(bytes.data());
            DX(info->GetMessage(j,m,&size));
            if(m->Severity<=D3D12_MESSAGE_SEVERITY_WARNING)
                fprintf(stderr,"%s\n",m->pDescription);
            errors+=m->Severity<=D3D12_MESSAGE_SEVERITY_ERROR;
        }
        info->ClearStoredMessages();
        printf("debug errors=%u\n",errors);
        if(errors) throw std::runtime_error("D3D12 validation failed");
    }
    void begin() {
        DX(allocator->Reset());
        DX(cmd->Reset(allocator.Get(),nullptr));
    }
    void submit(){
        DX(cmd->Close());
        ID3D12CommandList* batch[]={cmd.Get()};
        queue->ExecuteCommandLists(1,batch);
    }
    void finish(){
        DX(queue->Signal(done.Get(),++serial));
        DX(done->SetEventOnCompletion(serial,event.value));
        if(WaitForSingleObject(event.value,10000)!=WAIT_OBJECT_0)
            throw std::runtime_error("GPU timeout");
        DX(d->GetDeviceRemovedReason());
    }
    Resource make(D3D12_RESOURCE_DESC desc,Status initial,bool share=false,bool cpu=false) {
        auto n=d->GetResourceAllocationInfo(0,1,&desc).SizeInBytes;
        budget.reserve("D3D12",1,n);
        D3D12_HEAP_PROPERTIES heap{cpu?D3D12_HEAP_TYPE_READBACK:D3D12_HEAP_TYPE_DEFAULT};
        Resource r;
        D3D12_CLEAR_VALUE clear{};
        auto flags=desc.Flags;
        if(flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL){clear.Format=DXGI_FORMAT_D32_FLOAT;clear.DepthStencil.Depth=1;}
        if(flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) clear.Format=desc.Format;
        DX(d->CreateCommittedResource(&heap,share?D3D12_HEAP_FLAG_SHARED:D3D12_HEAP_FLAG_NONE,
            &desc,initial==uav?common:initial,clear.Format?&clear:nullptr,IID_PPV_ARGS(&r)));
        return r;
    }
    Resource buffer(u64 size,Status s,bool share=false) {
        D3D12_RESOURCE_DESC desc{D3D12_RESOURCE_DIMENSION_BUFFER,0,size,1,1,1,DXGI_FORMAT_UNKNOWN,
            {1,0},D3D12_TEXTURE_LAYOUT_ROW_MAJOR,s==uav?D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS:D3D12_RESOURCE_FLAG_NONE};
        return make(desc,s,share,s==dst);
    }
    void transition(Resource& r,Status a,Status b){
        D3D12_RESOURCE_BARRIER x{};
        x.Transition={r.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,a,b};
        cmd->ResourceBarrier(1,&x);
    }
    void barrier(){
        D3D12_RESOURCE_BARRIER x{};
        x.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
        cmd->ResourceBarrier(1,&x);
    }
    void grow(Resource& pool,bool compare,std::vector<Segment>& reference) {
        ComPtr<ID3D12Fence> ready;
        DX(d->CreateFence(0,D3D12_FENCE_FLAG_SHARED,IID_PPV_ARGS(&ready)));
        Handle a,b;
        DX(d->CreateSharedHandle(pool.Get(),nullptr,GENERIC_ALL,nullptr,&a.value));
        DX(d->CreateSharedHandle(ready.Get(),nullptr,GENERIC_ALL,nullptr,&b.value));
        auto desc=pool->GetDesc();
        populate(a.value,b.value,d->GetResourceAllocationInfo(0,1,&desc).SizeInBytes,&luid,budget,compare,reference,
                 [this]{cardBoundary();sampleMemory();});
        DX(queue->Wait(ready.Get(),1));
    }
};
struct Shader {
    std::vector<char> bytes;
    explicit Shader(const char* name){
        wchar_t exe[MAX_PATH];
        GetModuleFileNameW(nullptr,exe,MAX_PATH);
        auto path=std::filesystem::path(exe).parent_path()/(std::string(name)+".dxil");
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        if(!file) throw std::runtime_error(path.string());
        bytes.resize(size_t(file.tellg()));
        file.seekg(0);
        if(!file.read(bytes.data(),bytes.size())) throw std::runtime_error("shader read");
    }
    operator D3D12_SHADER_BYTECODE() const { return {bytes.data(),bytes.size()}; }
};
}
