#pragma once
#include "core/types.h"
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <array>

namespace ws::png {
using Byte = std::uint8_t;
using Bytes = std::vector<Byte>;
using Span = std::span<const Byte>;
struct Pixel { Byte r,g,b; bool operator==(const Pixel&) const = default; };
static_assert(sizeof(Pixel)==3);
constexpr Byte signature[]{137,80,78,71,13,10,26,10};

inline u32 crc(Span data) {
    // Same reflected polynomial, one table lookup per byte. The old
    // bit loop kept the GPU idle during the numbered flight export.
    static constexpr auto table=[](){
        std::array<u32,256> entries{};
        for(u32 j=0;j<256;j++){
            u32 v=j;
            for(int i=0;i<8;i++)v=(v>>1)^((v&1)?0xedb88320u:0u);
            entries[j]=v;
        }
        return entries;
    }();
    u32 r = ~0u;
    for (Byte b : data) r=table[(r^b)&255]^(r>>8);
    return ~r;
}
inline u32 adler(Span data) {
    u32 a=1,b=0;
    while(!data.empty()){
        // Even with all bytes 255 and both starting sums 65520,
        // b stays below 2.41 billion until the next reduction.
        auto block=data.first((std::min)(data.size(),size_t(4096)));
        for(Byte c:block){a+=c;b+=a;}
        a%=65521;b%=65521;
        data=data.subspan(block.size());
    }
    return (b<<16)|a;
}
inline void put(Bytes& out, u32 v) {
    for (int i=24; i>=0; i-=8) out.push_back(Byte(v>>i));
}
inline void chunk(Bytes& out, const char* type, Span data) {
    put(out,u32(data.size()));
    auto start = out.size();
    out.insert(out.end(),type,type+4);
    out.insert(out.end(),data.begin(),data.end());
    put(out,crc(Span(out).subspan(start)));
}
inline Bytes encode(u32 w, u32 h, std::span<const Pixel> pixels) {
    if (!w || !h || u64(w)*h!=pixels.size() || pixels.size()>500000000)
        throw std::runtime_error("invalid PNG dimensions");
    Bytes out(std::begin(signature),std::end(signature)), header;
    put(header,w);
    put(header,h);
    header.insert(header.end(),{8,2,0,0,0});
    chunk(out,"IHDR",header);
    Bytes raw;
    raw.reserve((3ull*w+1)*h);
    for (u32 y=0; y<h; ++y) {
        raw.push_back(0);
        auto p = reinterpret_cast<const Byte*>(pixels.data()+w*y);
        raw.insert(raw.end(),p,p+3*w);
    }
    Bytes z{0x78,0x01}; // zlib with stored DEFLATE blocks
    z.reserve(raw.size()+6+5*((raw.size()+65534)/65535));
    Span left(raw);
    while (!left.empty()) {
        auto n = (std::min)(left.size(),size_t(65535));
        z.insert(z.end(),{Byte(n==left.size()),Byte(n),Byte(n>>8),Byte(~n),Byte((~n)>>8)});
        z.insert(z.end(),left.data(),left.data()+n);
        left = left.subspan(n);
    }
    put(z,adler(raw));
    chunk(out,"IDAT",z);
    chunk(out,"IEND",{});
    return out;
}
inline void write(const char* path, u32 w, u32 h, std::span<const Pixel> image) {
    auto data = encode(w,h,image);
    std::ofstream file;
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file.open(path,std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()),std::streamsize(data.size()));
    file.close();
}

// Reader for exactly the RGB8, single-IDAT, filter-zero subset emitted above.
inline void expect(bool ok) {
    if (!ok) throw std::runtime_error("corrupt or unsupported PNG");
}
inline Span take(Span& input, size_t n) {
    expect(input.size()>=n);
    auto result = input.first(n);
    input = input.subspan(n);
    return result;
}
inline u32 get(Span& in) {
    u32 v=0;
    for (Byte c : take(in,4)) v=(v<<8)|c;
    return v;
}
inline Span read_chunk(Span& in, const char* name) {
    auto n = get(in);
    auto body = take(in,4ull+n);
    expect(std::equal(body.begin(),body.begin()+4,name) && crc(body)==get(in));
    return body.subspan(4);
}
inline std::vector<Pixel> decode(Span in, u32& w, u32& h) {
    auto sig = take(in,8);
    expect(std::equal(sig.begin(),sig.end(),signature));
    auto header = read_chunk(in,"IHDR");
    w=get(header);
    h=get(header);
    constexpr Byte format[]{8,2,0,0,0};
    expect(std::equal(header.begin(),header.end(),std::begin(format),std::end(format)));
    auto z = read_chunk(in,"IDAT");
    expect(read_chunk(in,"IEND").empty() && in.empty());
    auto prefix = take(z,2);
    expect(prefix[0]==0x78 && prefix[1]==1);
    Bytes raw;
    bool last = false;
    while (!last) {
        auto b = take(z,5);
        expect(b[0]<=1 && b[1]+b[3]==255 && b[2]+b[4]==255);
        last = b[0]==1;
        auto block = take(z,b[1]+256u*b[2]);
        raw.insert(raw.end(),block.begin(),block.end());
    }
    expect(get(z)==adler(raw) && z.empty() && w && h && u64(w)*h<=500000000
           && raw.size()==(3ull*w+1)*h);
    std::vector<Pixel> pixels;
    Span rows(raw);
    for (u32 y=0; y<h; ++y) {
        expect(take(rows,1)[0]==0);
        for (u32 x=0; x<w; ++x) {
            auto p = take(rows,3);
            pixels.push_back({p[0],p[1],p[2]});
        }
    }
    return pixels;
}
} // namespace ws::png
