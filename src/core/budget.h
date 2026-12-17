#pragma once
#include "types.h"
#include <stdexcept>
#include <string>
#include <utility>

namespace ws {
struct Budget {
    u64 limit, used = 0;
    void reserve(const char* name, u64 count, u64 size) {
        if (count > (limit-used)/size)
            throw std::runtime_error(std::string(name)+" exceeds byte budget: count="+
                std::to_string(count)+" stride="+std::to_string(size)+" used="+
                std::to_string(used)+" limit="+std::to_string(limit));
        used += count*size;
    }
};

// All persistent and temporary engine allocations pass through this owner.
template<class Backend, class T> class Buffer {
    Budget& budget;
public:
    T* const data;
    const u64 capacity;
    Buffer(Budget& b, const char* name, u64 n) :
        budget(b), data(allocate(b,name,n)), capacity(n) {}
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (data) Backend::release(data);
        budget.used -= capacity*sizeof(T);
    }
private:
    static T* allocate(Budget& b, const char* name, u64 n) {
        b.reserve(name,n,sizeof(T));
        try {
            return n ? static_cast<T*>(Backend::allocate(n*sizeof(T))) : nullptr;
        } catch (...) {
            b.used -= n*sizeof(T);
            throw;
        }
    }
};
} // namespace ws
