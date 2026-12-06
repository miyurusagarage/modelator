// GGUF reader: memory-maps a GGUF file (Windows file mapping), parses its header, metadata and tensor table, and
// gives each tensor's type, shape and a pointer to its bytes. Written to the GGUF specification (ggml's file format).
#include "gguf.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstring>

const char* type_name(uint32_t t) {
    switch (t) {
        case T_F32: return "F32"; case T_F16: return "F16"; case T_BF16: return "BF16"; case T_Q8_0: return "Q8_0";
        case T_Q4_K: return "Q4_K"; case T_Q5_K: return "Q5_K"; case T_Q6_K: return "Q6_K"; case T_IQ4_XS: return "IQ4_XS";
        case T_IQ4_NL: return "IQ4_NL"; case T_Q5_1: return "Q5_1"; case T_I32: return "I32";
        default: return "?";
    }
}

namespace {
struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    template <class T> T rd() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated");
        T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
    }
    std::string str() {
        uint64_t n = rd<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s((const char*)p, (size_t)n); p += n; return s;
    }
};

void read_scalar(Cursor& c, uint32_t t, GgufValue& v) {
    switch (t) {
        case 0: v.i = c.rd<uint8_t>(); break;
        case 1: v.i = c.rd<int8_t>(); break;
        case 2: v.i = c.rd<uint16_t>(); break;
        case 3: v.i = c.rd<int16_t>(); break;
        case 4: v.i = c.rd<uint32_t>(); break;
        case 5: v.i = c.rd<int32_t>(); break;
        case 6: v.f = c.rd<float>(); v.i = (int64_t)v.f; break;
        case 7: v.i = c.rd<uint8_t>(); break;
        case 8: v.s = c.str(); break;
        case 10: v.i = (int64_t)c.rd<uint64_t>(); break;
        case 11: v.i = c.rd<int64_t>(); break;
        case 12: v.f = c.rd<double>(); v.i = (int64_t)v.f; break;
        default: throw std::runtime_error("gguf: bad value type");
    }
    if (t != 6 && t != 12 && t != 8) v.f = (double)v.i;
}
}  // namespace

GgufFile::GgufFile(const std::string& path) : path_(path) {
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
    LARGE_INTEGER sz; GetFileSizeEx(f, &sz);
    size_ = (size_t)sz.QuadPart;
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { CloseHandle(f); throw std::runtime_error("cannot map " + path); }
    map_ = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!map_) { CloseHandle(m); CloseHandle(f); throw std::runtime_error("cannot view " + path); }
    file_ = f; mapping_ = m;

    Cursor c{map_, map_ + size_};
    if (memcmp(c.p, "GGUF", 4) != 0) throw std::runtime_error("not a gguf file: " + path);
    c.p += 4;
    uint32_t ver = c.rd<uint32_t>(); (void)ver;
    uint64_t n_tensors = c.rd<uint64_t>();
    uint64_t n_kv = c.rd<uint64_t>();
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.str();
        uint32_t t = c.rd<uint32_t>();
        GgufValue v; v.type = t;
        if (t == 9) {
            uint32_t et = c.rd<uint32_t>(); uint64_t n = c.rd<uint64_t>();
            v.arr_type = et;
            for (uint64_t j = 0; j < n; ++j) {
                GgufValue e; read_scalar(c, et, e);
                if (et == 8) v.as.push_back(std::move(e.s));
                else if (et == 6 || et == 12) v.af.push_back(e.f);
                else v.ai.push_back(e.i);
            }
        } else {
            read_scalar(c, t, v);
        }
        kv_[key] = std::move(v);
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        t.name = c.str();
        t.n_dims = (int)c.rd<uint32_t>();
        for (int d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t)c.rd<uint64_t>();
        t.type = c.rd<uint32_t>();
        t.offset = c.rd<uint64_t>();
        index_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }
    uint64_t align = kv_.count("general.alignment") ? (uint64_t)kv_["general.alignment"].i : 32;
    uint64_t pos = (uint64_t)(c.p - map_);
    uint64_t data_start = (pos + align - 1) / align * align;
    for (auto& t : tensors_) {
        t.data = map_ + data_start + t.offset;
        if (data_start + t.offset + t.nbytes() > size_) throw std::runtime_error("gguf: tensor out of file " + t.name);
    }
}

GgufFile::~GgufFile() {
    if (map_) UnmapViewOfFile(map_);
    if (mapping_) CloseHandle((HANDLE)mapping_);
    if (file_) CloseHandle((HANDLE)file_);
}
