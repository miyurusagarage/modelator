// Minimal GGUF reader: metadata, tensor table and a read-only memory map of the file (Windows).
#pragma once
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

enum GgmlType : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
    T_IQ4_NL = 20, T_IQ4_XS = 23, T_I8 = 24, T_I16 = 25, T_I32 = 26, T_I64 = 27, T_F64 = 28, T_BF16 = 30,
};

inline int type_block(uint32_t t) {
    switch (t) {
        case T_F32: case T_F16: case T_BF16: case T_I8: case T_I16: case T_I32: case T_I64: case T_F64: return 1;
        case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0: case T_Q8_1: case T_IQ4_NL: return 32;
        default: return 256;
    }
}
inline int type_size(uint32_t t) {
    switch (t) {
        case T_F32: return 4; case T_F16: return 2; case T_BF16: return 2; case T_I8: return 1; case T_I16: return 2;
        case T_I32: return 4; case T_I64: return 8; case T_F64: return 8;
        case T_Q4_0: return 18; case T_Q4_1: return 20; case T_Q5_0: return 22; case T_Q5_1: return 24;
        case T_Q8_0: return 34; case T_Q8_1: return 36; case T_IQ4_NL: return 18;
        case T_Q2_K: return 84; case T_Q3_K: return 110; case T_Q4_K: return 144; case T_Q5_K: return 176;
        case T_Q6_K: return 210; case T_Q8_K: return 292; case T_IQ4_XS: return 136;
    }
    throw std::runtime_error("unknown ggml type " + std::to_string(t));
}
const char* type_name(uint32_t t);

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    uint64_t offset = 0;  // from data start
    const uint8_t* data = nullptr;  // into the map
    size_t nbytes() const {
        int64_t n = ne[0] * ne[1] * ne[2] * ne[3];
        return (size_t)(n / type_block(type)) * type_size(type);
    }
    size_t row_bytes() const { return (size_t)(ne[0] / type_block(type)) * type_size(type); }
};

struct GgufValue {
    uint32_t type = 0;          // gguf value type
    int64_t i = 0;              // ints, bools
    double f = 0;               // floats
    std::string s;
    std::vector<int64_t> ai;    // int arrays (incl. bool arrays)
    std::vector<double> af;
    std::vector<std::string> as;
    uint32_t arr_type = 0;
};

class GgufFile {
public:
    explicit GgufFile(const std::string& path);
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const GgufTensor* find(const std::string& name) const {
        auto it = index_.find(name);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    }
    const GgufTensor& get(const std::string& name) const {
        auto* t = find(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        return *t;
    }
    bool has_kv(const std::string& k) const { return kv_.count(k) != 0; }
    const GgufValue& kv(const std::string& k) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) throw std::runtime_error("missing key " + k);
        return it->second;
    }
    int64_t kv_int(const std::string& k) const { return kv(k).i; }
    double kv_float(const std::string& k) const { return kv(k).f; }
    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const uint8_t* base() const { return map_; }
    size_t size() const { return size_; }
    const std::string& path() const { return path_; }

private:
    std::string path_;
    void* file_ = nullptr;
    void* mapping_ = nullptr;
    const uint8_t* map_ = nullptr;
    size_t size_ = 0;
    std::map<std::string, GgufValue> kv_;
    std::vector<GgufTensor> tensors_;
    std::map<std::string, size_t> index_;
};
