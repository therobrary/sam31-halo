#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef HALO_HIP_CHECK
#define HALO_HIP_CHECK(call)                                                   \
    do {                                                                       \
        hipError_t err__ = (call);                                             \
        if (err__ != hipSuccess) {                                             \
            fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,       \
                    hipGetErrorString(err__));                                 \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)
#endif

struct HaloStTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

inline const char* halo_skip_ws(const char* p, const char* end) {
    while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
    return p;
}

inline std::string halo_parse_json_str(const char*& p, const char* end) {
    p = halo_skip_ws(p, end);
    if (p >= end || *p != '"') {
        fprintf(stderr, "safetensors JSON expected '\"'\n");
        std::exit(1);
    }
    ++p;
    std::string out;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) ++p;
        out.push_back(*p++);
    }
    if (p < end) ++p;
    return out;
}

inline uint64_t halo_parse_json_u64(const char*& p, const char* end) {
    p = halo_skip_ws(p, end);
    uint64_t v = 0;
    while (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
        v = v * 10 + static_cast<uint64_t>(*p - '0');
        ++p;
    }
    return v;
}

inline std::unordered_map<std::string, HaloStTensorMeta> halo_parse_safetensors_header(
    const char* json, size_t len) {
    std::unordered_map<std::string, HaloStTensorMeta> map;
    const char* p = halo_skip_ws(json, json + len);
    const char* end = json + len;
    if (p >= end || *p != '{') {
        fprintf(stderr, "safetensors header missing '{'\n");
        std::exit(1);
    }
    ++p;
    while (p < end) {
        p = halo_skip_ws(p, end);
        if (p < end && *p == '}') break;
        if (p < end && *p == ',') { ++p; continue; }
        std::string key = halo_parse_json_str(p, end);
        p = halo_skip_ws(p, end);
        if (p < end && *p == ':') ++p;
        p = halo_skip_ws(p, end);
        if (p >= end || *p != '{') {
            fprintf(stderr, "safetensors expected object for %s\n", key.c_str());
            std::exit(1);
        }
        ++p;
        if (key == "__metadata__") {
            int depth = 1;
            while (p < end && depth > 0) {
                if (*p == '"') halo_parse_json_str(p, end);
                else {
                    if (*p == '{') ++depth;
                    else if (*p == '}') --depth;
                    ++p;
                }
            }
            continue;
        }
        HaloStTensorMeta meta;
        while (p < end) {
            p = halo_skip_ws(p, end);
            if (p < end && *p == '}') { ++p; break; }
            if (p < end && *p == ',') { ++p; continue; }
            std::string f = halo_parse_json_str(p, end);
            p = halo_skip_ws(p, end);
            if (p < end && *p == ':') ++p;
            p = halo_skip_ws(p, end);
            if (f == "dtype") {
                meta.dtype = halo_parse_json_str(p, end);
            } else if (f == "shape") {
                if (*p == '[') ++p;
                while (p < end) {
                    p = halo_skip_ws(p, end);
                    if (*p == ']') { ++p; break; }
                    if (*p == ',') { ++p; continue; }
                    meta.shape.push_back(static_cast<int64_t>(halo_parse_json_u64(p, end)));
                }
            } else if (f == "data_offsets") {
                if (*p == '[') ++p;
                meta.off0 = halo_parse_json_u64(p, end);
                p = halo_skip_ws(p, end);
                if (p < end && *p == ',') ++p;
                meta.off1 = halo_parse_json_u64(p, end);
                p = halo_skip_ws(p, end);
                if (p < end && *p == ']') ++p;
            } else {
                while (p < end && *p != ',' && *p != '}') ++p;
            }
        }
        map.emplace(std::move(key), std::move(meta));
    }
    return map;
}

struct HaloStFile {
    void* mapped = MAP_FAILED;
    size_t file_sz = 0;
    const uint8_t* data_base = nullptr;
    std::unordered_map<std::string, HaloStTensorMeta> meta;

    bool open_file(const char* path) {
        int fd = open(path, O_RDONLY);
        if (fd < 0) {
            perror("open safetensors");
            return false;
        }
        struct stat st{};
        fstat(fd, &st);
        file_sz = static_cast<size_t>(st.st_size);
        mapped = mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED) {
            perror("mmap safetensors");
            return false;
        }
        const uint8_t* raw = static_cast<const uint8_t*>(mapped);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, raw, 8);
        data_base = raw + 8 + hdr_len;
        meta = halo_parse_safetensors_header(reinterpret_cast<const char*>(raw + 8),
                                             static_cast<size_t>(hdr_len));
        return true;
    }

    ~HaloStFile() {
        if (mapped != MAP_FAILED) {
            munmap(mapped, file_sz);
            mapped = MAP_FAILED;
        }
    }

    template <typename T>
    T* upload(std::vector<void*>& owned, const std::string& name) const {
        auto it = meta.find(name);
        if (it == meta.end()) {
            fprintf(stderr, "Missing tensor in safetensors: %s\n", name.c_str());
            std::exit(1);
        }
        size_t bytes = it->second.off1 - it->second.off0;
        T* d_ptr = nullptr;
        HALO_HIP_CHECK(hipMalloc(&d_ptr, bytes));
        HALO_HIP_CHECK(hipMemcpy(d_ptr, data_base + it->second.off0, bytes, hipMemcpyHostToDevice));
        owned.push_back(d_ptr);
        return d_ptr;
    }

    void copy_host(const std::string& name, void* dst, size_t expected_bytes) const {
        auto it = meta.find(name);
        if (it == meta.end()) {
            fprintf(stderr, "Missing tensor in safetensors: %s\n", name.c_str());
            std::exit(1);
        }
        size_t bytes = it->second.off1 - it->second.off0;
        if (bytes != expected_bytes) {
            fprintf(stderr, "Size mismatch for %s: got %zu expected %zu\n",
                    name.c_str(), bytes, expected_bytes);
            std::exit(1);
        }
        std::memcpy(dst, data_base + it->second.off0, bytes);
    }
};
