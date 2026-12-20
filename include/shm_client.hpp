#pragma once

#include "duck_shm.hpp"
#include <stdexcept>
#include <string>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

class ShmClient {
public:
    explicit ShmClient(bool is_master, const std::string& custom_name = "")
        : is_master_(is_master),
          shm_name_(custom_name.empty() ? std::string(MICRODUCK_SHM_NAME) : custom_name) {
        int flags = O_RDWR;
        if (is_master_) {
            flags |= O_CREAT;
        }

        fd_ = shm_open(shm_name_.c_str(), flags, 0660);
        if (fd_ < 0) {
            throw std::runtime_error("shm_open failed for Microduck IPC");
        }

        if (is_master_) {
            if (ftruncate(fd_, sizeof(DuckSharedMemory)) != 0) {
                close(fd_);
                throw std::runtime_error("ftruncate failed");
            }
        }

        void* ptr = mmap(nullptr, sizeof(DuckSharedMemory), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) {
            close(fd_);
            throw std::runtime_error("mmap failed");
        }

        shm_ = static_cast<DuckSharedMemory*>(ptr);

        if (is_master_) {
            // Avoid non-atomic placement-new clobbering if an active ABI-matching client is already attached
            if (!shm_->is_abi_valid() || shm_->header.active_clients.load(std::memory_order_acquire) == 0u) {
                new (shm_) DuckSharedMemory();
                shm_->stamp_abi_header();
            }
            shm_->header.active_clients.fetch_add(1u, std::memory_order_acq_rel);
        } else {
            if (!shm_->is_abi_valid()) {
                munmap(shm_, sizeof(DuckSharedMemory));
                shm_ = nullptr;
                close(fd_);
                fd_ = -1;
                throw std::runtime_error("SHM ABI version/magic/size mismatch (rebuild client & robotd)");
            }
            shm_->header.active_clients.fetch_add(1u, std::memory_order_acq_rel);
        }
    }

    ~ShmClient() {
        if (shm_ != nullptr) {
            shm_->header.active_clients.fetch_sub(1u, std::memory_order_acq_rel);
            munmap(shm_, sizeof(DuckSharedMemory));
            shm_ = nullptr;
        }
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
        if (is_master_) {
            shm_unlink(shm_name_.c_str());
        }
    }

    DuckSharedMemory* get() { return shm_; }

private:
    int fd_{-1};
    bool is_master_{false};
    std::string shm_name_;
    DuckSharedMemory* shm_{nullptr};
};

#else
// Windows fallback implementation using Windows Named Shared Memory
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

class ShmClient {
public:
    explicit ShmClient(bool is_master, const std::string& custom_name = "")
        : is_master_(is_master),
          shm_name_(custom_name.empty() ? std::string("Local\\microduck_ipc_shm") : custom_name) {
        const char* map_name = shm_name_.c_str();
        bool existed = false;
        if (is_master_) {
            h_map_ = CreateFileMappingA(
                INVALID_HANDLE_VALUE,
                nullptr,
                PAGE_READWRITE,
                0,
                sizeof(DuckSharedMemory),
                map_name
            );
            if (h_map_ == nullptr) {
                throw std::runtime_error("CreateFileMapping failed on Windows");
            }
            existed = (GetLastError() == ERROR_ALREADY_EXISTS);
        } else {
            h_map_ = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, map_name);
            if (h_map_ == nullptr) {
                throw std::runtime_error("OpenFileMapping failed on Windows");
            }
        }

        void* ptr = MapViewOfFile(h_map_, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(DuckSharedMemory));
        if (ptr == nullptr) {
            CloseHandle(h_map_);
            throw std::runtime_error("MapViewOfFile failed on Windows");
        }

        shm_ = static_cast<DuckSharedMemory*>(ptr);
        if (is_master_) {
            if (!existed || !shm_->is_abi_valid() || shm_->header.active_clients.load(std::memory_order_acquire) == 0u) {
                new (shm_) DuckSharedMemory();
                shm_->stamp_abi_header();
            }
            shm_->header.active_clients.fetch_add(1u, std::memory_order_acq_rel);
        } else {
            if (!shm_->is_abi_valid()) {
                UnmapViewOfFile(shm_);
                shm_ = nullptr;
                CloseHandle(h_map_);
                h_map_ = nullptr;
                throw std::runtime_error("SHM ABI version/magic/size mismatch (rebuild client & robotd)");
            }
            shm_->header.active_clients.fetch_add(1u, std::memory_order_acq_rel);
        }
    }

    ~ShmClient() {
        if (shm_ != nullptr) {
            shm_->header.active_clients.fetch_sub(1u, std::memory_order_acq_rel);
            UnmapViewOfFile(shm_);
            shm_ = nullptr;
        }
        if (h_map_ != nullptr) {
            CloseHandle(h_map_);
            h_map_ = nullptr;
        }
    }

    DuckSharedMemory* get() { return shm_; }

private:
    HANDLE h_map_{nullptr};
    bool is_master_{false};
    std::string shm_name_;
    DuckSharedMemory* shm_{nullptr};
};
#endif
