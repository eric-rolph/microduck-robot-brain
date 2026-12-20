#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <string>

#include "duck_shm.hpp"

namespace microduck {

/// Fixed-size trivially-copyable telemetry snapshot recorded every 50 Hz RT tick (0 heap allocs).
struct FlightFrame {
    uint64_t tick{0};
    uint64_t timestamp_ns{0};
    uint32_t fault_flags{0};
    uint8_t safety_tier{0};
    uint8_t torque_enabled{1};
    uint8_t policy_mode{0};
    uint8_t sensor_ok{1};
    float tilt_deg{0.0f};
    float battery_volts{7.4f};
    float max_temp_c{28.0f};
    float max_current_ma{0.0f};
    float inference_us{0.0f};
    float loop_jitter_us{0.0f};
    std::array<float, MICRODUCK_NUM_DOFS> joint_pos{};
    std::array<float, MICRODUCK_NUM_DOFS> joint_target{};
};

/// Pre-allocated lock-free ring buffer (default 512 frames = 10.24 s @ 50 Hz) for post-fault black-box forensics.
/// `record()` performs strictly O(1) stack/in-place stores with ZERO heap allocations and ZERO syscalls.
template <size_t Capacity = 512>
class FlightRecorder {
public:
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 16, "Capacity must be power of two >= 16");

    void reset() noexcept {
        write_count_.store(0, std::memory_order_relaxed);
    }

    void record(const FlightFrame& frame) noexcept {
        const uint64_t idx = write_count_.load(std::memory_order_relaxed);
        ring_[static_cast<size_t>(idx & (Capacity - 1))] = frame;
        write_count_.store(idx + 1, std::memory_order_release);
    }

    uint64_t total_recorded() const noexcept {
        return write_count_.load(std::memory_order_acquire);
    }

    size_t buffered_count() const noexcept {
        const uint64_t n = total_recorded();
        return static_cast<size_t>(n < Capacity ? n : Capacity);
    }

    bool read_chronological(size_t offset_from_oldest, FlightFrame& out) const noexcept {
        const uint64_t total = total_recorded();
        const size_t avail = static_cast<size_t>(total < Capacity ? total : Capacity);
        if (offset_from_oldest >= avail) return false;
        const uint64_t start_idx = (total > Capacity) ? (total - Capacity) : 0;
        out = ring_[static_cast<size_t>((start_idx + offset_from_oldest) & (Capacity - 1))];
        return true;
    }

    /// Flush chronological ring buffer to CSV (call ONLY outside RT loop or from non-RT dumper thread).
    bool dump_csv(const std::string& path) const {
        std::ofstream out(path, std::ios::trunc);
        if (!out.is_open()) return false;
        out << "tick,timestamp_ns,safety_tier,fault_flags,torque_enabled,policy_mode,sensor_ok,"
               "tilt_deg,battery_volts,max_temp_c,max_current_ma,inference_us,loop_jitter_us";
        for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) out << ",qpos_" << j;
        for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) out << ",qtar_" << j;
        out << "\n";

        const size_t n = buffered_count();
        out << std::fixed << std::setprecision(5);
        for (size_t i = 0; i < n; ++i) {
            FlightFrame f{};
            if (!read_chronological(i, f)) continue;
            out << f.tick << ',' << f.timestamp_ns << ','
                << static_cast<int>(f.safety_tier) << ',' << f.fault_flags << ','
                << static_cast<int>(f.torque_enabled) << ',' << static_cast<int>(f.policy_mode) << ','
                << static_cast<int>(f.sensor_ok) << ',' << f.tilt_deg << ',' << f.battery_volts << ','
                << f.max_temp_c << ',' << f.max_current_ma << ',' << f.inference_us << ',' << f.loop_jitter_us;
            for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) out << ',' << f.joint_pos[static_cast<size_t>(j)];
            for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) out << ',' << f.joint_target[static_cast<size_t>(j)];
            out << "\n";
        }
        return out.good();
    }

    /// Flush chronological ring buffer to compact raw binary record stream.
    bool dump_binary(const std::string& path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return false;
        const uint32_t magic = 0x4D444652u; // "MDFR"
        const uint32_t count = static_cast<uint32_t>(buffered_count());
        const uint32_t rec_sz = static_cast<uint32_t>(sizeof(FlightFrame));
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        out.write(reinterpret_cast<const char*>(&rec_sz), sizeof(rec_sz));
        for (size_t i = 0; i < count; ++i) {
            FlightFrame f{};
            if (!read_chronological(i, f)) continue;
            out.write(reinterpret_cast<const char*>(&f), sizeof(FlightFrame));
        }
        return out.good();
    }

private:
    std::array<FlightFrame, Capacity> ring_{};
    std::atomic<uint64_t> write_count_{0};
};

} // namespace microduck
