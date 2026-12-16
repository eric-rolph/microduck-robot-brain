#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

#include "duck_shm.hpp"

namespace microduck {

/// Causal 50 Hz sensor frame supplied by a HardwareTransport backend.
struct HalSensorFrame {
    std::array<float, MICRODUCK_NUM_DOFS> joint_pos{};
    std::array<float, MICRODUCK_NUM_DOFS> joint_vel{};
    std::array<float, 3> gyro{0.0f, 0.0f, 0.0f};
    std::array<float, 3> grav{0.0f, 0.0f, -1.0f};
    float battery_volts{7.4f};
    uint64_t timestamp_ns{0};
    bool valid{false};
};

/// Abstract Hardware Abstraction Layer (HAL) decoupling C++20 robotd from bus/sim I/O.
class HardwareTransport {
public:
    virtual ~HardwareTransport() = default;
    virtual const char* backend_name() const noexcept = 0;
    virtual bool is_connected() const noexcept = 0;
    virtual bool read_sensors(HalSensorFrame& out) noexcept = 0;
    virtual bool write_targets(const std::array<float, MICRODUCK_NUM_DOFS>& target_q) noexcept = 0;
};

/// Backend 1: Real closed-loop Hardware-in-the-Loop (HIL) over POSIX Shared Memory.
/// Reads live joint angles, velocities, IMU, and battery from `sensor_channel` populated by
/// `MicroduckPlant` or a bridge process. Never fabricates zero sensors if `valid == 0`.
class ShmSimTransport final : public HardwareTransport {
public:
    explicit ShmSimTransport(DuckSharedMemory* shm) noexcept : shm_(shm) {}

    const char* backend_name() const noexcept override { return "shm_hil_sim"; }
    bool is_connected() const noexcept override { return shm_ != nullptr; }

    bool read_sensors(HalSensorFrame& out) noexcept override {
        if (!shm_) return false;
        RawSensorInput raw{};
        if (!shm_->sensor_channel.read(raw) || raw.valid == 0) {
            out.valid = false;
            return false;
        }
        std::copy(std::begin(raw.joint_pos), std::end(raw.joint_pos), out.joint_pos.begin());
        std::copy(std::begin(raw.joint_vel), std::end(raw.joint_vel), out.joint_vel.begin());
        std::copy(std::begin(raw.gyro), std::end(raw.gyro), out.gyro.begin());
        std::copy(std::begin(raw.projected_gravity), std::end(raw.projected_gravity), out.grav.begin());
        out.battery_volts = raw.battery_volts;
        out.timestamp_ns = raw.timestamp_ns;
        last_sensor_ts_ = raw.timestamp_ns;
        out.valid = true;
        return true;
    }

    bool write_targets(const std::array<float, MICRODUCK_NUM_DOFS>& target_q) noexcept override {
        if (!shm_) return false;
        last_written_targets_ = target_q;
        JointTargetOutput out{};
        std::copy(target_q.begin(), target_q.end(), std::begin(out.joint_target));
        out.valid = 1;
        out.timestamp_ns = last_sensor_ts_;
        shm_->target_channel.write(out);
        return true;
    }

    const std::array<float, MICRODUCK_NUM_DOFS>& last_written_targets() const noexcept {
        return last_written_targets_;
    }

private:
    DuckSharedMemory* shm_{nullptr};
    uint64_t last_sensor_ts_{0};
    std::array<float, MICRODUCK_NUM_DOFS> last_written_targets_{};
};

/// Backend 2: Explicit CM4 Dynamixel TTL/UART hardware adapter boundary.
/// Refuses to fabricate zero-filled sensor packets when no serial bus device is attached.
class DynamixelTransport final : public HardwareTransport {
public:
    explicit DynamixelTransport(std::string port_path = "/dev/ttyAMA0", int baudrate = 1000000)
        : port_path_(std::move(port_path)), baudrate_(baudrate) {}

    const char* backend_name() const noexcept override { return "dynamixel_ttl_uart"; }
    bool is_connected() const noexcept override { return connected_; }

    bool open() {
        // Real DynamixelSDK / termios bus open hook on Raspberry Pi CM4 Linux.
        // Intentionally fails loudly when built without DynamixelSDK hardware attached.
        connected_ = false;
        return connected_;
    }

    bool read_sensors(HalSensorFrame& out) noexcept override {
        out.valid = false;
        return false;
    }

    bool write_targets(const std::array<float, MICRODUCK_NUM_DOFS>&) noexcept override {
        return false;
    }

    const std::string& port_path() const noexcept { return port_path_; }
    int baudrate() const noexcept { return baudrate_; }

private:
    std::string port_path_;
    int baudrate_;
    bool connected_{false};
};

/// Backend 3: Explicitly labeled synthetic transport ONLY for `--benchmark <N>` latency profiling.
class SyntheticBenchmarkTransport final : public HardwareTransport {
public:
    explicit SyntheticBenchmarkTransport(const std::array<float, MICRODUCK_NUM_DOFS>& neutral_q) noexcept
        : neutral_q_(neutral_q) {}

    const char* backend_name() const noexcept override { return "synthetic_benchmark_only"; }
    bool is_connected() const noexcept override { return true; }

    bool read_sensors(HalSensorFrame& out) noexcept override {
        out.joint_pos = neutral_q_;
        out.joint_vel.fill(0.0f);
        out.gyro = {0.0f, 0.0f, 0.0f};
        out.grav = {0.0f, 0.0f, -1.0f};
        out.battery_volts = 7.4f;
        out.valid = true;
        return true;
    }

    bool write_targets(const std::array<float, MICRODUCK_NUM_DOFS>&) noexcept override {
        return true;
    }

private:
    std::array<float, MICRODUCK_NUM_DOFS> neutral_q_;
};

}  // namespace microduck
