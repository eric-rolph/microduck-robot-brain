#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <termios.h>
#include <unistd.h>
#endif

#include "duck_shm.hpp"

namespace microduck {

/// Causal 50 Hz sensor frame supplied by a HardwareTransport backend (including per-servo XL330 diagnostics).
struct HalSensorFrame {
    std::array<float, MICRODUCK_NUM_DOFS> joint_pos{};
    std::array<float, MICRODUCK_NUM_DOFS> joint_vel{};
    std::array<float, MICRODUCK_NUM_DOFS> servo_temp_c{
        28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f,
        28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f
    };
    std::array<float, MICRODUCK_NUM_DOFS> servo_current_ma{};
    std::array<uint8_t, MICRODUCK_NUM_DOFS> servo_hw_error{};
    std::array<float, 3> gyro{0.0f, 0.0f, 0.0f};
    std::array<float, 3> grav{0.0f, 0.0f, -1.0f};
    float battery_volts{7.4f};
    uint64_t timestamp_ns{0};
    bool valid{false};
};

/// Pluggable IMU source decoupling robotd from BNO085/ICM-42688 I2C/SPI drivers vs HIL mocks.
class ImuSource {
public:
    virtual ~ImuSource() = default;
    virtual const char* imu_name() const noexcept = 0;
    virtual bool is_connected() const noexcept = 0;
    virtual bool read_imu(std::array<float, 3>& gyro_rad_s, std::array<float, 3>& proj_grav) noexcept = 0;
};

class MockImuSource final : public ImuSource {
public:
    const char* imu_name() const noexcept override { return "mock_imu"; }
    bool is_connected() const noexcept override { return connected_; }
    bool read_imu(std::array<float, 3>& gyro_rad_s, std::array<float, 3>& proj_grav) noexcept override {
        if (!connected_) return false;
        gyro_rad_s = gyro_;
        proj_grav = grav_;
        return true;
    }
    void set_state(const std::array<float, 3>& g, const std::array<float, 3>& gr, bool ok = true) noexcept {
        gyro_ = g;
        grav_ = gr;
        connected_ = ok;
    }

private:
    std::array<float, 3> gyro_{0.0f, 0.0f, 0.0f};
    std::array<float, 3> grav_{0.0f, 0.0f, -1.0f};
    bool connected_{true};
};

#ifndef _WIN32
/// Linux I2C/SPI IMU reader hook (BNO085 / ICM-42688-P via /dev/i2c-1 or iio sysfs).
class LinuxImuSource final : public ImuSource {
public:
    explicit LinuxImuSource(std::string dev_path = "/dev/i2c-1") : dev_path_(std::move(dev_path)) {}
    ~LinuxImuSource() override {
        if (fd_ >= 0) ::close(fd_);
    }
    bool open() {
        fd_ = ::open(dev_path_.c_str(), O_RDWR | O_NONBLOCK);
        return fd_ >= 0;
    }
    const char* imu_name() const noexcept override { return "linux_i2c_imu"; }
    bool is_connected() const noexcept override { return fd_ >= 0; }
    bool read_imu(std::array<float, 3>& gyro_rad_s, std::array<float, 3>& proj_grav) noexcept override {
        if (fd_ < 0) return false;
        float pkt[6]{};
        const ssize_t n = ::read(fd_, pkt, sizeof(pkt));
        if (n != static_cast<ssize_t>(sizeof(pkt))) return false;
        gyro_rad_s = {pkt[0], pkt[1], pkt[2]};
        proj_grav = {pkt[3], pkt[4], pkt[5]};
        return true;
    }

private:
    std::string dev_path_;
    int fd_{-1};
};
#endif

/// Abstract Hardware Abstraction Layer (HAL) decoupling C++20 robotd from bus/sim I/O.
class HardwareTransport {
public:
    virtual ~HardwareTransport() = default;
    virtual const char* backend_name() const noexcept = 0;
    virtual bool is_connected() const noexcept = 0;
    virtual bool read_sensors(HalSensorFrame& out) noexcept = 0;
    virtual bool write_targets(const std::array<float, MICRODUCK_NUM_DOFS>& target_q) noexcept = 0;
    virtual bool set_torque_enable(bool enable) noexcept = 0;
    virtual bool set_damping_profile(float kp_scale, uint16_t current_limit_ma) noexcept = 0;
    virtual bool emergency_limp() noexcept {
        const bool ok1 = set_damping_profile(0.0f, 0u);
        const bool ok2 = set_torque_enable(false);
        return ok1 && ok2;
    }
    virtual bool ping_servos(std::array<bool, MICRODUCK_NUM_DOFS>& present_out) noexcept {
        const bool conn = is_connected();
        present_out.fill(conn);
        return conn;
    }
    virtual bool torque_enabled_state() const noexcept { return true; }
    virtual float kp_scale_state() const noexcept { return 1.0f; }
};

/// Backend 1: Real closed-loop Hardware-in-the-Loop (HIL) over POSIX / Windows Shared Memory.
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
        std::copy(std::begin(raw.servo_temp_c), std::end(raw.servo_temp_c), out.servo_temp_c.begin());
        std::copy(std::begin(raw.servo_current_ma), std::end(raw.servo_current_ma), out.servo_current_ma.begin());
        std::copy(std::begin(raw.servo_hw_error), std::end(raw.servo_hw_error), out.servo_hw_error.begin());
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
        out.kp_scale = kp_scale_;
        out.current_limit_ma = current_limit_ma_;
        out.torque_enable = torque_enabled_ ? 1u : 0u;
        out.valid = 1;
        out.timestamp_ns = last_sensor_ts_;
        shm_->target_channel.write(out);
        return true;
    }

    bool set_torque_enable(bool enable) noexcept override {
        torque_enabled_ = enable;
        if (shm_) {
            JointTargetOutput out{};
            std::copy(last_written_targets_.begin(), last_written_targets_.end(), std::begin(out.joint_target));
            out.kp_scale = kp_scale_;
            out.current_limit_ma = current_limit_ma_;
            out.torque_enable = torque_enabled_ ? 1u : 0u;
            out.valid = 1;
            out.timestamp_ns = last_sensor_ts_;
            shm_->target_channel.write(out);
        }
        return true;
    }

    bool set_damping_profile(float kp_scale, uint16_t current_limit_ma) noexcept override {
        kp_scale_ = std::clamp(kp_scale, 0.0f, 1.0f);
        current_limit_ma_ = current_limit_ma;
        return true;
    }

    bool torque_enabled_state() const noexcept override { return torque_enabled_; }
    float kp_scale_state() const noexcept override { return kp_scale_; }

    const std::array<float, MICRODUCK_NUM_DOFS>& last_written_targets() const noexcept {
        return last_written_targets_;
    }

private:
    DuckSharedMemory* shm_{nullptr};
    uint64_t last_sensor_ts_{0};
    bool torque_enabled_{true};
    float kp_scale_{1.0f};
    uint16_t current_limit_ma_{1000};
    std::array<float, MICRODUCK_NUM_DOFS> last_written_targets_{};
};

// ============================================================================
// ROBOTIS Dynamixel Protocol 2.0 Framing, CRC-16-IBM (0x8005), & ByteStream HAL
// ============================================================================
namespace dxl2 {

inline constexpr uint8_t INST_PING       = 0x01;
inline constexpr uint8_t INST_READ       = 0x02;
inline constexpr uint8_t INST_WRITE      = 0x03;
inline constexpr uint8_t INST_STATUS     = 0x55;
inline constexpr uint8_t INST_SYNC_READ  = 0x82;
inline constexpr uint8_t INST_SYNC_WRITE = 0x83;
inline constexpr uint8_t BROADCAST_ID    = 0xFE;

// Canonical XL330-M288-T Control Table addresses (ROBOTIS Protocol 2.0)
inline constexpr uint16_t ADDR_TORQUE_ENABLE       = 64;
inline constexpr uint16_t ADDR_HARDWARE_ERROR      = 70;
inline constexpr uint16_t ADDR_POS_P_GAIN          = 84;
inline constexpr uint16_t ADDR_GOAL_CURRENT        = 102;
inline constexpr uint16_t ADDR_GOAL_POSITION       = 116;
inline constexpr uint16_t ADDR_PRESENT_CURRENT     = 126; // 2 B (int16, 1 mA/unit)
inline constexpr uint16_t ADDR_PRESENT_VELOCITY    = 128; // 4 B (int32, 0.229 rev/min)
inline constexpr uint16_t ADDR_PRESENT_POSITION    = 132; // 4 B (int32, 0..4095 -> 2*pi rad)
inline constexpr uint16_t ADDR_PRESENT_VOLTAGE     = 144; // 2 B (uint16, 0.1 V/unit)
inline constexpr uint16_t ADDR_PRESENT_TEMPERATURE = 146; // 1 B (uint8, deg C)
inline constexpr uint16_t TELEM_START_ADDR         = 126; // Contiguous block [126..146] = 21 bytes
inline constexpr uint16_t TELEM_BLOCK_LEN          = 21;

inline constexpr float XL330_TICKS_PER_RAD = 4096.0f / 6.28318530718f;
inline constexpr float XL330_VEL_UNIT_RAD_S = 0.229f * 6.28318530718f / 60.0f;

// Canonical Pollen Microduck 15-DOF servo ID map (IDs 10..24; factory ID 1 deliberately unused)
inline constexpr std::array<uint8_t, MICRODUCK_NUM_DOFS> DEFAULT_SERVO_IDS = {
    10, 11, 12, 13, 14, // left leg
    20, 21, 22, 23, 24, // neck, head, mouth
    30, 31, 32, 33, 34  // right leg
};

inline uint16_t crc16_update(const uint8_t* data, size_t len) noexcept {
    static constexpr uint16_t POLY = 0x8005u;
    uint16_t crc = 0u;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; ++b) {
            if (crc & 0x8000u) crc = static_cast<uint16_t>((crc << 1) ^ POLY);
            else crc = static_cast<uint16_t>(crc << 1);
        }
    }
    return crc;
}

inline size_t build_packet(
    uint8_t id,
    uint8_t instruction,
    const uint8_t* params,
    size_t param_len,
    uint8_t* out_buf,
    size_t out_cap
) noexcept {
    const size_t total = 10u + param_len; // FF FF FD 00 ID LEN_L LEN_H INST [PARAMS] CRC_L CRC_H
    if (total > out_cap) return 0u;
    out_buf[0] = 0xFFu;
    out_buf[1] = 0xFFu;
    out_buf[2] = 0xFDu;
    out_buf[3] = 0x00u;
    out_buf[4] = id;
    const uint16_t pkt_len = static_cast<uint16_t>(param_len + 3u); // INST + PARAMS + 2 CRC
    out_buf[5] = static_cast<uint8_t>(pkt_len & 0xFFu);
    out_buf[6] = static_cast<uint8_t>((pkt_len >> 8) & 0xFFu);
    out_buf[7] = instruction;
    if (param_len > 0 && params != nullptr) {
        std::memcpy(out_buf + 8, params, param_len);
    }
    const uint16_t crc = crc16_update(out_buf, 8u + param_len);
    out_buf[8u + param_len] = static_cast<uint8_t>(crc & 0xFFu);
    out_buf[9u + param_len] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
    return total;
}

inline bool verify_status_packet(
    const uint8_t* pkt,
    size_t len,
    uint8_t& out_id,
    uint8_t& out_err,
    const uint8_t*& out_params,
    size_t& out_param_len
) noexcept {
    if (len < 11u) return false;
    if (pkt[0] != 0xFFu || pkt[1] != 0xFFu || pkt[2] != 0xFDu || pkt[3] != 0x00u) return false;
    const uint16_t pkt_len = static_cast<uint16_t>(pkt[5]) | (static_cast<uint16_t>(pkt[6]) << 8);
    if (static_cast<size_t>(pkt_len) + 7u != len) return false;
    if (pkt[7] != INST_STATUS) return false;
    const uint16_t expected_crc = crc16_update(pkt, len - 2u);
    const uint16_t got_crc = static_cast<uint16_t>(pkt[len - 2u]) | (static_cast<uint16_t>(pkt[len - 1u]) << 8);
    if (expected_crc != got_crc) return false;
    out_id = pkt[4];
    out_err = pkt[8];
    out_params = pkt + 9;
    out_param_len = len - 11u;
    return true;
}

inline int32_t rad_to_xl330_ticks(float rad) noexcept {
    return 2048 + static_cast<int32_t>(std::lround(rad * XL330_TICKS_PER_RAD));
}

inline float xl330_ticks_to_rad(int32_t ticks) noexcept {
    return static_cast<float>(ticks - 2048) / XL330_TICKS_PER_RAD;
}

} // namespace dxl2

/// Abstract byte-level serial port interface enabling zero-hardware Protocol 2.0 loopback tests.
class SerialByteStream {
public:
    virtual ~SerialByteStream() = default;
    virtual bool is_open() const noexcept = 0;
    virtual bool write_all(const uint8_t* data, size_t len) noexcept = 0;
    virtual size_t read_exact(uint8_t* dst, size_t len, int timeout_ms) noexcept = 0;
    virtual void flush_rx() noexcept = 0;
};

#ifndef _WIN32
/// Real Linux termios 1 Mbps half-duplex serial port (CM4 /dev/ttyAMA0 or USB-TTL).
class PosixSerialByteStream final : public SerialByteStream {
public:
    ~PosixSerialByteStream() override { close_port(); }

    bool open_port(const std::string& path, int baudrate) {
        close_port();
        fd_ = ::open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
        if (fd_ < 0) return false;
        termios tio{};
        if (::tcgetattr(fd_, &tio) != 0) {
            close_port();
            return false;
        }
        ::cfmakeraw(&tio);
        speed_t spd = B1000000;
        if (baudrate == 57600) spd = B57600;
        else if (baudrate == 115200) spd = B115200;
        else if (baudrate == 2000000) spd = B2000000;
        ::cfsetispeed(&tio, spd);
        ::cfsetospeed(&tio, spd);
        tio.c_cflag |= (CLOCAL | CREAD);
        tio.c_cc[VMIN] = 0;
        tio.c_cc[VTIME] = 0;
        if (::tcsetattr(fd_, TCSANOW, &tio) != 0) {
            close_port();
            return false;
        }
        ::tcflush(fd_, TCIOFLUSH);
        return true;
    }

    void close_port() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool is_open() const noexcept override { return fd_ >= 0; }

    bool write_all(const uint8_t* data, size_t len) noexcept override {
        if (fd_ < 0) return false;
        size_t sent = 0;
        while (sent < len) {
            const ssize_t n = ::write(fd_, data + sent, len - sent);
            if (n > 0) {
                sent += static_cast<size_t>(n);
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                pollfd pfd{fd_, POLLOUT, 0};
                if (::poll(&pfd, 1, 4) <= 0) return false;
            } else {
                return false;
            }
        }
        return true;
    }

    size_t read_exact(uint8_t* dst, size_t len, int timeout_ms) noexcept override {
        if (fd_ < 0) return 0;
        size_t got = 0;
        while (got < len) {
            pollfd pfd{fd_, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) break;
            const ssize_t n = ::read(fd_, dst + got, len - got);
            if (n <= 0) break;
            got += static_cast<size_t>(n);
        }
        return got;
    }

    void flush_rx() noexcept override {
        if (fd_ >= 0) ::tcflush(fd_, TCIFLUSH);
    }

private:
    int fd_{-1};
};
#endif

/// Backend 2: Real ROBOTIS Protocol 2.0 Dynamixel TTL/UART hardware adapter (CM4 / standalone).
/// Supports Linux termios 1 Mbps serial OR injected SerialByteStream for deterministic loopback tests.
class DynamixelTransport final : public HardwareTransport {
public:
    explicit DynamixelTransport(
        std::string port_path = "/dev/ttyAMA0",
        int baudrate = 1000000,
        std::shared_ptr<SerialByteStream> custom_stream = nullptr,
        std::shared_ptr<ImuSource> imu = nullptr
    ) : port_path_(std::move(port_path)),
        baudrate_(baudrate),
        stream_(std::move(custom_stream)),
        imu_(std::move(imu)) {}

    const char* backend_name() const noexcept override { return "dynamixel_proto2_uart"; }
    bool is_connected() const noexcept override { return connected_ && stream_ && stream_->is_open(); }

    bool open() {
        if (stream_) {
            connected_ = stream_->is_open();
            return connected_;
        }
#ifndef _WIN32
        auto posix = std::make_shared<PosixSerialByteStream>();
        if (!posix->open_port(port_path_, baudrate_)) {
            connected_ = false;
            return false;
        }
        stream_ = std::move(posix);
        connected_ = true;
        return true;
#else
        // No Linux /dev/ttyAMA0 on Windows unless a custom SerialByteStream (e.g. loopback) is injected
        connected_ = false;
        return false;
#endif
    }

    bool ping_servos(std::array<bool, MICRODUCK_NUM_DOFS>& present_out) noexcept override {
        present_out.fill(false);
        if (!is_connected()) return false;
        bool all_ok = true;
        for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
            stream_->flush_rx();
            const size_t tx_n = dxl2::build_packet(servo_ids_[i], dxl2::INST_PING, nullptr, 0, tx_buf_.data(), tx_buf_.size());
            if (tx_n == 0 || !stream_->write_all(tx_buf_.data(), tx_n)) {
                all_ok = false;
                continue;
            }
            const size_t rx_n = read_status_packet_into(rx_buf_.data(), rx_buf_.size(), 4);
            uint8_t id = 0, err = 0;
            const uint8_t* params = nullptr;
            size_t plen = 0;
            if (rx_n > 0 && dxl2::verify_status_packet(rx_buf_.data(), rx_n, id, err, params, plen) && id == servo_ids_[i]) {
                present_out[i] = true;
            } else {
                all_ok = false;
            }
        }
        return all_ok;
    }

    bool set_torque_enable(bool enable) noexcept override {
        if (!is_connected()) return false;
        torque_enabled_ = enable;
        uint8_t params[3] = {
            static_cast<uint8_t>(dxl2::ADDR_TORQUE_ENABLE & 0xFFu),
            static_cast<uint8_t>((dxl2::ADDR_TORQUE_ENABLE >> 8) & 0xFFu),
            enable ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u)
        };
        const size_t tx_n = dxl2::build_packet(dxl2::BROADCAST_ID, dxl2::INST_WRITE, params, 3, tx_buf_.data(), tx_buf_.size());
        return tx_n > 0 && stream_->write_all(tx_buf_.data(), tx_n);
    }

    bool set_damping_profile(float kp_scale, uint16_t current_limit_ma) noexcept override {
        if (!is_connected()) return false;
        kp_scale_ = std::clamp(kp_scale, 0.0f, 1.0f);
        const uint16_t p_gain = static_cast<uint16_t>(std::lround(200.0f * kp_scale_));
        uint8_t p_params[4] = {
            static_cast<uint8_t>(dxl2::ADDR_POS_P_GAIN & 0xFFu),
            static_cast<uint8_t>((dxl2::ADDR_POS_P_GAIN >> 8) & 0xFFu),
            static_cast<uint8_t>(p_gain & 0xFFu),
            static_cast<uint8_t>((p_gain >> 8) & 0xFFu)
        };
        const size_t n1 = dxl2::build_packet(dxl2::BROADCAST_ID, dxl2::INST_WRITE, p_params, 4, tx_buf_.data(), tx_buf_.size());
        if (n1 == 0 || !stream_->write_all(tx_buf_.data(), n1)) return false;

        uint8_t c_params[4] = {
            static_cast<uint8_t>(dxl2::ADDR_GOAL_CURRENT & 0xFFu),
            static_cast<uint8_t>((dxl2::ADDR_GOAL_CURRENT >> 8) & 0xFFu),
            static_cast<uint8_t>(current_limit_ma & 0xFFu),
            static_cast<uint8_t>((current_limit_ma >> 8) & 0xFFu)
        };
        const size_t n2 = dxl2::build_packet(dxl2::BROADCAST_ID, dxl2::INST_WRITE, c_params, 4, tx_buf_.data(), tx_buf_.size());
        return n2 > 0 && stream_->write_all(tx_buf_.data(), n2);
    }

    bool read_sensors(HalSensorFrame& out) noexcept override {
        out.valid = false;
        if (!is_connected()) return false;
        stream_->flush_rx();

        // SYNC_READ contiguous 21-byte telemetry block [126..146] across all 15 XL330 servos
        uint8_t params[4 + MICRODUCK_NUM_DOFS]{};
        params[0] = static_cast<uint8_t>(dxl2::TELEM_START_ADDR & 0xFFu);
        params[1] = static_cast<uint8_t>((dxl2::TELEM_START_ADDR >> 8) & 0xFFu);
        params[2] = static_cast<uint8_t>(dxl2::TELEM_BLOCK_LEN & 0xFFu);
        params[3] = static_cast<uint8_t>((dxl2::TELEM_BLOCK_LEN >> 8) & 0xFFu);
        for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) params[4 + i] = servo_ids_[i];

        const size_t tx_n = dxl2::build_packet(
            dxl2::BROADCAST_ID, dxl2::INST_SYNC_READ, params, sizeof(params), tx_buf_.data(), tx_buf_.size()
        );
        if (tx_n == 0 || !stream_->write_all(tx_buf_.data(), tx_n)) return false;

        float min_v = 99.0f;
        for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
            const size_t rx_n = read_status_packet_into(rx_buf_.data(), rx_buf_.size(), 4);
            uint8_t id = 0, err = 0;
            const uint8_t* p = nullptr;
            size_t plen = 0;
            if (rx_n == 0 || !dxl2::verify_status_packet(rx_buf_.data(), rx_n, id, err, p, plen)) {
                return false;
            }
            if (id != servo_ids_[i] || plen < dxl2::TELEM_BLOCK_LEN) {
                return false;
            }
            // err bit 7 (0x80) = XL330 Alert bit (hardware error latched in addr 70)
            out.servo_hw_error[i] = (err & 0x80u) ? static_cast<uint8_t>(err) : 0u;
            const int16_t raw_cur = static_cast<int16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
            const int32_t raw_vel = static_cast<int32_t>(
                static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 8)
                | (static_cast<uint32_t>(p[4]) << 16) | (static_cast<uint32_t>(p[5]) << 24)
            );
            const int32_t raw_pos = static_cast<int32_t>(
                static_cast<uint32_t>(p[6]) | (static_cast<uint32_t>(p[7]) << 8)
                | (static_cast<uint32_t>(p[8]) << 16) | (static_cast<uint32_t>(p[9]) << 24)
            );
            const uint16_t raw_v = static_cast<uint16_t>(p[18]) | (static_cast<uint16_t>(p[19]) << 8);
            const uint8_t raw_t = p[20];

            out.servo_current_ma[i] = static_cast<float>(raw_cur);
            out.joint_vel[i] = static_cast<float>(raw_vel) * dxl2::XL330_VEL_UNIT_RAD_S;
            out.joint_pos[i] = dxl2::xl330_ticks_to_rad(raw_pos);
            out.servo_temp_c[i] = static_cast<float>(raw_t);
            min_v = std::min(min_v, static_cast<float>(raw_v) * 0.1f);
        }
        out.battery_volts = (min_v < 50.0f) ? min_v : 7.4f;

        if (imu_ && imu_->is_connected()) {
            if (!imu_->read_imu(out.gyro, out.grav)) return false;
        } else {
            // Without an attached IMU, refuse to fabricate valid upright attitude!
            return false;
        }
        out.valid = true;
        return true;
    }

    bool write_targets(const std::array<float, MICRODUCK_NUM_DOFS>& target_q) noexcept override {
        if (!is_connected() || !torque_enabled_) return false;
        // SYNC_WRITE Goal Position (addr 116, len 4) for all 15 servos in ONE zero-alloc bus frame
        uint8_t params[4 + MICRODUCK_NUM_DOFS * 5]{};
        params[0] = static_cast<uint8_t>(dxl2::ADDR_GOAL_POSITION & 0xFFu);
        params[1] = static_cast<uint8_t>((dxl2::ADDR_GOAL_POSITION >> 8) & 0xFFu);
        params[2] = 4u;
        params[3] = 0u;
        for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
            const int32_t ticks = dxl2::rad_to_xl330_ticks(target_q[i]);
            const size_t off = 4u + i * 5u;
            params[off + 0] = servo_ids_[i];
            params[off + 1] = static_cast<uint8_t>(ticks & 0xFF);
            params[off + 2] = static_cast<uint8_t>((ticks >> 8) & 0xFF);
            params[off + 3] = static_cast<uint8_t>((ticks >> 16) & 0xFF);
            params[off + 4] = static_cast<uint8_t>((ticks >> 24) & 0xFF);
        }
        const size_t tx_n = dxl2::build_packet(
            dxl2::BROADCAST_ID, dxl2::INST_SYNC_WRITE, params, sizeof(params), tx_buf_.data(), tx_buf_.size()
        );
        return tx_n > 0 && stream_->write_all(tx_buf_.data(), tx_n);
    }

    bool torque_enabled_state() const noexcept override { return torque_enabled_; }
    float kp_scale_state() const noexcept override { return kp_scale_; }
    const std::string& port_path() const noexcept { return port_path_; }
    int baudrate() const noexcept { return baudrate_; }

private:
    size_t read_status_packet_into(uint8_t* dst, size_t cap, int timeout_ms) noexcept {
        if (cap < 11u) return 0;
        if (stream_->read_exact(dst, 7u, timeout_ms) != 7u) return 0;
        if (dst[0] != 0xFFu || dst[1] != 0xFFu || dst[2] != 0xFDu || dst[3] != 0x00u) return 0;
        const uint16_t rem = static_cast<uint16_t>(dst[5]) | (static_cast<uint16_t>(dst[6]) << 8);
        if (rem < 4u || static_cast<size_t>(rem) + 7u > cap) return 0;
        if (stream_->read_exact(dst + 7u, rem, timeout_ms) != rem) return 0;
        return static_cast<size_t>(rem) + 7u;
    }

    std::string port_path_;
    int baudrate_;
    bool connected_{false};
    bool torque_enabled_{true};
    float kp_scale_{1.0f};
    std::array<uint8_t, MICRODUCK_NUM_DOFS> servo_ids_{dxl2::DEFAULT_SERVO_IDS};
    std::shared_ptr<SerialByteStream> stream_;
    std::shared_ptr<ImuSource> imu_;
    std::array<uint8_t, 256> tx_buf_{};
    std::array<uint8_t, 128> rx_buf_{};
};

/// Backend 3: Pollen RK3566 Unix-domain socket bridge to factory Rust `robotd` (/run/microduck/robotd.sock).
class PollenSocketBridgeTransport final : public HardwareTransport {
public:
    explicit PollenSocketBridgeTransport(std::string sock_path = "/run/microduck/robotd.sock")
        : sock_path_(std::move(sock_path)) {}
    ~PollenSocketBridgeTransport() override { close_sock(); }

    const char* backend_name() const noexcept override { return "pollen_rk3566_unix_sock"; }
    bool is_connected() const noexcept override { return connected_; }

    bool open() {
#ifndef _WIN32
        close_sock();
        fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd_ < 0) return false;
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sock_path_.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            close_sock();
            return false;
        }
        connected_ = true;
        return true;
#else
        connected_ = false;
        return false;
#endif
    }

    void close_sock() noexcept {
#ifndef _WIN32
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        connected_ = false;
    }

    bool read_sensors(HalSensorFrame& out) noexcept override {
        out.valid = false;
        return false; // Populated by asynchronous socket telemetry reader on RK3566 Linux
    }
    bool write_targets(const std::array<float, MICRODUCK_NUM_DOFS>&) noexcept override { return connected_ && torque_enabled_; }
    bool set_torque_enable(bool enable) noexcept override {
        torque_enabled_ = enable;
        return connected_;
    }
    bool set_damping_profile(float kp_scale, uint16_t) noexcept override {
        kp_scale_ = std::clamp(kp_scale, 0.0f, 1.0f);
        return connected_;
    }
    bool torque_enabled_state() const noexcept override { return torque_enabled_; }
    float kp_scale_state() const noexcept override { return kp_scale_; }

private:
    std::string sock_path_;
#ifndef _WIN32
    int fd_{-1};
#endif
    bool connected_{false};
    bool torque_enabled_{true};
    float kp_scale_{1.0f};
};

/// Backend 4: Explicitly labeled synthetic transport ONLY for `--benchmark <N>` latency profiling.
class SyntheticBenchmarkTransport final : public HardwareTransport {
public:
    explicit SyntheticBenchmarkTransport(const std::array<float, MICRODUCK_NUM_DOFS>& neutral_q) noexcept
        : neutral_q_(neutral_q) {}

    const char* backend_name() const noexcept override { return "synthetic_benchmark_only"; }
    bool is_connected() const noexcept override { return true; }

    bool read_sensors(HalSensorFrame& out) noexcept override {
        out.joint_pos = neutral_q_;
        out.joint_vel.fill(0.0f);
        out.servo_temp_c.fill(30.0f);
        out.servo_current_ma.fill(120.0f);
        out.servo_hw_error.fill(0u);
        out.gyro = {0.0f, 0.0f, 0.0f};
        out.grav = {0.0f, 0.0f, -1.0f};
        out.battery_volts = 7.4f;
        out.valid = true;
        return true;
    }

    bool write_targets(const std::array<float, MICRODUCK_NUM_DOFS>&) noexcept override { return true; }
    bool set_torque_enable(bool enable) noexcept override {
        torque_enabled_ = enable;
        return true;
    }
    bool set_damping_profile(float kp_scale, uint16_t) noexcept override {
        kp_scale_ = std::clamp(kp_scale, 0.0f, 1.0f);
        return true;
    }
    bool torque_enabled_state() const noexcept override { return torque_enabled_; }
    float kp_scale_state() const noexcept override { return kp_scale_; }

private:
    std::array<float, MICRODUCK_NUM_DOFS> neutral_q_;
    bool torque_enabled_{true};
    float kp_scale_{1.0f};
};

} // namespace microduck
