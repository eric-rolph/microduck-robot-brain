#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "hardware_transport.hpp"
#include "mini_json.hpp"

#ifdef MICRODUCK_WITH_ONNXRUNTIME
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <onnxruntime_cxx_api.h>
#endif

namespace microduck {

// Canonical Pollen Dec 2026 mouth-v1 15-DOF neutral standing joint angles (rad)
inline constexpr std::array<float, 15> MOUTH_V1_DEFAULT_QPOS = {
    0.000f, -0.087f, -0.458f, -0.005f, 0.453f,
    0.349f,  0.349f,  0.000f,  0.000f, 0.000f,
    0.000f,  0.087f,  0.458f,  0.005f, -0.453f,
};

// Canonical XL330 physical joint hard stops from robot_allcollisions.xml with 0.02 rad inward safety margin
inline constexpr std::array<float, 15> MOUTH_V1_Q_MIN = {
    -0.4163f, -0.3640f, -1.5508f, -1.5508f, -1.5508f,
    -1.5508f, -1.5508f, -2.9471f, -0.4163f, -0.0673f,
    -0.5036f, -0.3640f, -1.5508f, -1.5508f, -1.5508f,
};

inline constexpr std::array<float, 15> MOUTH_V1_Q_MAX = {
     0.5036f,  0.3640f,  1.5508f,  1.5508f,  1.5508f,
     1.0272f,  1.5508f,  2.9471f,  0.4163f,  0.5036f,
     0.4163f,  0.3640f,  1.5508f,  1.5508f,  1.5508f,
};

inline constexpr float MIN_SAFE_SLEW_RAD = 0.05f;
inline constexpr float MAX_SAFE_SLEW_RAD = 0.55f;

inline std::string get_env_safe(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        std::string val(buf);
        std::free(buf);
        return val;
    }
    return {};
#else
    const char* v = std::getenv(name);
    return (v && v[0] != '\0') ? std::string(v) : std::string{};
#endif
}

// Rotate world-down [0, 0, -1] into body frame using unit quaternion [w, x, y, z].
// Matches MuJoCo `mju_quat2Mat(R, quat)` -> `R.T @ [0, 0, -1]` bit-for-bit.
inline void project_gravity_from_quat_wxyz(const float q[4], float out_grav[3]) noexcept {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    out_grav[0] = -2.0f * (x * z - w * y);
    out_grav[1] = -2.0f * (y * z + w * x);
    out_grav[2] = -(1.0f - 2.0f * (x * x + y * y));
}

// Compute tilt angle in degrees from body-frame projected gravity.
// Normalizes ||grav|| and fails safe (180 deg -> immediate arrest) on NaN/Inf/near-zero input.
inline float compute_tilt_deg_from_grav(const float grav[3]) noexcept {
    if (!std::isfinite(grav[0]) || !std::isfinite(grav[1]) || !std::isfinite(grav[2])) {
        return 180.0f;
    }
    const float norm = std::sqrt(grav[0] * grav[0] + grav[1] * grav[1] + grav[2] * grav[2]);
    if (!std::isfinite(norm) || norm < 1e-4f) {
        return 180.0f;
    }
    const float gz_unit = std::clamp(-grav[2] / norm, -1.0f, 1.0f);
    return std::acos(gz_unit) * 57.2957795f;
}

// Pure-C++20 zero-dependency SHA-256 (returns lowercase 16-hex-char prefix matching Python hashlib.sha256).
inline std::string sha256_file_hex16(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return {};
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4 * i]) << 24) |
                   (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(blk[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    uint8_t buf[64]{};
    size_t fill = 0;
    uint64_t total_bytes = 0;
    char chunk[4096];
    while (in.good()) {
        in.read(chunk, sizeof(chunk));
        const std::streamsize got = in.gcount();
        if (got <= 0) break;
        total_bytes += static_cast<uint64_t>(got);
        size_t pos = 0;
        while (pos < static_cast<size_t>(got)) {
            const size_t take = std::min(static_cast<size_t>(got) - pos, 64 - fill);
            std::memcpy(buf + fill, chunk + pos, take);
            fill += take;
            pos += take;
            if (fill == 64) {
                compress(buf);
                fill = 0;
            }
        }
    }
    buf[fill++] = 0x80u;
    if (fill > 56) {
        std::memset(buf + fill, 0, 64 - fill);
        compress(buf);
        fill = 0;
    }
    std::memset(buf + fill, 0, 56 - fill);
    const uint64_t total_bits = total_bytes * 8ull;
    for (int i = 0; i < 8; ++i) {
        buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
    }
    compress(buf);
    static constexpr char HEX[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 0; i < 2; ++i) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte = static_cast<uint8_t>((h[i] >> (24 - 8 * b)) & 0xffu);
            out[static_cast<size_t>(i * 8 + b * 2)] = HEX[(byte >> 4) & 0xfu];
            out[static_cast<size_t>(i * 8 + b * 2 + 1)] = HEX[byte & 0xfu];
        }
    }
    return out;
}

struct HardwareCalibrationData {
    float imu_roll_bias_rad{0.0f};
    float imu_pitch_bias_rad{0.0f};
    std::array<float, 3> imu_gyro_bias_rad_s{0.0f, 0.0f, 0.0f};
    std::array<float, 15> joint_zero_offsets_rad{};
    float brownout_cutoff_v{6.5f};

    bool load_from_json_string(const std::string& text, const std::string& label = "<memory>") {
        json::Value root;
        std::string err;
        if (!json::parse(text, root, err) || !root.is_object()) {
            std::cerr << "[robotd] ERROR: calibration JSON '" << label << "' parse failed: " << err << "\n";
            *this = HardwareCalibrationData{};
            return false;
        }
        const auto* roll_v = root.get("imu_roll_bias_rad");
        const auto* pitch_v = root.get("imu_pitch_bias_rad");
        const auto* brown_v = root.get("brownout_cutoff_v");
        const auto* zoff_v = root.get("joint_zero_offsets_rad");
        if (!roll_v || !roll_v->is_number() || !pitch_v || !pitch_v->is_number()
            || !brown_v || !brown_v->is_number() || !zoff_v || !zoff_v->is_array()) {
            std::cerr << "[robotd] ERROR: calibration '" << label
                      << "' missing required typed keys (imu_roll_bias_rad, imu_pitch_bias_rad, brownout_cutoff_v, joint_zero_offsets_rad).\n";
            *this = HardwareCalibrationData{};
            return false;
        }
        imu_roll_bias_rad = roll_v->as_float();
        imu_pitch_bias_rad = pitch_v->as_float();
        brownout_cutoff_v = brown_v->as_float();

        std::vector<float> zvec;
        if (!zoff_v->extract_float_array(zvec) || zvec.size() != joint_zero_offsets_rad.size()) {
            std::cerr << "[robotd] ERROR: calibration '" << label << "' invalid joint_zero_offsets_rad (must be 15 finite floats).\n";
            *this = HardwareCalibrationData{};
            return false;
        }
        for (size_t i = 0; i < joint_zero_offsets_rad.size(); ++i) joint_zero_offsets_rad[i] = zvec[i];

        if (const auto* gbias_v = root.get("imu_gyro_bias_rad_s")) {
            std::vector<float> gvec;
            if (!gbias_v->extract_float_array(gvec) || gvec.size() != 3) {
                std::cerr << "[robotd] ERROR: calibration '" << label << "' invalid imu_gyro_bias_rad_s.\n";
                *this = HardwareCalibrationData{};
                return false;
            }
            for (size_t i = 0; i < 3; ++i) imu_gyro_bias_rad_s[i] = gvec[i];
        } else {
            imu_gyro_bias_rad_s.fill(0.0f);
        }

        // Strict hardware bounds & finiteness check (matches hardware_calibration.py +/-8 deg IMU, +/-15 deg joint)
        constexpr float MAX_IMU_BIAS_RAD = 0.13963f;  // 8.0 deg
        constexpr float MAX_JOINT_OFF_RAD = 0.2618f;  // 15.0 deg
        constexpr float MAX_GYRO_BIAS_RAD_S = 1.0f;
        bool valid = std::isfinite(imu_roll_bias_rad) && std::isfinite(imu_pitch_bias_rad)
            && std::isfinite(brownout_cutoff_v)
            && std::fabs(imu_roll_bias_rad) <= MAX_IMU_BIAS_RAD
            && std::fabs(imu_pitch_bias_rad) <= MAX_IMU_BIAS_RAD
            && brownout_cutoff_v >= 5.5f && brownout_cutoff_v <= 8.2f;
        for (float gb : imu_gyro_bias_rad_s) {
            if (!std::isfinite(gb) || std::fabs(gb) > MAX_GYRO_BIAS_RAD_S) valid = false;
        }
        for (float jo : joint_zero_offsets_rad) {
            if (!std::isfinite(jo) || std::fabs(jo) > MAX_JOINT_OFF_RAD) valid = false;
        }
        if (!valid) {
            std::cerr << "[robotd] ERROR: calibration '" << label << "' out-of-bounds or non-finite values; rejecting.\n";
            *this = HardwareCalibrationData{};
            return false;
        }
        return true;
    }

    bool load_from_json(const std::string& path) {
        std::ifstream in(path);
        if (!in.is_open()) return false;
        std::ostringstream ss;
        ss << in.rdbuf();
        return load_from_json_string(ss.str(), path);
    }

    void apply_gyro_bias(float gyro[3]) const noexcept {
        gyro[0] -= imu_gyro_bias_rad_s[0];
        gyro[1] -= imu_gyro_bias_rad_s[1];
        gyro[2] -= imu_gyro_bias_rad_s[2];
    }

    void apply_imu_bias(float grav[3]) const noexcept {
        const float cr = std::cos(-imu_roll_bias_rad);
        const float sr = std::sin(-imu_roll_bias_rad);
        const float cp = std::cos(-imu_pitch_bias_rad);
        const float sp = std::sin(-imu_pitch_bias_rad);

        const float y1 = cr * grav[1] - sr * grav[2];
        const float z1 = sr * grav[1] + cr * grav[2];
        const float x2 = cp * grav[0] + sp * z1;
        const float z2 = -sp * grav[0] + cp * z1;
        grav[0] = x2;
        grav[1] = y1;
        grav[2] = z2;
    }
};

// Assemble canonical 65-D Pollen Dec 2026 velocity_mouth_v1 observation vector.
inline void assemble_velocity_obs_65(
    const float gyro[3],
    const float grav[3],
    const float qpos_raw[15],
    const float qvel[15],
    const float last_action[15],
    const float cmd_vel[3],
    const HardwareCalibrationData& calib,
    float out_obs[65],
    float mouth_cmd = 0.0f
) noexcept {
    std::fill(out_obs, out_obs + 65, 0.0f);
    for (int j = 0; j < 3; ++j) {
        out_obs[j] = gyro[j];
        out_obs[3 + j] = grav[j];
    }
    for (int j = 0; j < 15; ++j) {
        out_obs[6 + j] = (qpos_raw[j] - calib.joint_zero_offsets_rad[j]) - MOUTH_V1_DEFAULT_QPOS[j];
        out_obs[21 + j] = qvel[j];
        out_obs[36 + j] = last_action[j];
    }
    out_obs[51] = cmd_vel[0];
    out_obs[52] = cmd_vel[1];
    out_obs[53] = cmd_vel[2];
    out_obs[64] = mouth_cmd;
}

// Zero-allocation 5-tick proprioception ring buffer for Universal DuckMotion v7 (330-D -> 15-D).
struct ProprioHistory5 {
    static constexpr size_t HISTORY_LEN = 5;
    static constexpr size_t PROPRIO_DIM = 51;
    static constexpr size_t CMD_DIM = 75;
    static constexpr size_t OBS_DIM = HISTORY_LEN * PROPRIO_DIM + CMD_DIM; // 330

    std::array<float, HISTORY_LEN * PROPRIO_DIM> buf{};
    bool primed{false};

    void reset() noexcept {
        buf.fill(0.0f);
        primed = false;
    }

    void push_tick(
        const float gyro[3],
        const float grav[3],
        const float qpos_raw[15],
        const float qvel[15],
        const float last_action[15],
        const HardwareCalibrationData& calib
    ) noexcept {
        std::array<float, PROPRIO_DIM> tick{};
        for (int j = 0; j < 3; ++j) {
            tick[static_cast<size_t>(j)] = gyro[j];
            tick[static_cast<size_t>(3 + j)] = grav[j];
        }
        for (int j = 0; j < 15; ++j) {
            tick[static_cast<size_t>(6 + j)] = (qpos_raw[j] - calib.joint_zero_offsets_rad[j]) - MOUTH_V1_DEFAULT_QPOS[j];
            tick[static_cast<size_t>(21 + j)] = qvel[j];
            tick[static_cast<size_t>(36 + j)] = last_action[j];
        }
        if (!primed) {
            for (size_t s = 0; s < HISTORY_LEN; ++s) {
                std::copy(tick.begin(), tick.end(), buf.begin() + s * PROPRIO_DIM);
            }
            primed = true;
        } else {
            std::copy(buf.begin() + PROPRIO_DIM, buf.end(), buf.begin());
            std::copy(tick.begin(), tick.end(), buf.begin() + (HISTORY_LEN - 1) * PROPRIO_DIM);
        }
    }

    void pack_obs_330(const float cmd_75[CMD_DIM], float out_obs[OBS_DIM]) const noexcept {
        std::copy(buf.begin(), buf.end(), out_obs);
        std::copy(cmd_75, cmd_75 + CMD_DIM, out_obs + HISTORY_LEN * PROPRIO_DIM);
    }
};

// Compute hard-joint-limit-clamped, calibrated, slew-limited 15-DOF XL330 servo targets from raw ONNX actions.
// Enforces MOUTH_V1_Q_MIN..MOUTH_V1_Q_MAX BEFORE and AFTER applying joint_zero_offsets_rad so no OOD action
// can ever drive an XL330 into a 3D-printed mechanical hard stop.
inline void compute_calibrated_targets_15(
    const float raw_action[15],
    const float prev_target[15],
    const HardwareCalibrationData& calib,
    float action_scale,
    float max_slew_rad,
    float out_target[15],
    bool* out_limit_clipped = nullptr,
    bool enforce_hard_limits = true
) noexcept {
    bool clipped = false;
    for (int j = 0; j < 15; ++j) {
        const float act_j = std::isfinite(raw_action[j]) ? raw_action[j] : 0.0f;
        float desired_phys = MOUTH_V1_DEFAULT_QPOS[j] + action_scale * act_j;
        if (enforce_hard_limits) {
            const float c1 = std::clamp(desired_phys, MOUTH_V1_Q_MIN[j], MOUTH_V1_Q_MAX[j]);
            if (c1 != desired_phys) clipped = true;
            desired_phys = c1;
        }
        float desired = desired_phys + calib.joint_zero_offsets_rad[j];
        if (enforce_hard_limits) {
            const float c2 = std::clamp(desired, MOUTH_V1_Q_MIN[j], MOUTH_V1_Q_MAX[j]);
            if (c2 != desired) clipped = true;
            desired = c2;
        }
        float out_j = desired;
        if (max_slew_rad > 0.0f) {
            const float prev_j = std::isfinite(prev_target[j]) ? prev_target[j] : MOUTH_V1_DEFAULT_QPOS[j];
            const float delta = std::clamp(desired - prev_j, -max_slew_rad, max_slew_rad);
            out_j = prev_j + delta;
        }
        if (enforce_hard_limits) {
            const float c3 = std::clamp(out_j, MOUTH_V1_Q_MIN[j], MOUTH_V1_Q_MAX[j]);
            if (c3 != out_j) clipped = true;
            out_j = c3;
        }
        out_target[j] = out_j;
    }
    if (out_limit_clipped != nullptr) {
        *out_limit_clipped = clipped;
    }
}

/// Hardware Day-1 bench pre-flight sanity verifier (`robotd --preflight`).
/// Always disables torque first; returns true ONLY when all 15 servos, battery, thermals,
/// encoder zero offsets, and IMU gravity norm/tilt pass strict safety thresholds.
struct PreflightReport {
    bool passed{false};
    bool torque_disabled{false};
    bool transport_connected{false};
    int servos_present{0};
    bool sensor_valid{false};
    float battery_volts{0.0f};
    float max_temp_c{0.0f};
    int hw_error_count{0};
    float max_zero_offset_err_deg{0.0f};
    float grav_norm{0.0f};
    float tilt_deg{180.0f};
    std::string failure_reason;
};

inline PreflightReport run_preflight_check(
    HardwareTransport& transport,
    const HardwareCalibrationData& calib
) {
    PreflightReport rep{};
    rep.transport_connected = transport.is_connected();
    if (!rep.transport_connected) {
        rep.failure_reason = "transport_disconnected";
        return rep;
    }
    rep.torque_disabled = transport.set_torque_enable(false);
    if (!rep.torque_disabled) {
        rep.failure_reason = "failed_to_disable_torque";
        return rep;
    }
    std::array<bool, MICRODUCK_NUM_DOFS> present{};
    const bool all_ping = transport.ping_servos(present);
    for (bool ok : present) {
        if (ok) ++rep.servos_present;
    }
    if (!all_ping || rep.servos_present != MICRODUCK_NUM_DOFS) {
        rep.failure_reason = "missing_servos(" + std::to_string(rep.servos_present) + "/15)";
        return rep;
    }
    HalSensorFrame sf{};
    rep.sensor_valid = transport.read_sensors(sf) && sf.valid;
    if (!rep.sensor_valid) {
        rep.failure_reason = "sensor_read_failed";
        return rep;
    }
    rep.battery_volts = sf.battery_volts;
    if (!std::isfinite(sf.battery_volts) || sf.battery_volts < 7.0f) {
        rep.failure_reason = "low_battery_volts";
        return rep;
    }
    float max_t = 0.0f;
    int hw_errs = 0;
    float max_off_deg = 0.0f;
    for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
        if (!std::isfinite(sf.joint_pos[static_cast<size_t>(j)]) || !std::isfinite(sf.servo_temp_c[static_cast<size_t>(j)])) {
            rep.failure_reason = "non_finite_servo_telemetry";
            return rep;
        }
        max_t = std::max(max_t, sf.servo_temp_c[static_cast<size_t>(j)]);
        if (sf.servo_hw_error[static_cast<size_t>(j)] != 0u) ++hw_errs;
        const float expected_q = MOUTH_V1_DEFAULT_QPOS[static_cast<size_t>(j)] + calib.joint_zero_offsets_rad[static_cast<size_t>(j)];
        const float err_deg = std::fabs(sf.joint_pos[static_cast<size_t>(j)] - expected_q) * 57.2957795f;
        max_off_deg = std::max(max_off_deg, err_deg);
    }
    rep.max_temp_c = max_t;
    rep.hw_error_count = hw_errs;
    rep.max_zero_offset_err_deg = max_off_deg;
    if (max_t >= 50.0f) {
        rep.failure_reason = "high_servo_temperature";
        return rep;
    }
    if (hw_errs > 0) {
        rep.failure_reason = "servo_hw_error_flags_nonzero";
        return rep;
    }
    if (max_off_deg > 15.0f) {
        rep.failure_reason = "encoder_zero_offset_mismatch";
        return rep;
    }
    float grav[3] = {sf.grav[0], sf.grav[1], sf.grav[2]};
    rep.grav_norm = std::sqrt(grav[0] * grav[0] + grav[1] * grav[1] + grav[2] * grav[2]);
    if (!std::isfinite(rep.grav_norm) || rep.grav_norm < 0.92f || rep.grav_norm > 1.08f) {
        rep.failure_reason = "imu_gravity_norm_out_of_range";
        return rep;
    }
    calib.apply_imu_bias(grav);
    rep.tilt_deg = compute_tilt_deg_from_grav(grav);
    if (!std::isfinite(rep.tilt_deg) || rep.tilt_deg >= 5.0f) {
        rep.failure_reason = "robot_not_level_for_preflight";
        return rep;
    }
    rep.passed = true;
    return rep;
}

/// C++20 Temporal Action Ensembler matching Python `TemporalActionEnsembler` (exponential weighting over overlapping chunks).
class TemporalActionEnsemblerCpp {
public:
    TemporalActionEnsemblerCpp(size_t chunk_len = 8, size_t act_dim = 15, float k_decay = 0.08f)
        : chunk_len_(std::max<size_t>(1, chunk_len)),
          act_dim_(std::max<size_t>(1, act_dim)),
          k_decay_(k_decay) {
        reset();
    }

    void reset() {
        history_.clear();
    }

    void push_chunk(const float* chunk_flat, size_t n_elems) {
        if (n_elems < chunk_len_ * act_dim_) return;
        std::vector<float> c(chunk_flat, chunk_flat + chunk_len_ * act_dim_);
        history_.push_back(std::move(c));
        if (history_.size() > chunk_len_) {
            history_.erase(history_.begin());
        }
    }

    bool compute_action(float* out_act, size_t n_act) const noexcept {
        if (history_.empty() || n_act < act_dim_) return false;
        std::fill(out_act, out_act + act_dim_, 0.0f);
        float w_sum = 0.0f;
        const size_t n_hist = history_.size();
        for (size_t i = 0; i < n_hist; ++i) {
            const size_t age = (n_hist - 1u) - i; // newest chunk has age 0 -> index 0
            if (age >= chunk_len_) continue;
            const float w = std::exp(-k_decay_ * static_cast<float>(age));
            const float* row = history_[i].data() + age * act_dim_;
            for (size_t j = 0; j < act_dim_; ++j) {
                out_act[j] += w * row[j];
            }
            w_sum += w;
        }
        if (w_sum <= 1e-8f) return false;
        for (size_t j = 0; j < act_dim_; ++j) {
            out_act[j] /= w_sum;
        }
        return true;
    }

private:
    size_t chunk_len_{8};
    size_t act_dim_{15};
    float k_decay_{0.08f};
    std::vector<std::vector<float>> history_;
};

// Zero-allocation-per-step C++20 ONNX Runtime runner for Core-3 SCHED_FIFO motor control.
class OnnxPolicyRunner {
public:
    OnnxPolicyRunner() = default;

    static bool init_ort_runtime(const std::string& explicit_lib_path = "") {
#if defined(MICRODUCK_WITH_ONNXRUNTIME) && defined(ORT_API_MANUAL_INIT)
        static bool s_ort_ready = false;
        if (s_ort_ready) return true;

        std::vector<std::string> candidates;
        if (!explicit_lib_path.empty()) {
            candidates.push_back(explicit_lib_path);
        } else {
            const std::string env_p = get_env_safe("MICRODUCK_ORT_LIB");
            if (!env_p.empty()) {
                candidates.push_back(env_p);
            }
        }
        const size_t n_explicit = candidates.size();

        auto resolve_api = [](const OrtApiBase* base, const std::string& cand, std::string& out_err) -> const OrtApi* {
            std::vector<uint32_t> compat_versions;
            compat_versions.push_back(ORT_API_VERSION);
            for (uint32_t v : {20u, 19u, 18u, 17u}) {
                if (v <= ORT_API_VERSION && v != ORT_API_VERSION) compat_versions.push_back(v);
            }
            for (uint32_t v : compat_versions) {
                if (const OrtApi* api = base->GetApi(v)) return api;
            }
            const char* ver_str = (base->GetVersionString != nullptr) ? base->GetVersionString() : nullptr;
            uint32_t hint_minor = 0;
            if (ver_str != nullptr) {
                const char* dot = std::strchr(ver_str, '.');
                if (dot != nullptr && std::isdigit(static_cast<unsigned char>(dot[1]))) {
                    hint_minor = static_cast<uint32_t>(std::strtoul(dot + 1, nullptr, 10));
                }
            }
            if (hint_minor > ORT_API_VERSION && hint_minor <= 64u) {
                if (const OrtApi* api = base->GetApi(hint_minor)) return api;
            }
            for (uint32_t v = ORT_API_VERSION + 1u; v <= 48u; ++v) {
                if (v == hint_minor) continue;
                if (const OrtApi* api = base->GetApi(v)) return api;
            }
            out_err = "GetApi failed for '" + cand + "' (ort_version="
                + std::string(ver_str ? ver_str : "unknown")
                + ", header_ORT_API_VERSION=" + std::to_string(ORT_API_VERSION) + ")";
            return nullptr;
        };

#ifdef _WIN32
        auto utf8_to_wide = [](const std::string& s) -> std::wstring {
            if (s.empty()) return {};
            const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
            if (n <= 0) return std::wstring(s.begin(), s.end());
            std::wstring w(static_cast<size_t>(n), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), n);
            return w;
        };
        if (explicit_lib_path.empty()) {
            candidates.push_back("onnxruntime.dll");
        }
        std::vector<std::string> errors;
        for (size_t idx = 0; idx < candidates.size(); ++idx) {
            const auto& cand = candidates[idx];
            if (cand.empty()) continue;
            std::wstring wcand = utf8_to_wide(cand);
            SetLastError(0);
            HMODULE h = LoadLibraryW(wcand.c_str());
            if (!h) {
                const DWORD err = GetLastError();
                const std::string msg = "LoadLibraryW('" + cand + "') failed (win32 error " + std::to_string(err) + ")";
                if (idx < n_explicit) {
                    std::cerr << "[robotd] init_ort_runtime: " << msg << "\n";
                } else {
                    errors.push_back(msg);
                }
                continue;
            }
            using GetApiBaseFn = const OrtApiBase* (ORT_API_CALL*)();
            SetLastError(0);
            FARPROC raw_sym = GetProcAddress(h, "OrtGetApiBase");
            auto fn = reinterpret_cast<GetApiBaseFn>(reinterpret_cast<void(*)()>(raw_sym));
            if (!fn) {
                const DWORD err = GetLastError();
                const std::string msg = "GetProcAddress('" + cand + "', 'OrtGetApiBase') failed (win32 error " + std::to_string(err) + ")";
                if (idx < n_explicit) {
                    std::cerr << "[robotd] init_ort_runtime: " << msg << "\n";
                } else {
                    errors.push_back(msg);
                }
                FreeLibrary(h);
                continue;
            }
            const OrtApiBase* base = fn();
            if (!base) {
                const std::string msg = "OrtGetApiBase() returned null for '" + cand + "'";
                if (idx < n_explicit) {
                    std::cerr << "[robotd] init_ort_runtime: " << msg << "\n";
                } else {
                    errors.push_back(msg);
                }
                FreeLibrary(h);
                continue;
            }
            std::string api_err;
            const OrtApi* api = resolve_api(base, cand, api_err);
            if (!api) {
                if (idx < n_explicit) {
                    std::cerr << "[robotd] init_ort_runtime: " << api_err << "\n";
                } else {
                    errors.push_back(api_err);
                }
                FreeLibrary(h);
                continue;
            }
            Ort::InitApi(api);
            s_ort_ready = true;
            return true;
        }
        for (const auto& msg : errors) {
            std::cerr << "[robotd] init_ort_runtime: " << msg << "\n";
        }
#else
        if (explicit_lib_path.empty()) {
            candidates.push_back("libonnxruntime.so");
            candidates.push_back("/usr/local/lib/libonnxruntime.so");
            candidates.push_back("/opt/onnxruntime/lib/libonnxruntime.so");
        }
        std::vector<std::string> errors;
        for (size_t idx = 0; idx < candidates.size(); ++idx) {
            const auto& cand = candidates[idx];
            if (cand.empty()) continue;
            dlerror();
            void* h = dlopen(cand.c_str(), RTLD_NOW | RTLD_GLOBAL);
            if (!h) {
                const char* err = dlerror();
                const std::string msg = "dlopen('" + cand + "') failed: " + std::string(err ? err : "unknown error");
                if (idx < n_explicit) {
                    std::cerr << "[robotd] init_ort_runtime: " << msg << "\n";
                } else {
                    errors.push_back(msg);
                }
                continue;
            }
            dlerror();
            using GetApiBaseFn = const OrtApiBase* (*)();
            auto fn = reinterpret_cast<GetApiBaseFn>(dlsym(h, "OrtGetApiBase"));
            const char* sym_err = dlerror();
            if (!fn || sym_err != nullptr) {
                const std::string msg = "dlsym('" + cand + "', 'OrtGetApiBase') failed: "
                    + std::string(sym_err ? sym_err : "symbol is null");
                if (idx < n_explicit) {
                    std::cerr << "[robotd] init_ort_runtime: " << msg << "\n";
                } else {
                    errors.push_back(msg);
                }
                dlclose(h);
                continue;
            }
            const OrtApiBase* base = fn();
            if (!base) {
                const std::string msg = "OrtGetApiBase() returned null for '" + cand + "'";
                if (idx < n_explicit) {
                    std::cerr << "[robotd] init_ort_runtime: " << msg << "\n";
                } else {
                    errors.push_back(msg);
                }
                dlclose(h);
                continue;
            }
            std::string api_err;
            const OrtApi* api = resolve_api(base, cand, api_err);
            if (!api) {
                if (idx < n_explicit) {
                    std::cerr << "[robotd] init_ort_runtime: " << api_err << "\n";
                } else {
                    errors.push_back(api_err);
                }
                dlclose(h);
                continue;
            }
            Ort::InitApi(api);
            s_ort_ready = true;
            return true;
        }
        for (const auto& msg : errors) {
            std::cerr << "[robotd] init_ort_runtime: " << msg << "\n";
        }
#endif
        return false;
#elif defined(MICRODUCK_WITH_ONNXRUNTIME)
        (void)explicit_lib_path;
        return true;
#else
        (void)explicit_lib_path;
        return false;
#endif
    }

    void reset_state() {
        loaded_ = false;
#ifdef MICRODUCK_WITH_ONNXRUNTIME
        out_tensor_.reset();
        in_tensor_.reset();
        run_opts_.reset();
        mem_info_.reset();
        session_.reset();
        env_.reset();
        input_name_.clear();
        output_name_.clear();
        in_names_ = {nullptr};
        out_names_ = {nullptr};
        input_dims_ = {1, 65};
        output_dims_ = {1, 15};
#endif
        obs_dim_ = 65;
        act_dim_ = 15;
        input_buf_.assign(obs_dim_, 0.0f);
        output_buf_.assign(act_dim_, 0.0f);
    }

    bool load(const std::string& onnx_path, const std::string& ort_lib_path = "") {
        reset_state();
        model_path_ = onnx_path;
#ifdef MICRODUCK_WITH_ONNXRUNTIME
        if (!init_ort_runtime(ort_lib_path)) {
            std::cerr << "[robotd] Failed to initialize ONNX Runtime shared library (pass --ort-lib <path>).\n";
            return false;
        }
        try {
            env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "microduck_robotd");
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#ifdef _WIN32
            const int wn = MultiByteToWideChar(CP_UTF8, 0, onnx_path.c_str(), static_cast<int>(onnx_path.size()), nullptr, 0);
            std::wstring wpath;
            if (wn > 0) {
                wpath.resize(static_cast<size_t>(wn));
                MultiByteToWideChar(CP_UTF8, 0, onnx_path.c_str(), static_cast<int>(onnx_path.size()), wpath.data(), wn);
            } else {
                wpath.assign(onnx_path.begin(), onnx_path.end());
            }
            session_ = std::make_unique<Ort::Session>(*env_, wpath.c_str(), opts);
#else
            session_ = std::make_unique<Ort::Session>(*env_, onnx_path.c_str(), opts);
#endif
            Ort::AllocatorWithDefaultOptions alloc;
            auto in_ptr = session_->GetInputNameAllocated(0, alloc);
            auto out_ptr = session_->GetOutputNameAllocated(0, alloc);
            input_name_ = (in_ptr.get() != nullptr) ? in_ptr.get() : "";
            output_name_ = (out_ptr.get() != nullptr) ? out_ptr.get() : "";
            in_names_[0] = input_name_.c_str();
            out_names_[0] = output_name_.c_str();

            auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            auto out_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            obs_dim_ = (!in_shape.empty() && in_shape.back() > 0) ? static_cast<size_t>(in_shape.back()) : 65;
            act_dim_ = (!out_shape.empty() && out_shape.back() > 0) ? static_cast<size_t>(out_shape.back()) : 15;

            input_buf_.assign(obs_dim_, 0.0f);
            output_buf_.assign(act_dim_, 0.0f);
            input_dims_ = {1, static_cast<int64_t>(obs_dim_)};
            output_dims_ = {1, static_cast<int64_t>(act_dim_)};

            mem_info_ = std::make_unique<Ort::MemoryInfo>(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));
            run_opts_ = std::make_unique<Ort::RunOptions>(nullptr);
            in_tensor_ = std::make_unique<Ort::Value>(Ort::Value::CreateTensor<float>(
                *mem_info_, input_buf_.data(), input_buf_.size(), input_dims_.data(), input_dims_.size()));
            out_tensor_ = std::make_unique<Ort::Value>(Ort::Value::CreateTensor<float>(
                *mem_info_, output_buf_.data(), output_buf_.size(), output_dims_.data(), output_dims_.size()));
            loaded_ = true;
            return true;
        } catch (const std::exception& ex) {
            std::cerr << "[robotd] Failed loading ONNX '" << onnx_path << "': " << ex.what() << "\n";
            reset_state();
            return false;
        } catch (...) {
            std::cerr << "[robotd] Failed loading ONNX '" << onnx_path << "': unknown exception\n";
            reset_state();
            return false;
        }
#else
        (void)ort_lib_path;
        return false;
#endif
    }

    bool is_onnx_active() const noexcept { return loaded_; }
    size_t obs_dim() const noexcept { return obs_dim_; }
    size_t act_dim() const noexcept { return act_dim_; }

    /// Strictly noexcept RT inference: catches any Ort::Exception instead of invoking std::terminate().
    bool infer(const float* obs, size_t n_obs, float* out_action, size_t n_act) noexcept {
        std::fill(input_buf_.begin(), input_buf_.end(), 0.0f);
        std::fill(output_buf_.begin(), output_buf_.end(), 0.0f);
        if (obs != nullptr && n_obs > 0) {
            const size_t copy_in = std::min(n_obs, input_buf_.size());
            for (size_t i = 0; i < copy_in; ++i) {
                if (!std::isfinite(obs[i])) {
                    if (out_action != nullptr && n_act > 0) {
                        std::fill(out_action, out_action + n_act, 0.0f);
                    }
                    return false;
                }
                input_buf_[i] = obs[i];
            }
        }

#ifdef MICRODUCK_WITH_ONNXRUNTIME
        if (loaded_ && session_ && in_tensor_ && out_tensor_ && run_opts_) {
            try {
                session_->Run(*run_opts_, in_names_.data(), in_tensor_.get(), 1, out_names_.data(), out_tensor_.get(), 1);
                bool all_ok = true;
                if (out_action != nullptr && n_act > 0) {
                    const size_t copy_out = std::min(n_act, output_buf_.size());
                    for (size_t i = 0; i < copy_out; ++i) {
                        const float v = output_buf_[i];
                        if (!std::isfinite(v)) {
                            all_ok = false;
                            out_action[i] = 0.0f;
                        } else {
                            out_action[i] = v;
                        }
                    }
                    for (size_t i = copy_out; i < n_act; ++i) {
                        out_action[i] = 0.0f;
                    }
                }
                return all_ok;
            } catch (...) {
                if (out_action != nullptr && n_act > 0) {
                    std::fill(out_action, out_action + n_act, 0.0f);
                }
                return false;
            }
        }
#endif
        if (out_action != nullptr && n_act > 0) {
            std::fill(out_action, out_action + n_act, 0.0f);
        }
        return true;
    }

    // Dual/multi-input C++20 ACT Visuomotor Runner (`rgb [1,3,64,64]` + optional `proprio [1,P]` -> `action_chunk [1,H,A]`).
    class ActOnnxRunner {
    public:
        bool load(const std::string& onnx_path, const std::string& ort_lib_path = "") {
#ifdef MICRODUCK_WITH_ONNXRUNTIME
            if (!OnnxPolicyRunner::init_ort_runtime(ort_lib_path)) return false;
            try {
                env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "microduck_act");
                Ort::SessionOptions opts;
                opts.SetIntraOpNumThreads(1);
                opts.SetInterOpNumThreads(1);
                opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#ifdef _WIN32
                const int wn = MultiByteToWideChar(CP_UTF8, 0, onnx_path.c_str(), static_cast<int>(onnx_path.size()), nullptr, 0);
                std::wstring wpath(static_cast<size_t>(std::max(0, wn)), L'\0');
                if (wn > 0) MultiByteToWideChar(CP_UTF8, 0, onnx_path.c_str(), static_cast<int>(onnx_path.size()), wpath.data(), wn);
                else wpath.assign(onnx_path.begin(), onnx_path.end());
                session_ = std::make_unique<Ort::Session>(*env_, wpath.c_str(), opts);
#else
                session_ = std::make_unique<Ort::Session>(*env_, onnx_path.c_str(), opts);
#endif
                Ort::AllocatorWithDefaultOptions alloc;
                const size_t n_in = session_->GetInputCount();
                if (n_in < 1 || n_in > 2) return false;
                in_names_str_.clear();
                in_names_.clear();
                in_shapes_.clear();
                in_bufs_.clear();
                for (size_t i = 0; i < n_in; ++i) {
                    in_names_str_.push_back(session_->GetInputNameAllocated(i, alloc).get());
                    auto shp = session_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
                    size_t elems = 1;
                    for (auto& d : shp) {
                        if (d <= 0) d = 1;
                        elems *= static_cast<size_t>(d);
                    }
                    in_shapes_.push_back(shp);
                    in_bufs_.emplace_back(elems, 0.0f);
                }
                for (const auto& s : in_names_str_) in_names_.push_back(s.c_str());

                out_name_str_ = session_->GetOutputNameAllocated(0, alloc).get();
                out_name_ptr_[0] = out_name_str_.c_str();
                out_shape_ = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
                size_t out_elems = 1;
                for (auto& d : out_shape_) {
                    if (d <= 0) d = 1;
                    out_elems *= static_cast<size_t>(d);
                }
                out_buf_.assign(out_elems, 0.0f);
                mem_info_ = std::make_unique<Ort::MemoryInfo>(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));
                run_opts_ = std::make_unique<Ort::RunOptions>(nullptr);
                loaded_ = true;
                return true;
            } catch (...) {
                loaded_ = false;
                return false;
            }
#else
            (void)onnx_path;
            (void)ort_lib_path;
            return false;
#endif
        }

        size_t num_inputs() const noexcept { return in_bufs_.size(); }
        size_t input_elems(size_t idx) const noexcept { return (idx < in_bufs_.size()) ? in_bufs_[idx].size() : 0; }
        size_t output_elems() const noexcept { return out_buf_.size(); }

        bool infer_multi(const std::vector<std::vector<float>>& inputs, std::vector<float>& out_flat) noexcept {
#ifdef MICRODUCK_WITH_ONNXRUNTIME
            if (!loaded_ || !session_ || inputs.size() != in_bufs_.size()) return false;
            try {
                std::vector<Ort::Value> in_tensors;
                in_tensors.reserve(in_bufs_.size());
                for (size_t i = 0; i < in_bufs_.size(); ++i) {
                    if (inputs[i].size() != in_bufs_[i].size()) return false;
                    std::copy(inputs[i].begin(), inputs[i].end(), in_bufs_[i].begin());
                    in_tensors.push_back(Ort::Value::CreateTensor<float>(
                        *mem_info_, in_bufs_[i].data(), in_bufs_[i].size(), in_shapes_[i].data(), in_shapes_[i].size()));
                }
                Ort::Value out_t = Ort::Value::CreateTensor<float>(
                    *mem_info_, out_buf_.data(), out_buf_.size(), out_shape_.data(), out_shape_.size());
                session_->Run(*run_opts_, in_names_.data(), in_tensors.data(), in_tensors.size(), out_name_ptr_.data(), &out_t, 1);
                out_flat = out_buf_;
                for (float v : out_flat) {
                    if (!std::isfinite(v)) return false;
                }
                return true;
            } catch (...) {
                return false;
            }
#else
            (void)inputs;
            (void)out_flat;
            return false;
#endif
        }

    private:
        bool loaded_{false};
        std::vector<std::string> in_names_str_;
        std::vector<const char*> in_names_;
        std::vector<std::vector<int64_t>> in_shapes_;
        std::vector<std::vector<float>> in_bufs_;
        std::string out_name_str_;
        std::array<const char*, 1> out_name_ptr_{nullptr};
        std::vector<int64_t> out_shape_;
        std::vector<float> out_buf_;
#ifdef MICRODUCK_WITH_ONNXRUNTIME
        std::unique_ptr<Ort::Env> env_;
        std::unique_ptr<Ort::Session> session_;
        std::unique_ptr<Ort::MemoryInfo> mem_info_;
        std::unique_ptr<Ort::RunOptions> run_opts_;
#endif
    };

    // Strict RFC-8259 JSON verification of calibration, MuJoCo E2E, v7 330-D E2E, 1D policies, AND multi-input ACT policies.
    static bool verify_golden_json(
        const std::string& golden_path,
        bool require_onnx = false,
        const std::string& ort_lib_path = "",
        float tol = 1e-4f,
        float tilt_tol_deg = 1e-3f
    ) {
        std::ifstream in(golden_path);
        if (!in.is_open()) {
            std::cerr << "[robotd] ERROR: cannot open golden vectors file '" << golden_path << "'\n";
            return false;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string text = ss.str();

        json::Value root;
        std::string perr;
        if (!json::parse(text, root, perr) || !root.is_object()) {
            std::cerr << "[robotd] ERROR: malformed golden JSON '" << golden_path << "': " << perr << "\n";
            return false;
        }

        namespace fs = std::filesystem;
        fs::path gpath = fs::absolute(fs::path(golden_path));
        fs::path repo_root = gpath.parent_path();
        if (repo_root.filename() == "golden_vectors") repo_root = repo_root.parent_path();
        if (repo_root.filename() == "tests") repo_root = repo_root.parent_path();

        auto resolve_model_path = [&](const std::string& rel) -> std::string {
            if (fs::exists(rel)) return rel;
            fs::path cand = repo_root / rel;
            if (fs::exists(cand)) return cand.string();
            return rel;
        };

        auto update_abs_err = [](float got, float exp, float& max_err) -> bool {
            if (!std::isfinite(got) || !std::isfinite(exp)) return false;
            const float d = std::fabs(got - exp);
            if (!std::isfinite(d)) return false;
            if (d > max_err) max_err = d;
            return true;
        };

        const auto* schema_v = root.get("schema");
        const std::string schema = (schema_v && schema_v->is_string()) ? schema_v->as_string() : "";
        const bool is_v3_plus = (schema == "microduck-golden-vectors-v3" || schema == "microduck-golden-vectors-v4");

        // 1. Calibration cases
        const auto* cal_arr_v = root.get("calibration_cases");
        if (!cal_arr_v || !cal_arr_v->is_array()) {
            std::cerr << "[robotd] ERROR: missing calibration_cases array in golden JSON\n";
            return false;
        }
        int cal_checked = 0;
        float max_cal_err = 0.0f;
        float max_tilt_err = 0.0f;
        for (const auto& item : cal_arr_v->as_array()) {
            if (!item.is_object()) return false;
            HardwareCalibrationData cal{};
            if (const auto* r = item.get("roll_bias_rad"); r && r->is_number()) cal.imu_roll_bias_rad = r->as_float();
            if (const auto* p = item.get("pitch_bias_rad"); p && p->is_number()) cal.imu_pitch_bias_rad = p->as_float();
            std::vector<float> gb, gi, wi, ge, we;
            if (!item.get("gyro_bias") || !item.get("gyro_bias")->extract_float_array(gb) || gb.size() < 3) return false;
            if (!item.get("grav_in") || !item.get("grav_in")->extract_float_array(gi) || gi.size() < 3) return false;
            if (!item.get("gyro_in") || !item.get("gyro_in")->extract_float_array(wi) || wi.size() < 3) return false;
            if (!item.get("grav_expected") || !item.get("grav_expected")->extract_float_array(ge) || ge.size() < 3) return false;
            if (!item.get("gyro_expected") || !item.get("gyro_expected")->extract_float_array(we) || we.size() < 3) return false;

            for (int k = 0; k < 3; ++k) cal.imu_gyro_bias_rad_s[static_cast<size_t>(k)] = gb[static_cast<size_t>(k)];
            float g[3] = {gi[0], gi[1], gi[2]};
            float w[3] = {wi[0], wi[1], wi[2]};
            cal.apply_imu_bias(g);
            cal.apply_gyro_bias(w);
            for (int k = 0; k < 3; ++k) {
                if (!update_abs_err(g[k], ge[static_cast<size_t>(k)], max_cal_err)
                    || !update_abs_err(w[k], we[static_cast<size_t>(k)], max_cal_err)) return false;
            }
            if (const auto* te = item.get("tilt_deg_expected"); te && te->is_number()) {
                if (!update_abs_err(compute_tilt_deg_from_grav(g), te->as_float(), max_tilt_err)) return false;
            }
            ++cal_checked;
        }
        if (cal_checked == 0 || max_cal_err > tol || max_tilt_err > tilt_tol_deg) {
            std::cerr << "[robotd] FAIL golden calibration parity: checked=" << cal_checked
                      << " max_err=" << max_cal_err << " max_tilt_err=" << max_tilt_err << "\n";
            return false;
        }
        std::cout << "[robotd] PASS golden calibration parity (" << cal_checked
                  << " cases, max_err=" << max_cal_err << ", max_tilt_err=" << max_tilt_err << " deg)\n";

        // 2. MuJoCo End-to-End 65-D Parity Cases
        const bool ort_ready = init_ort_runtime(ort_lib_path);
        if (require_onnx && !ort_ready) {
            std::cerr << "[robotd] FAIL --require-onnx set, but ONNX Runtime could not be initialized"
                      << (ort_lib_path.empty() ? "" : (" (ort_lib='" + ort_lib_path + "')"))
                      << "!\n";
            return false;
        }
        OnnxPolicyRunner vel_e2e_runner;
        bool vel_e2e_loaded = ort_ready && vel_e2e_runner.load(resolve_model_path("models/official_pollen_v2026_12/velocity_mouth_v1.onnx"), ort_lib_path);
        if (require_onnx && !vel_e2e_loaded) {
            std::cerr << "[robotd] FAIL --require-onnx set, but velocity_mouth_v1.onnx could not be loaded!\n";
            return false;
        }
        const auto* e2e_arr_v = root.get("mujoco_e2e_cases");
        if (!e2e_arr_v || !e2e_arr_v->is_array()) {
            std::cerr << "[robotd] FAIL missing mujoco_e2e_cases array!\n";
            return false;
        }
        {
            int e2e_checked = 0;
            float max_e2e_err = 0.0f;
            for (const auto& item : e2e_arr_v->as_array()) {
                std::vector<float> q_wxyz, gyro, qpos, qvel, last_act, cmd3, zoff, grav_exp, obs_exp, raw_act_exp, tgt_exp;
                if (!item.get("quat_wxyz") || !item.get("quat_wxyz")->extract_float_array(q_wxyz) || q_wxyz.size() < 4) return false;
                if (!item.get("gyro") || !item.get("gyro")->extract_float_array(gyro) || gyro.size() < 3) return false;
                if (!item.get("qpos_15") || !item.get("qpos_15")->extract_float_array(qpos) || qpos.size() < 15) return false;
                if (!item.get("qvel_15") || !item.get("qvel_15")->extract_float_array(qvel) || qvel.size() < 15) return false;
                if (!item.get("last_action_15") || !item.get("last_action_15")->extract_float_array(last_act) || last_act.size() < 15) return false;
                if (!item.get("cmd_vel") || !item.get("cmd_vel")->extract_float_array(cmd3) || cmd3.size() < 3) return false;
                if (!item.get("joint_zero_offsets_rad") || !item.get("joint_zero_offsets_rad")->extract_float_array(zoff) || zoff.size() < 15) return false;
                if (!item.get("expected_grav") || !item.get("expected_grav")->extract_float_array(grav_exp) || grav_exp.size() < 3) return false;
                if (!item.get("expected_obs_65") || !item.get("expected_obs_65")->extract_float_array(obs_exp) || obs_exp.size() < 65) return false;
                if (!item.get("expected_raw_action_15") || !item.get("expected_raw_action_15")->extract_float_array(raw_act_exp) || raw_act_exp.size() < 15) return false;
                if (!item.get("expected_target_qpos_15") || !item.get("expected_target_qpos_15")->extract_float_array(tgt_exp) || tgt_exp.size() < 15) return false;

                HardwareCalibrationData cal{};
                if (const auto* r = item.get("roll_bias_rad"); r && r->is_number()) cal.imu_roll_bias_rad = r->as_float();
                if (const auto* p = item.get("pitch_bias_rad"); p && p->is_number()) cal.imu_pitch_bias_rad = p->as_float();
                float mouth_cmd = 0.0f;
                if (const auto* mc = item.get("mouth_cmd"); mc && mc->is_number()) mouth_cmd = mc->as_float();
                std::vector<float> gbias;
                if (item.get("gyro_bias") && item.get("gyro_bias")->extract_float_array(gbias) && gbias.size() >= 3) {
                    for (int k = 0; k < 3; ++k) cal.imu_gyro_bias_rad_s[static_cast<size_t>(k)] = gbias[static_cast<size_t>(k)];
                }
                for (int j = 0; j < 15; ++j) cal.joint_zero_offsets_rad[static_cast<size_t>(j)] = zoff[static_cast<size_t>(j)];

                float g_got[3];
                project_gravity_from_quat_wxyz(q_wxyz.data(), g_got);
                for (int k = 0; k < 3; ++k) {
                    if (!update_abs_err(g_got[k], grav_exp[static_cast<size_t>(k)], max_e2e_err)) return false;
                }
                float g_cal[3] = {g_got[0], g_got[1], g_got[2]};
                float w_cal[3] = {gyro[0], gyro[1], gyro[2]};
                cal.apply_imu_bias(g_cal);
                cal.apply_gyro_bias(w_cal);
                float obs65[65];
                assemble_velocity_obs_65(w_cal, g_cal, qpos.data(), qvel.data(), last_act.data(), cmd3.data(), cal, obs65, mouth_cmd);
                for (int k = 0; k < 65; ++k) {
                    if (!update_abs_err(obs65[k], obs_exp[static_cast<size_t>(k)], max_e2e_err)) return false;
                }
                float act_for_tgt[15];
                if (vel_e2e_loaded) {
                    if (!vel_e2e_runner.infer(obs65, 65, act_for_tgt, 15)) return false;
                    for (int j = 0; j < 15; ++j) {
                        if (!update_abs_err(act_for_tgt[j], raw_act_exp[static_cast<size_t>(j)], max_e2e_err)) return false;
                    }
                } else {
                    for (int j = 0; j < 15; ++j) act_for_tgt[j] = raw_act_exp[static_cast<size_t>(j)];
                }
                float tgt15[15];
                compute_calibrated_targets_15(act_for_tgt, MOUTH_V1_DEFAULT_QPOS.data(), cal, 1.0f, 0.0f, tgt15, nullptr, false);
                for (int j = 0; j < 15; ++j) {
                    if (!update_abs_err(tgt15[j], tgt_exp[static_cast<size_t>(j)], max_e2e_err)) return false;
                }
                ++e2e_checked;
            }
            if (e2e_checked == 0 || max_e2e_err > tol) {
                std::cerr << "[robotd] FAIL golden MuJoCo E2E parity: checked=" << e2e_checked << " max_err=" << max_e2e_err << "\n";
                return false;
            }
            std::cout << "[robotd] PASS golden MuJoCo E2E parity (" << e2e_checked
                      << " cases, ort_chained=" << (vel_e2e_loaded ? 1 : 0) << ", max_err=" << max_e2e_err << ")\n";
        }

        // 2b. Multi-tick 330-D Universal DuckMotion v7 ProprioHistory5 E2E parity
        const auto* v7_arr_v = root.get("v7_history_e2e_cases");
        if (!v7_arr_v || !v7_arr_v->is_array()) {
            if (is_v3_plus || require_onnx) {
                std::cerr << "[robotd] FAIL missing mandatory v7_history_e2e_cases array!\n";
                return false;
            }
        } else {
            OnnxPolicyRunner v7_runner;
            bool v7_loaded = ort_ready && v7_runner.load(resolve_model_path("models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx"), ort_lib_path);
            if (require_onnx && !v7_loaded) {
                std::cerr << "[robotd] FAIL --require-onnx set, but v7_pi_fast ONNX failed to load!\n";
                return false;
            }
            ProprioHistory5 hist5{};
            std::array<float, 15> last_act_v7{};
            std::array<float, 15> prev_tgt_v7 = MOUTH_V1_DEFAULT_QPOS;
            int v7_ticks_checked = 0;
            float max_v7_err = 0.0f;
            for (const auto& item : v7_arr_v->as_array()) {
                std::vector<float> gyro, grav, qpos, qvel, cmd75, zoff, obs_exp, act_exp, tgt_exp;
                if (!item.get("gyro") || !item.get("gyro")->extract_float_array(gyro) || gyro.size() < 3) return false;
                if (!item.get("grav") || !item.get("grav")->extract_float_array(grav) || grav.size() < 3) return false;
                if (!item.get("qpos_15") || !item.get("qpos_15")->extract_float_array(qpos) || qpos.size() < 15) return false;
                if (!item.get("qvel_15") || !item.get("qvel_15")->extract_float_array(qvel) || qvel.size() < 15) return false;
                if (!item.get("cmd_75") || !item.get("cmd_75")->extract_float_array(cmd75) || cmd75.size() < 75) return false;
                if (!item.get("expected_obs_330") || !item.get("expected_obs_330")->extract_float_array(obs_exp) || obs_exp.size() < 330) return false;
                if (!item.get("expected_raw_action_15") || !item.get("expected_raw_action_15")->extract_float_array(act_exp) || act_exp.size() < 15) return false;
                if (!item.get("expected_target_qpos_15") || !item.get("expected_target_qpos_15")->extract_float_array(tgt_exp) || tgt_exp.size() < 15) return false;

                HardwareCalibrationData cal{};
                if (item.get("joint_zero_offsets_rad") && item.get("joint_zero_offsets_rad")->extract_float_array(zoff) && zoff.size() >= 15) {
                    for (int j = 0; j < 15; ++j) cal.joint_zero_offsets_rad[static_cast<size_t>(j)] = zoff[static_cast<size_t>(j)];
                }
                float max_slew_f = 0.0f;
                if (const auto* ms = item.get("max_slew_rad"); ms && ms->is_number()) max_slew_f = ms->as_float();
                if (v7_ticks_checked == 0 && max_slew_f > 0.0f) {
                    for (int j = 0; j < 15; ++j) prev_tgt_v7[static_cast<size_t>(j)] = qpos[static_cast<size_t>(j)];
                }

                hist5.push_tick(gyro.data(), grav.data(), qpos.data(), qvel.data(), last_act_v7.data(), cal);
                float obs330[ProprioHistory5::OBS_DIM];
                hist5.pack_obs_330(cmd75.data(), obs330);
                for (size_t k = 0; k < ProprioHistory5::OBS_DIM; ++k) {
                    if (!update_abs_err(obs330[k], obs_exp[k], max_v7_err)) return false;
                }
                float act15[15];
                if (v7_loaded) {
                    if (!v7_runner.infer(obs330, ProprioHistory5::OBS_DIM, act15, 15)) return false;
                    for (int j = 0; j < 15; ++j) {
                        if (!update_abs_err(act15[j], act_exp[static_cast<size_t>(j)], max_v7_err)) return false;
                    }
                } else {
                    for (int j = 0; j < 15; ++j) act15[j] = act_exp[static_cast<size_t>(j)];
                }
                float tgt15[15];
                compute_calibrated_targets_15(act15, prev_tgt_v7.data(), cal, 1.0f, max_slew_f, tgt15, nullptr, false);
                for (int j = 0; j < 15; ++j) {
                    if (!update_abs_err(tgt15[j], tgt_exp[static_cast<size_t>(j)], max_v7_err)) return false;
                    prev_tgt_v7[static_cast<size_t>(j)] = tgt15[j];
                    last_act_v7[static_cast<size_t>(j)] = tgt15[j] - MOUTH_V1_DEFAULT_QPOS[static_cast<size_t>(j)] - cal.joint_zero_offsets_rad[static_cast<size_t>(j)];
                }
                ++v7_ticks_checked;
            }
            if (v7_ticks_checked == 0 || max_v7_err > tol) {
                std::cerr << "[robotd] FAIL golden 330-D v7 E2E parity: ticks=" << v7_ticks_checked << " max_err=" << max_v7_err << "\n";
                return false;
            }
            std::cout << "[robotd] PASS golden 330-D v7 ProprioHistory5 E2E parity (" << v7_ticks_checked
                      << " sequential ticks, ort_chained=" << (v7_loaded ? 1 : 0) << ", max_err=" << max_v7_err << ")\n";
        }

        if (!ort_ready) {
            if (require_onnx) {
                std::cerr << "[robotd] FAIL --require-onnx set, but ONNX Runtime could not be initialized!\n";
                return false;
            }
            return true;
        }

        // 3. 1-D ONNX Policy Inference Vectors (accepts canonical JSON array OR object, with SHA-256 + count check)
        const auto* pol_v = root.get("policies");
        if (!pol_v || (!pol_v->is_array() && !pol_v->is_object())) {
            if (require_onnx) {
                std::cerr << "[robotd] FAIL missing policies array/object in golden JSON!\n";
                return false;
            }
            return true;
        }
        int policies_checked = 0;
        int vecs_checked = 0;
        float max_onnx_err = 0.0f;

        auto verify_1d_policy = [&](const std::string& pname, const json::Value& pval) -> bool {
            if (!pval.is_object()) return false;
            const auto* path_v = pval.get("path");
            if (!path_v || !path_v->is_string()) return false;
            const std::string rel_path = path_v->as_string();
            const std::string resolved = resolve_model_path(rel_path);

            const auto* sha_v = pval.get("sha256_16");
            const std::string exp_sha16 = (sha_v && sha_v->is_string()) ? sha_v->as_string() : "";
            if ((is_v3_plus || require_onnx) && exp_sha16.size() != 16) {
                std::cerr << "[robotd] FAIL missing mandatory sha256_16 for '" << pname << "'\n";
                return false;
            }
            if (!exp_sha16.empty()) {
                const std::string got_sha16 = sha256_file_hex16(resolved);
                if (got_sha16 != exp_sha16) {
                    std::cerr << "[robotd] FAIL SHA256 mismatch on '" << resolved << "' (got=" << got_sha16 << ", exp=" << exp_sha16 << ")\n";
                    return false;
                }
            }

            OnnxPolicyRunner r;
            if (!r.load(resolved, ort_lib_path)) {
                std::cerr << "[robotd] FAIL could not load ONNX policy '" << resolved << "'\n";
                return false;
            }
            if (const auto* od = pval.get("obs_dim"); od && od->is_number() && r.obs_dim() != static_cast<size_t>(od->as_number())) {
                std::cerr << "[robotd] FAIL obs_dim mismatch on " << rel_path << "\n";
                return false;
            }
            if (const auto* ad = pval.get("act_dim"); ad && ad->is_number() && r.act_dim() != static_cast<size_t>(ad->as_number())) {
                std::cerr << "[robotd] FAIL act_dim mismatch on " << rel_path << "\n";
                return false;
            }
            const auto* vecs_v = pval.get("vectors");
            if (!vecs_v || !vecs_v->is_array() || vecs_v->as_array().empty()) return false;
            for (const auto& vitem : vecs_v->as_array()) {
                std::vector<float> obs, exp;
                if (!vitem.get("obs") || !vitem.get("obs")->extract_float_array(obs)) return false;
                if (!vitem.get("expected_action") || !vitem.get("expected_action")->extract_float_array(exp)) return false;
                if (obs.size() != r.obs_dim() || exp.size() != r.act_dim()) return false;
                std::vector<float> got(exp.size(), 0.0f);
                if (!r.infer(obs.data(), obs.size(), got.data(), got.size())) return false;
                for (size_t j = 0; j < exp.size(); ++j) {
                    if (!update_abs_err(got[j], exp[j], max_onnx_err)) return false;
                }
                ++vecs_checked;
            }
            ++policies_checked;
            return true;
        };

        if (pol_v->is_array()) {
            for (const auto& pval : pol_v->as_array()) {
                const auto* nm = pval.get("name");
                const std::string pname = (nm && nm->is_string()) ? nm->as_string() : "<unnamed>";
                if (!verify_1d_policy(pname, pval)) return false;
            }
        } else {
            for (const auto& [pname, pval] : pol_v->as_object()) {
                if (!verify_1d_policy(pname, pval)) return false;
            }
        }

        // 4. Multi-Input Visuomotor ACT Policies (accepts JSON array OR object)
        int act_policies_checked = 0;
        auto verify_act_policy = [&](const std::string& aname, const json::Value& aval) -> bool {
            if (!aval.is_object()) return false;
            const auto* path_v = aval.get("path");
            const auto* sha_v = aval.get("sha256_16");
            if (!path_v || !path_v->is_string() || !sha_v || !sha_v->is_string()) return false;
            const std::string resolved = resolve_model_path(path_v->as_string());
            const std::string got_sha16 = sha256_file_hex16(resolved);
            if (got_sha16 != sha_v->as_string()) {
                std::cerr << "[robotd] FAIL ACT SHA256 mismatch on '" << aname << "' (got=" << got_sha16 << ", exp=" << sha_v->as_string() << ")\n";
                return false;
            }
            ActOnnxRunner ar;
            if (!ar.load(resolved, ort_lib_path)) {
                std::cerr << "[robotd] FAIL could not load ACT policy '" << resolved << "'\n";
                return false;
            }
            const auto* cases_v = aval.get("cases");
            if (!cases_v || !cases_v->is_array() || cases_v->as_array().empty()) return false;
            for (const auto& c : cases_v->as_array()) {
                const float rgb_fill = c.get("rgb_fill") ? c.get("rgb_fill")->as_float() : 0.25f;
                const float rgb_grad = c.get("rgb_grad") ? c.get("rgb_grad")->as_float() : 0.0f;
                std::vector<float> rgb(ar.input_elems(0), rgb_fill);
                if (rgb_grad != 0.0f) {
                    for (size_t k = 0; k < rgb.size(); ++k) {
                        rgb[k] = rgb_fill + rgb_grad * (static_cast<float>(k % 64u) / 63.0f);
                    }
                }
                std::vector<std::vector<float>> ins;
                ins.push_back(std::move(rgb));
                if (ar.num_inputs() == 2) {
                    std::vector<float> prop;
                    if (!c.get("proprio") || !c.get("proprio")->extract_float_array(prop) || prop.size() != ar.input_elems(1)) {
                        return false;
                    }
                    ins.push_back(std::move(prop));
                }
                std::vector<float> exp_flat, got_flat;
                if (!c.get("expected_output_flat") || !c.get("expected_output_flat")->extract_float_array(exp_flat)) return false;
                if (!ar.infer_multi(ins, got_flat) || got_flat.size() != exp_flat.size()) return false;
                for (size_t k = 0; k < exp_flat.size(); ++k) {
                    if (!update_abs_err(got_flat[k], exp_flat[k], max_onnx_err)) return false;
                }
                ++vecs_checked;
            }
            ++act_policies_checked;
            return true;
        };
        if (const auto* act_v = root.get("act_policies")) {
            if (act_v->is_array()) {
                for (const auto& aval : act_v->as_array()) {
                    const auto* nm = aval.get("name");
                    if (!verify_act_policy((nm && nm->is_string()) ? nm->as_string() : "<act>", aval)) return false;
                }
            } else if (act_v->is_object()) {
                for (const auto& [aname, aval] : act_v->as_object()) {
                    if (!verify_act_policy(aname, aval)) return false;
                }
            }
        }

        const int total_policies = policies_checked + act_policies_checked;
        const auto* exp_cnt_v = root.get("expected_policy_count");
        if ((is_v3_plus || require_onnx) && (!exp_cnt_v || !exp_cnt_v->is_number())) {
            std::cerr << "[robotd] FAIL missing mandatory expected_policy_count!\n";
            return false;
        }
        if (total_policies == 0 || vecs_checked == 0 || max_onnx_err > tol
            || (exp_cnt_v && exp_cnt_v->is_number() && total_policies != static_cast<int>(exp_cnt_v->as_number()))) {
            std::cerr << "[robotd] FAIL golden ONNX parity: policies=" << total_policies
                      << " vectors=" << vecs_checked << " max_err=" << max_onnx_err << "\n";
            return false;
        }
        std::cout << "[robotd] PASS golden ONNX parity (" << total_policies << " policies ["
                  << policies_checked << " 1D + " << act_policies_checked << " ACT], "
                  << vecs_checked << " vectors, sha256=OK, max_err=" << max_onnx_err << ")\n";
        return true;
    }

private:
    std::string model_path_;
    size_t obs_dim_{65};
    size_t act_dim_{15};
    bool loaded_{false};
    std::vector<float> input_buf_;
    std::vector<float> output_buf_;
#ifdef MICRODUCK_WITH_ONNXRUNTIME
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::MemoryInfo> mem_info_;
    std::unique_ptr<Ort::RunOptions> run_opts_;
    std::unique_ptr<Ort::Value> in_tensor_;
    std::unique_ptr<Ort::Value> out_tensor_;
    std::string input_name_;
    std::string output_name_;
    std::array<const char*, 1> in_names_{nullptr};
    std::array<const char*, 1> out_names_{nullptr};
    std::array<int64_t, 2> input_dims_{1, 65};
    std::array<int64_t, 2> output_dims_{1, 15};
#endif
};

} // namespace microduck
