#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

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

// Rotate world-down [0, 0, -1] into body frame using unit quaternion [w, x, y, z].
// Matches MuJoCo `mju_quat2Mat(R, quat)` -> `R.T @ [0, 0, -1]` bit-for-bit.
inline void project_gravity_from_quat_wxyz(const float q[4], float out_grav[3]) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    // Third row of R is [2(xz - wy), 2(yz + wx), 1 - 2(x^2 + y^2)]
    // R^T @ [0, 0, -1] = -row2(R)
    out_grav[0] = -2.0f * (x * z - w * y);
    out_grav[1] = -2.0f * (y * z + w * x);
    out_grav[2] = -(1.0f - 2.0f * (x * x + y * y));
}

// Compute tilt angle in degrees from body-frame projected gravity.
// Normalizes ||grav|| and fails safe (180 deg -> immediate arrest) on NaN/Inf/near-zero input.
inline float compute_tilt_deg_from_grav(const float grav[3]) {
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

    static bool parse_scalar_after_key(const std::string& json, const std::string& key, float& out_val) {
        const std::string needle = "\"" + key + "\"";
        const size_t pos = json.find(needle);
        if (pos == std::string::npos) return false;
        const size_t colon = json.find(':', pos + needle.size());
        if (colon == std::string::npos) return false;
        size_t start = colon + 1;
        while (start < json.size() && std::isspace(static_cast<unsigned char>(json[start]))) {
            ++start;
        }
        char* end_ptr = nullptr;
        const float parsed = std::strtof(json.c_str() + start, &end_ptr);
        if (end_ptr == json.c_str() + start) return false;
        out_val = parsed;
        return true;
    }

    bool load_from_json(const std::string& path) {
        std::ifstream in(path);
        if (!in.is_open()) {
            return false;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string text = ss.str();

        const size_t open_b = text.find('{');
        const size_t close_b = text.rfind('}');
        if (open_b == std::string::npos || close_b == std::string::npos || close_b <= open_b) {
            std::cerr << "[robotd] ERROR: calibration file '" << path << "' is not a valid JSON object.\n";
            *this = HardwareCalibrationData{};
            return false;
        }

        // Required scalar fields MUST be present and parse cleanly (rejects malformed JSON / null values)
        if (!parse_scalar_after_key(text, "imu_roll_bias_rad", imu_roll_bias_rad)
            || !parse_scalar_after_key(text, "imu_pitch_bias_rad", imu_pitch_bias_rad)
            || !parse_scalar_after_key(text, "brownout_cutoff_v", brownout_cutoff_v)) {
            std::cerr << "[robotd] ERROR: calibration file '" << path
                      << "' missing or malformed required scalar keys (imu_roll_bias_rad, imu_pitch_bias_rad, brownout_cutoff_v).\n";
            *this = HardwareCalibrationData{};
            return false;
        }

        auto parse_array = [&](const std::string& key, float* dst, size_t expected_n) -> bool {
            const std::string arr_key = "\"" + key + "\"";
            const size_t kpos = text.find(arr_key);
            if (kpos == std::string::npos) return true;  // optional key absent -> keep clean zeros
            const size_t colon = text.find(':', kpos + arr_key.size());
            if (colon == std::string::npos) return false;
            size_t scan = colon + 1;
            while (scan < text.size() && std::isspace(static_cast<unsigned char>(text[scan]))) ++scan;
            if (scan >= text.size() || text[scan] != '[') return false;
            const size_t lb = scan;
            const size_t rb = text.find(']', lb + 1);
            if (rb == std::string::npos || rb <= lb) return false;
            const char* cur = text.c_str() + lb + 1;
            const char* end = text.c_str() + rb;
            size_t idx = 0;
            while (cur < end) {
                while (cur < end && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) {
                    ++cur;
                }
                if (cur >= end) break;
                if (idx >= expected_n) return false;
                char* next = nullptr;
                const float val = std::strtof(cur, &next);
                if (next == cur) return false;
                dst[idx++] = val;
                cur = next;
            }
            return idx == expected_n;
        };
        if (!parse_array("joint_zero_offsets_rad", joint_zero_offsets_rad.data(), joint_zero_offsets_rad.size())
            || !parse_array("imu_gyro_bias_rad_s", imu_gyro_bias_rad_s.data(), imu_gyro_bias_rad_s.size())) {
            std::cerr << "[robotd] ERROR: calibration file '" << path << "' contains malformed array field.\n";
            *this = HardwareCalibrationData{};
            return false;
        }

        // Strict hardware bounds & finiteness check (matches hardware_calibration.py +/-8 deg IMU, +/-15 deg joint)
        constexpr float MAX_IMU_BIAS_RAD = 0.13963f;  // 8.0 deg (matches Python validate_calibration)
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
            std::cerr << "[robotd] ERROR: calibration file '" << path << "' contains NaN or out-of-bounds offsets; rejecting.\n";
            *this = HardwareCalibrationData{};
            return false;
        }
        return true;
    }

    void apply_gyro_bias(float gyro[3]) const {
        gyro[0] -= imu_gyro_bias_rad_s[0];
        gyro[1] -= imu_gyro_bias_rad_s[1];
        gyro[2] -= imu_gyro_bias_rad_s[2];
    }

    void apply_imu_bias(float grav[3]) const {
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

// Assemble canonical 65-D Pollen Dec 2026 velocity_mouth_v1 observation vector:
// [gyro(3), grav(3), qpos_rel(15), qvel(15), last_action(15), cmd_vel(3), unused_pad(11)]
// Wait: matches exact OnnxPolicyController layout:
// [gyro(3), grav(3), qpos_rel(15), qvel(15), last_action(15), cmd(3), ... zeros to 65]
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
) {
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
// Matches Python `ProprioHistoryBuffer` and `UniversalDuckMotionPlayer` bit-for-bit:
//   - Slot 0 = oldest tick (t-4), Slot 4 = newest tick (t)
//   - On first tick after reset(), broadcasts the initial 51-D tick across all 5 slots.
struct ProprioHistory5 {
    static constexpr size_t HISTORY_LEN = 5;
    static constexpr size_t PROPRIO_DIM = 51;
    static constexpr size_t CMD_DIM = 75;
    static constexpr size_t OBS_DIM = HISTORY_LEN * PROPRIO_DIM + CMD_DIM; // 330

    std::array<float, HISTORY_LEN * PROPRIO_DIM> buf{};
    bool primed{false};

    void reset() {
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
    ) {
        std::array<float, PROPRIO_DIM> tick{};
        for (int j = 0; j < 3; ++j) {
            tick[j] = gyro[j];
            tick[3 + j] = grav[j];
        }
        for (int j = 0; j < 15; ++j) {
            tick[6 + j] = (qpos_raw[j] - calib.joint_zero_offsets_rad[j]) - MOUTH_V1_DEFAULT_QPOS[j];
            tick[21 + j] = qvel[j];
            tick[36 + j] = last_action[j];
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

    // Strictly read-only assembly of 330-D Universal DuckMotion v7 observation (never mutates history).
    void pack_obs_330(const float cmd_75[CMD_DIM], float out_obs[OBS_DIM]) const {
        std::copy(buf.begin(), buf.end(), out_obs);
        std::copy(cmd_75, cmd_75 + CMD_DIM, out_obs + HISTORY_LEN * PROPRIO_DIM);
    }
};

// Compute calibrated, slew-clamped 15-DOF XL330 servo targets from raw ONNX actions.
inline void compute_calibrated_targets_15(
    const float raw_action[15],
    const float prev_target[15],
    const HardwareCalibrationData& calib,
    float action_scale,
    float max_slew_rad,
    float out_target[15]
) {
    for (int j = 0; j < 15; ++j) {
        const float desired = MOUTH_V1_DEFAULT_QPOS[j] + action_scale * raw_action[j] + calib.joint_zero_offsets_rad[j];
        if (max_slew_rad > 0.0f) {
            const float delta = std::clamp(desired - prev_target[j], -max_slew_rad, max_slew_rad);
            out_target[j] = prev_target[j] + delta;
        } else {
            out_target[j] = desired;
        }
    }
}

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
#ifdef _WIN32
            char env_buf[4096]{};
            const DWORD env_len = GetEnvironmentVariableA("MICRODUCK_ORT_LIB", env_buf, static_cast<DWORD>(sizeof(env_buf)));
            if (env_len > 0 && env_len < sizeof(env_buf)) {
                candidates.emplace_back(env_buf, env_len);
            }
#else
            if (const char* env_p = std::getenv("MICRODUCK_ORT_LIB"); env_p && env_p[0] != '\0') {
                candidates.emplace_back(env_p);
            }
#endif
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

            // Pre-allocate Ort::MemoryInfo, Ort::RunOptions, and tensor views ONCE for true zero-alloc 50 Hz infer()!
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

    bool is_onnx_active() const { return loaded_; }
    size_t obs_dim() const { return obs_dim_; }
    size_t act_dim() const { return act_dim_; }

    void infer(const float* obs, size_t n_obs, float* out_action, size_t n_act) {
        std::fill(input_buf_.begin(), input_buf_.end(), 0.0f);
        std::fill(output_buf_.begin(), output_buf_.end(), 0.0f);
        if (obs != nullptr && n_obs > 0) {
            const size_t copy_in = std::min(n_obs, input_buf_.size());
            for (size_t i = 0; i < copy_in; ++i) {
                input_buf_[i] = obs[i];
            }
        }

#ifdef MICRODUCK_WITH_ONNXRUNTIME
        if (loaded_ && session_ && in_tensor_ && out_tensor_ && run_opts_) {
            try {
                session_->Run(*run_opts_, in_names_.data(), in_tensor_.get(), 1, out_names_.data(), out_tensor_.get(), 1);
                if (out_action != nullptr && n_act > 0) {
                    const size_t copy_out = std::min(n_act, output_buf_.size());
                    for (size_t i = 0; i < copy_out; ++i) {
                        out_action[i] = output_buf_[i];
                    }
                    for (size_t i = copy_out; i < n_act; ++i) {
                        out_action[i] = 0.0f;
                    }
                }
                return;
            } catch (const std::exception& ex) {
                std::cerr << "[robotd] ONNX inference error on '" << model_path_ << "': " << ex.what() << "\n";
            } catch (...) {
                std::cerr << "[robotd] ONNX inference error on '" << model_path_ << "': unknown exception\n";
            }
        }
#endif
        if (out_action != nullptr) {
            for (size_t i = 0; i < n_act; ++i) {
                out_action[i] = 0.0f;
            }
        }
    }

    // Verify calibration math, MuJoCo end-to-end obs/target math, AND native C++ ONNX outputs against golden JSON.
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

        // Resolve repo root relative to golden_path (e.g., <repo>/tests/golden_vectors/file.json)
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

        auto parse_float_array_from = [&](const std::string& block, const std::string& key, std::vector<float>& out) -> bool {
            out.clear();
            const std::string k = "\"" + key + "\"";
            const size_t pos = block.find(k);
            if (pos == std::string::npos) return false;
            const size_t lb = block.find('[', pos + k.size());
            const size_t rb = (lb != std::string::npos) ? block.find(']', lb + 1) : std::string::npos;
            if (lb == std::string::npos || rb == std::string::npos || rb <= lb) return false;
            const char* cur = block.c_str() + lb + 1;
            const char* end = block.c_str() + rb;
            while (cur < end) {
                while (cur < end && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) ++cur;
                if (cur >= end) break;
                char* nxt = nullptr;
                const float v = std::strtof(cur, &nxt);
                if (nxt == cur) break;
                out.push_back(v);
                cur = nxt;
            }
            return !out.empty();
        };

        // 1. Calibration cases
        const size_t cal_pos = text.find("\"calibration_cases\"");
        const size_t e2e_pos = text.find("\"mujoco_e2e_cases\"");
        const size_t v7_e2e_pos = text.find("\"v7_history_e2e_cases\"");
        const size_t pol_pos = text.find("\"policies\"");
        if (cal_pos == std::string::npos) {
            std::cerr << "[robotd] ERROR: missing calibration_cases in golden JSON\n";
            return false;
        }
        const size_t cal_arr_start = text.find('[', cal_pos);
        const size_t cal_section_end = (e2e_pos != std::string::npos) ? e2e_pos : (pol_pos != std::string::npos ? pol_pos : text.size());

        int cal_checked = 0;
        float max_cal_err = 0.0f;
        float max_tilt_err = 0.0f;
        size_t scan = cal_arr_start;
        while (scan < cal_section_end) {
            const size_t ob = text.find('{', scan);
            if (ob == std::string::npos || ob >= cal_section_end) break;
            const size_t cb = text.find('}', ob);
            if (cb == std::string::npos || cb >= cal_section_end) break;
            const std::string blk = text.substr(ob, cb - ob + 1);
            scan = cb + 1;

            HardwareCalibrationData cal{};
            HardwareCalibrationData::parse_scalar_after_key(blk, "roll_bias_rad", cal.imu_roll_bias_rad);
            HardwareCalibrationData::parse_scalar_after_key(blk, "pitch_bias_rad", cal.imu_pitch_bias_rad);
            std::vector<float> gb, gi, wi, ge, we;
            if (!parse_float_array_from(blk, "gyro_bias", gb) || gb.size() < 3) continue;
            if (!parse_float_array_from(blk, "grav_in", gi) || gi.size() < 3) continue;
            if (!parse_float_array_from(blk, "gyro_in", wi) || wi.size() < 3) continue;
            if (!parse_float_array_from(blk, "grav_expected", ge) || ge.size() < 3) continue;
            if (!parse_float_array_from(blk, "gyro_expected", we) || we.size() < 3) continue;

            for (int k = 0; k < 3; ++k) cal.imu_gyro_bias_rad_s[k] = gb[k];
            float g[3] = {gi[0], gi[1], gi[2]};
            float w[3] = {wi[0], wi[1], wi[2]};
            cal.apply_imu_bias(g);
            cal.apply_gyro_bias(w);

            auto update_abs_err = [](float got, float exp, float& max_err) -> bool {
                if (!std::isfinite(got) || !std::isfinite(exp)) return false;
                const float d = std::fabs(got - exp);
                if (!std::isfinite(d)) return false;
                if (d > max_err) max_err = d;
                return true;
            };
            for (int k = 0; k < 3; ++k) {
                if (!update_abs_err(g[k], ge[k], max_cal_err) || !update_abs_err(w[k], we[k], max_cal_err)) {
                    std::cerr << "[robotd] FAIL golden calibration parity: non-finite value detected!\n";
                    return false;
                }
            }
            float tilt_exp = 0.0f;
            if (HardwareCalibrationData::parse_scalar_after_key(blk, "tilt_deg_expected", tilt_exp)) {
                const float tilt_got = compute_tilt_deg_from_grav(g);
                if (!update_abs_err(tilt_got, tilt_exp, max_tilt_err)) {
                    std::cerr << "[robotd] FAIL golden calibration parity: non-finite tilt detected!\n";
                    return false;
                }
            }
            ++cal_checked;
        }
        if (cal_checked == 0 || !std::isfinite(max_cal_err) || !std::isfinite(max_tilt_err) || max_cal_err > tol || max_tilt_err > tilt_tol_deg) {
            std::cerr << "[robotd] FAIL golden calibration parity: checked=" << cal_checked
                      << " max_err=" << max_cal_err << " max_tilt_err=" << max_tilt_err << "\n";
            return false;
        }
        std::cout << "[robotd] PASS golden calibration parity (" << cal_checked
                  << " cases, max_err=" << max_cal_err << ", max_tilt_err=" << max_tilt_err << " deg)\n";

        auto update_abs_err = [](float got, float exp, float& max_err) -> bool {
            if (!std::isfinite(got) || !std::isfinite(exp)) return false;
            const float d = std::fabs(got - exp);
            if (!std::isfinite(d)) return false;
            if (d > max_err) max_err = d;
            return true;
        };

        // 2. MuJoCo End-to-End Parity Cases (quat -> grav -> calib -> obs_65 -> [C++ ORT infer] -> target_qpos_15)
        const bool ort_ready_e2e = init_ort_runtime(ort_lib_path);
        if (require_onnx && !ort_ready_e2e) {
            std::cerr << "[robotd] FAIL --require-onnx set, but ONNX Runtime could not be initialized"
                      << (ort_lib_path.empty() ? "" : (" (ort_lib='" + ort_lib_path + "')"))
                      << "!\n";
            return false;
        }
        OnnxPolicyRunner vel_e2e_runner;
        bool vel_e2e_loaded = false;
        if (ort_ready_e2e) {
            vel_e2e_loaded = vel_e2e_runner.load(resolve_model_path("models/official_pollen_v2026_12/velocity_mouth_v1.onnx"), ort_lib_path);
        }
        if (require_onnx && !vel_e2e_loaded) {
            std::cerr << "[robotd] FAIL --require-onnx set, but velocity_mouth_v1.onnx could not be loaded for E2E parity!\n";
            return false;
        }
        if (e2e_pos == std::string::npos) {
            std::cerr << "[robotd] FAIL missing \"mujoco_e2e_cases\" section in golden JSON!\n";
            return false;
        }
        {
            const size_t e2e_end = (v7_e2e_pos != std::string::npos && v7_e2e_pos > e2e_pos)
                ? v7_e2e_pos
                : ((pol_pos != std::string::npos && pol_pos > e2e_pos) ? pol_pos : text.size());
            size_t escan = text.find('[', e2e_pos);
            int e2e_checked = 0;
            float max_e2e_err = 0.0f;
            while (escan != std::string::npos && escan < e2e_end) {
                const size_t ob = text.find('{', escan);
                if (ob == std::string::npos || ob >= e2e_end) break;
                const size_t cb = text.find('}', ob);
                if (cb == std::string::npos || cb >= e2e_end) break;
                const std::string blk = text.substr(ob, cb - ob + 1);
                escan = cb + 1;

                std::vector<float> q_wxyz, gyro, qpos, qvel, last_act, cmd3, zoff, grav_exp, obs_exp, raw_act_exp, tgt_exp;
                if (!parse_float_array_from(blk, "quat_wxyz", q_wxyz) || q_wxyz.size() < 4) continue;
                if (!parse_float_array_from(blk, "gyro", gyro) || gyro.size() < 3) continue;
                if (!parse_float_array_from(blk, "qpos_15", qpos) || qpos.size() < 15) continue;
                if (!parse_float_array_from(blk, "qvel_15", qvel) || qvel.size() < 15) continue;
                if (!parse_float_array_from(blk, "last_action_15", last_act) || last_act.size() < 15) continue;
                if (!parse_float_array_from(blk, "cmd_vel", cmd3) || cmd3.size() < 3) continue;
                if (!parse_float_array_from(blk, "joint_zero_offsets_rad", zoff) || zoff.size() < 15) continue;
                if (!parse_float_array_from(blk, "expected_grav", grav_exp) || grav_exp.size() < 3) continue;
                if (!parse_float_array_from(blk, "expected_obs_65", obs_exp) || obs_exp.size() < 65) continue;
                if (!parse_float_array_from(blk, "expected_raw_action_15", raw_act_exp) || raw_act_exp.size() < 15) continue;
                if (!parse_float_array_from(blk, "expected_target_qpos_15", tgt_exp) || tgt_exp.size() < 15) continue;

                HardwareCalibrationData cal{};
                HardwareCalibrationData::parse_scalar_after_key(blk, "roll_bias_rad", cal.imu_roll_bias_rad);
                HardwareCalibrationData::parse_scalar_after_key(blk, "pitch_bias_rad", cal.imu_pitch_bias_rad);
                float mouth_cmd = 0.0f;
                HardwareCalibrationData::parse_scalar_after_key(blk, "mouth_cmd", mouth_cmd);
                std::vector<float> gbias;
                if (parse_float_array_from(blk, "gyro_bias", gbias) && gbias.size() >= 3) {
                    for (int k = 0; k < 3; ++k) cal.imu_gyro_bias_rad_s[k] = gbias[k];
                }
                for (int j = 0; j < 15; ++j) cal.joint_zero_offsets_rad[j] = zoff[j];

                float g_got[3];
                project_gravity_from_quat_wxyz(q_wxyz.data(), g_got);
                for (int k = 0; k < 3; ++k) {
                    if (!update_abs_err(g_got[k], grav_exp[k], max_e2e_err)) {
                        std::cerr << "[robotd] FAIL golden MuJoCo E2E parity: non-finite gravity!\n";
                        return false;
                    }
                }

                float g_cal[3] = {g_got[0], g_got[1], g_got[2]};
                float w_cal[3] = {gyro[0], gyro[1], gyro[2]};
                cal.apply_imu_bias(g_cal);
                cal.apply_gyro_bias(w_cal);
                float obs65[65];
                assemble_velocity_obs_65(w_cal, g_cal, qpos.data(), qvel.data(), last_act.data(), cmd3.data(), cal, obs65, mouth_cmd);
                for (int k = 0; k < 65; ++k) {
                    if (!update_abs_err(obs65[k], obs_exp[k], max_e2e_err)) {
                        std::cerr << "[robotd] FAIL golden MuJoCo E2E parity: non-finite obs65!\n";
                        return false;
                    }
                }

                float act_for_tgt[15];
                if (vel_e2e_loaded) {
                    vel_e2e_runner.infer(obs65, 65, act_for_tgt, 15);
                    for (int j = 0; j < 15; ++j) {
                        if (!update_abs_err(act_for_tgt[j], raw_act_exp[j], max_e2e_err)) {
                            std::cerr << "[robotd] FAIL golden MuJoCo E2E parity: non-finite raw action!\n";
                            return false;
                        }
                    }
                } else {
                    for (int j = 0; j < 15; ++j) {
                        if (!std::isfinite(raw_act_exp[j])) {
                            std::cerr << "[robotd] FAIL golden MuJoCo E2E parity: non-finite expected_raw_action_15!\n";
                            return false;
                        }
                        act_for_tgt[j] = raw_act_exp[j];
                    }
                }

                float tgt15[15];
                compute_calibrated_targets_15(act_for_tgt, MOUTH_V1_DEFAULT_QPOS.data(), cal, 1.0f, 0.0f, tgt15);
                for (int j = 0; j < 15; ++j) {
                    if (!update_abs_err(tgt15[j], tgt_exp[j], max_e2e_err)) {
                        std::cerr << "[robotd] FAIL golden MuJoCo E2E parity: non-finite target!\n";
                        return false;
                    }
                }
                ++e2e_checked;
            }
            if (e2e_checked == 0 || !std::isfinite(max_e2e_err) || max_e2e_err > tol) {
                std::cerr << "[robotd] FAIL golden MuJoCo E2E parity: checked=" << e2e_checked
                          << " max_err=" << max_e2e_err << "\n";
                return false;
            }
            std::cout << "[robotd] PASS golden MuJoCo E2E parity (" << e2e_checked
                      << " cases, ort_chained=" << (vel_e2e_loaded ? 1 : 0)
                      << ", max_err=" << max_e2e_err << ")\n";
        }

        const bool is_v3_schema = (text.find("\"microduck-golden-vectors-v3\"") != std::string::npos);

        // 2b. Multi-tick 330-D Universal DuckMotion v7 ProprioHistory5 E2E parity (mandatory on v3 schema)
        if (v7_e2e_pos == std::string::npos) {
            if (is_v3_schema || require_onnx) {
                std::cerr << "[robotd] FAIL missing mandatory \"v7_history_e2e_cases\" section in golden JSON!\n";
                return false;
            }
        } else {
            OnnxPolicyRunner v7_runner;
            bool v7_loaded = false;
            if (ort_ready_e2e) {
                v7_loaded = v7_runner.load(resolve_model_path("models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx"), ort_lib_path);
            }
            if (require_onnx && !v7_loaded) {
                std::cerr << "[robotd] FAIL --require-onnx set, but universal_duckmotion_v7_pi_fast.onnx could not be loaded for 330-D E2E parity!\n";
                return false;
            }
            const size_t v7_end = (pol_pos != std::string::npos && pol_pos > v7_e2e_pos) ? pol_pos : text.size();
            size_t vscan = text.find('[', v7_e2e_pos);
            ProprioHistory5 hist5{};
            std::array<float, 15> last_act_v7{};
            std::array<float, 15> prev_tgt_v7 = MOUTH_V1_DEFAULT_QPOS;
            int v7_ticks_checked = 0;
            float max_v7_err = 0.0f;
            while (vscan != std::string::npos && vscan < v7_end) {
                const size_t ob = text.find('{', vscan);
                if (ob == std::string::npos || ob >= v7_end) break;
                const size_t cb = text.find('}', ob);
                if (cb == std::string::npos || cb >= v7_end) break;
                const std::string blk = text.substr(ob, cb - ob + 1);
                vscan = cb + 1;

                std::vector<float> gyro, grav, qpos, qvel, cmd75, zoff, obs_exp, act_exp, tgt_exp;
                if (!parse_float_array_from(blk, "gyro", gyro) || gyro.size() < 3) continue;
                if (!parse_float_array_from(blk, "grav", grav) || grav.size() < 3) continue;
                if (!parse_float_array_from(blk, "qpos_15", qpos) || qpos.size() < 15) continue;
                if (!parse_float_array_from(blk, "qvel_15", qvel) || qvel.size() < 15) continue;
                if (!parse_float_array_from(blk, "cmd_75", cmd75) || cmd75.size() < 75) continue;
                if (!parse_float_array_from(blk, "expected_obs_330", obs_exp) || obs_exp.size() < 330) continue;
                if (!parse_float_array_from(blk, "expected_raw_action_15", act_exp) || act_exp.size() < 15) continue;
                if (!parse_float_array_from(blk, "expected_target_qpos_15", tgt_exp) || tgt_exp.size() < 15) continue;

                HardwareCalibrationData cal{};
                if (parse_float_array_from(blk, "joint_zero_offsets_rad", zoff) && zoff.size() >= 15) {
                    for (int j = 0; j < 15; ++j) cal.joint_zero_offsets_rad[j] = zoff[j];
                }
                float max_slew_f = 0.0f;
                HardwareCalibrationData::parse_scalar_after_key(blk, "max_slew_rad", max_slew_f);
                if (v7_ticks_checked == 0 && max_slew_f > 0.0f) {
                    for (int j = 0; j < 15; ++j) prev_tgt_v7[j] = qpos[j];
                }

                hist5.push_tick(gyro.data(), grav.data(), qpos.data(), qvel.data(), last_act_v7.data(), cal);
                float obs330[ProprioHistory5::OBS_DIM];
                hist5.pack_obs_330(cmd75.data(), obs330);
                for (size_t k = 0; k < ProprioHistory5::OBS_DIM; ++k) {
                    if (!update_abs_err(obs330[k], obs_exp[k], max_v7_err)) return false;
                }
                float act15[15];
                if (v7_loaded) {
                    v7_runner.infer(obs330, ProprioHistory5::OBS_DIM, act15, 15);
                    for (int j = 0; j < 15; ++j) {
                        if (!update_abs_err(act15[j], act_exp[j], max_v7_err)) return false;
                    }
                } else {
                    for (int j = 0; j < 15; ++j) act15[j] = act_exp[j];
                }
                float tgt15[15];
                compute_calibrated_targets_15(act15, prev_tgt_v7.data(), cal, 1.0f, max_slew_f, tgt15);
                for (int j = 0; j < 15; ++j) {
                    if (!update_abs_err(tgt15[j], tgt_exp[j], max_v7_err)) return false;
                    prev_tgt_v7[j] = tgt15[j];
                    last_act_v7[j] = tgt15[j] - MOUTH_V1_DEFAULT_QPOS[j] - cal.joint_zero_offsets_rad[j];
                }
                ++v7_ticks_checked;
            }
            if (v7_ticks_checked == 0 || !std::isfinite(max_v7_err) || max_v7_err > tol) {
                std::cerr << "[robotd] FAIL golden 330-D v7 ProprioHistory5 E2E parity: ticks=" << v7_ticks_checked
                          << " max_err=" << max_v7_err << "\n";
                return false;
            }
            std::cout << "[robotd] PASS golden 330-D v7 ProprioHistory5 E2E parity (" << v7_ticks_checked
                      << " sequential ticks, ort_chained=" << (v7_loaded ? 1 : 0)
                      << ", max_err=" << max_v7_err << ")\n";
        }

        // 3. Native C++ ONNX Runtime policy inference vectors (with SHA-256 + policy-count enforcement)
        bool ort_ok = init_ort_runtime(ort_lib_path);
        if (!ort_ok) {
            if (require_onnx) {
                std::cerr << "[robotd] FAIL --require-onnx set, but ONNX Runtime could not be initialized!\n";
                return false;
            }
            std::cout << "[robotd] Note: ONNX Runtime library not loaded; pass --ort-lib <path> --require-onnx for full ONNX parity.\n";
            return true;
        }

        if (pol_pos == std::string::npos) {
            if (require_onnx) {
                std::cerr << "[robotd] FAIL --require-onnx set, but \"policies\" section is missing from golden JSON!\n";
                return false;
            }
            return true;
        }
        {
            size_t pscan = pol_pos;
            int vecs_checked = 0;
            int policies_checked = 0;
            float max_onnx_err = 0.0f;
            while (true) {
                const size_t path_k = text.find("\"path\"", pscan);
                if (path_k == std::string::npos) break;
                const size_t colon = text.find(':', path_k);
                if (colon == std::string::npos) break;
                const size_t q1 = text.find('"', colon + 1);
                const size_t q2 = (q1 != std::string::npos) ? text.find('"', q1 + 1) : std::string::npos;
                if (q1 == std::string::npos || q2 == std::string::npos) break;
                const std::string rel_path = text.substr(q1 + 1, q2 - q1 - 1);
                const size_t next_path = text.find("\"path\"", q2);
                const std::string pblk = text.substr(path_k, (next_path == std::string::npos ? text.size() : next_path) - path_k);
                pscan = (next_path == std::string::npos) ? text.size() : next_path;

                float exp_obs_dim_f = 0.0f, exp_act_dim_f = 0.0f;
                HardwareCalibrationData::parse_scalar_after_key(pblk, "obs_dim", exp_obs_dim_f);
                HardwareCalibrationData::parse_scalar_after_key(pblk, "act_dim", exp_act_dim_f);

                // Parse sha256_16 and enforce on-disk ONNX artifact integrity (mandatory on v3 / --require-onnx)
                std::string exp_sha16;
                const size_t sha_k = pblk.find("\"sha256_16\"");
                if (sha_k != std::string::npos) {
                    const size_t sc = pblk.find(':', sha_k);
                    const size_t sq1 = (sc != std::string::npos) ? pblk.find('"', sc + 1) : std::string::npos;
                    const size_t sq2 = (sq1 != std::string::npos) ? pblk.find('"', sq1 + 1) : std::string::npos;
                    if (sq1 != std::string::npos && sq2 != std::string::npos) {
                        exp_sha16 = pblk.substr(sq1 + 1, sq2 - sq1 - 1);
                    }
                }
                if ((is_v3_schema || require_onnx) && exp_sha16.size() != 16) {
                    std::cerr << "[robotd] FAIL missing or invalid mandatory sha256_16 for '" << rel_path << "'\n";
                    return false;
                }

                OnnxPolicyRunner r;
                const std::string resolved = resolve_model_path(rel_path);
                if (!exp_sha16.empty()) {
                    const std::string got_sha16 = sha256_file_hex16(resolved);
                    if (got_sha16 != exp_sha16) {
                        std::cerr << "[robotd] FAIL SHA256 mismatch on '" << resolved << "' (got="
                                  << got_sha16 << ", expected=" << exp_sha16 << ")\n";
                        return false;
                    }
                }
                if (!r.load(resolved, ort_lib_path)) {
                    std::cerr << "[robotd] FAIL could not load ONNX policy '" << resolved << "'\n";
                    return false;
                }
                if (exp_obs_dim_f > 0.0f && r.obs_dim() != static_cast<size_t>(exp_obs_dim_f)) {
                    std::cerr << "[robotd] FAIL obs_dim mismatch on " << rel_path << "\n";
                    return false;
                }
                if (exp_act_dim_f > 0.0f && r.act_dim() != static_cast<size_t>(exp_act_dim_f)) {
                    std::cerr << "[robotd] FAIL act_dim mismatch on " << rel_path << "\n";
                    return false;
                }
                ++policies_checked;

                size_t vpos = 0;
                int policy_vecs = 0;
                while (true) {
                    const size_t ok = pblk.find("\"obs\"", vpos);
                    if (ok == std::string::npos) break;
                    const size_t ek = pblk.find("\"expected_action\"", ok);
                    if (ek == std::string::npos) break;
                    const size_t rb = pblk.find(']', ek);
                    if (rb == std::string::npos) break;
                    const std::string vblk = pblk.substr(ok, rb - ok + 1);
                    vpos = rb + 1;
                    std::vector<float> obs, exp;
                    if (!parse_float_array_from(vblk, "obs", obs) || !parse_float_array_from(vblk, "expected_action", exp)) {
                        std::cerr << "[robotd] FAIL malformed obs/expected_action vector on " << rel_path << "\n";
                        return false;
                    }
                    if (obs.size() != r.obs_dim() || exp.size() != r.act_dim()) {
                        std::cerr << "[robotd] FAIL vector dimension mismatch on " << rel_path
                                  << " (obs=" << obs.size() << "/" << r.obs_dim()
                                  << ", act=" << exp.size() << "/" << r.act_dim() << ")\n";
                        return false;
                    }
                    for (float v : obs) {
                        if (!std::isfinite(v)) {
                            std::cerr << "[robotd] FAIL non-finite obs value on " << rel_path << "\n";
                            return false;
                        }
                    }
                    std::vector<float> got(exp.size(), 0.0f);
                    r.infer(obs.data(), obs.size(), got.data(), got.size());
                    for (size_t j = 0; j < exp.size(); ++j) {
                        if (!update_abs_err(got[j], exp[j], max_onnx_err)) {
                            std::cerr << "[robotd] FAIL golden ONNX parity: non-finite action on " << rel_path << "\n";
                            return false;
                        }
                    }
                    ++policy_vecs;
                    ++vecs_checked;
                }
                if (policy_vecs == 0) {
                    std::cerr << "[robotd] FAIL policy '" << rel_path << "' has 0 golden vectors!\n";
                    return false;
                }
            }
            float exp_pol_count_f = 0.0f;
            const bool has_exp_pol_count = HardwareCalibrationData::parse_scalar_after_key(text, "expected_policy_count", exp_pol_count_f);
            if ((is_v3_schema || require_onnx) && !has_exp_pol_count) {
                std::cerr << "[robotd] FAIL missing mandatory \"expected_policy_count\" in golden JSON!\n";
                return false;
            }
            if (policies_checked == 0 || vecs_checked == 0 || !std::isfinite(max_onnx_err) || max_onnx_err > tol
                || (has_exp_pol_count && policies_checked != static_cast<int>(exp_pol_count_f))) {
                std::cerr << "[robotd] FAIL golden ONNX parity: policies=" << policies_checked
                          << (has_exp_pol_count ? (" (expected " + std::to_string(static_cast<int>(exp_pol_count_f)) + ")") : "")
                          << " vectors=" << vecs_checked << " max_err=" << max_onnx_err << "\n";
                return false;
            }
            std::cout << "[robotd] PASS golden ONNX parity (" << policies_checked << " policies, "
                      << vecs_checked << " vectors, sha256=OK, max_err=" << max_onnx_err << ")\n";
        }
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
