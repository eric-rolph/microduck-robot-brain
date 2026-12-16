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

// Compute tilt angle in degrees from body-frame projected unit gravity.
inline float compute_tilt_deg_from_grav(const float grav[3]) {
    const float gz = std::clamp(-grav[2], -1.0f, 1.0f);
    return std::acos(gz) * 57.2957795f;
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

        parse_scalar_after_key(text, "imu_roll_bias_rad", imu_roll_bias_rad);
        parse_scalar_after_key(text, "imu_pitch_bias_rad", imu_pitch_bias_rad);
        parse_scalar_after_key(text, "brownout_cutoff_v", brownout_cutoff_v);

        auto parse_array = [&](const std::string& key, float* dst, size_t max_n) {
            const std::string arr_key = "\"" + key + "\"";
            const size_t kpos = text.find(arr_key);
            if (kpos == std::string::npos) return;
            const size_t lb = text.find('[', kpos + arr_key.size());
            const size_t rb = (lb != std::string::npos) ? text.find(']', lb + 1) : std::string::npos;
            if (lb == std::string::npos || rb == std::string::npos || rb <= lb) return;
            const char* cur = text.c_str() + lb + 1;
            const char* end = text.c_str() + rb;
            size_t idx = 0;
            while (cur < end && idx < max_n) {
                while (cur < end && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) {
                    ++cur;
                }
                if (cur >= end) break;
                char* next = nullptr;
                const float val = std::strtof(cur, &next);
                if (next == cur) break;
                dst[idx++] = val;
                cur = next;
            }
        };
        parse_array("joint_zero_offsets_rad", joint_zero_offsets_rad.data(), joint_zero_offsets_rad.size());
        parse_array("imu_gyro_bias_rad_s", imu_gyro_bias_rad_s.data(), imu_gyro_bias_rad_s.size());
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
        if (!explicit_lib_path.empty()) candidates.push_back(explicit_lib_path);
        if (const char* env_p = std::getenv("MICRODUCK_ORT_LIB"); env_p && env_p[0] != '\0') {
            candidates.emplace_back(env_p);
        }
#ifdef _WIN32
        auto utf8_to_wide = [](const std::string& s) -> std::wstring {
            if (s.empty()) return {};
            const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
            if (n <= 0) return std::wstring(s.begin(), s.end());
            std::wstring w(static_cast<size_t>(n), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), n);
            return w;
        };
        auto resolve_api = [](const OrtApiBase* base) -> const OrtApi* {
            const uint32_t versions[] = {ORT_API_VERSION, 20u, 19u, 18u, 17u};
            for (uint32_t v : versions) {
                if (v > ORT_API_VERSION) continue;
                if (const OrtApi* api = base->GetApi(v)) return api;
            }
            return nullptr;
        };
        candidates.push_back("onnxruntime.dll");
        for (const auto& cand : candidates) {
            std::wstring wcand = utf8_to_wide(cand);
            HMODULE h = LoadLibraryW(wcand.c_str());
            if (!h) continue;
            using GetApiBaseFn = const OrtApiBase* (ORT_API_CALL*)();
            auto fn = reinterpret_cast<GetApiBaseFn>(GetProcAddress(h, "OrtGetApiBase"));
            if (!fn) continue;
            const OrtApiBase* base = fn();
            if (!base) continue;
            const OrtApi* api = resolve_api(base);
            if (!api) continue;
            Ort::InitApi(api);
            s_ort_ready = true;
            return true;
        }
#else
        auto resolve_api = [](const OrtApiBase* base) -> const OrtApi* {
            const uint32_t versions[] = {ORT_API_VERSION, 20u, 19u, 18u, 17u};
            for (uint32_t v : versions) {
                if (v > ORT_API_VERSION) continue;
                if (const OrtApi* api = base->GetApi(v)) return api;
            }
            return nullptr;
        };
        candidates.push_back("libonnxruntime.so");
        candidates.push_back("/usr/local/lib/libonnxruntime.so");
        candidates.push_back("/opt/onnxruntime/lib/libonnxruntime.so");
        for (const auto& cand : candidates) {
            void* h = dlopen(cand.c_str(), RTLD_NOW | RTLD_GLOBAL);
            if (!h) continue;
            using GetApiBaseFn = const OrtApiBase* (*)();
            auto fn = reinterpret_cast<GetApiBaseFn>(dlsym(h, "OrtGetApiBase"));
            if (!fn) continue;
            const OrtApiBase* base = fn();
            if (!base) continue;
            const OrtApi* api = resolve_api(base);
            if (!api) continue;
            Ort::InitApi(api);
            s_ort_ready = true;
            return true;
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

    bool load(const std::string& onnx_path, const std::string& ort_lib_path = "") {
        model_path_ = onnx_path;
#ifdef MICRODUCK_WITH_ONNXRUNTIME
        if (!init_ort_runtime(ort_lib_path)) {
            std::cerr << "[robotd] Failed to initialize ONNX Runtime shared library (pass --ort-lib <path>).\n";
            loaded_ = false;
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
            input_name_ = session_->GetInputNameAllocated(0, alloc).get();
            output_name_ = session_->GetOutputNameAllocated(0, alloc).get();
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
            loaded_ = false;
            return false;
        }
#else
        (void)ort_lib_path;
        obs_dim_ = 65;
        act_dim_ = 15;
        input_buf_.assign(obs_dim_, 0.0f);
        output_buf_.assign(act_dim_, 0.0f);
        loaded_ = false;
        return false;
#endif
    }

    bool is_onnx_active() const { return loaded_; }
    size_t obs_dim() const { return obs_dim_; }
    size_t act_dim() const { return act_dim_; }

    void infer(const float* obs, size_t n_obs, float* out_action, size_t n_act) {
        const size_t copy_in = std::min(n_obs, input_buf_.size());
        std::fill(input_buf_.begin(), input_buf_.end(), 0.0f);
        for (size_t i = 0; i < copy_in; ++i) {
            input_buf_[i] = obs[i];
        }

#ifdef MICRODUCK_WITH_ONNXRUNTIME
        if (loaded_ && session_ && in_tensor_ && out_tensor_ && run_opts_) {
            session_->Run(*run_opts_, in_names_.data(), in_tensor_.get(), 1, out_names_.data(), out_tensor_.get(), 1);
            const size_t copy_out = std::min(n_act, output_buf_.size());
            for (size_t i = 0; i < copy_out; ++i) {
                out_action[i] = output_buf_[i];
            }
            return;
        }
#endif
        for (size_t i = 0; i < n_act; ++i) {
            out_action[i] = 0.0f;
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
            const size_t e2e_end = (pol_pos != std::string::npos && pol_pos > e2e_pos) ? pol_pos : text.size();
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
                assemble_velocity_obs_65(w_cal, g_cal, qpos.data(), qvel.data(), last_act.data(), cmd3.data(), cal, obs65);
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

        // 3. Native C++ ONNX Runtime policy inference vectors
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

                OnnxPolicyRunner r;
                const std::string resolved = resolve_model_path(rel_path);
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
            if (policies_checked == 0 || vecs_checked == 0 || !std::isfinite(max_onnx_err) || max_onnx_err > tol) {
                std::cerr << "[robotd] FAIL golden ONNX parity: policies=" << policies_checked
                          << " vectors=" << vecs_checked << " max_err=" << max_onnx_err << "\n";
                return false;
            }
            std::cout << "[robotd] PASS golden ONNX parity (" << policies_checked << " policies, "
                      << vecs_checked << " vectors, max_err=" << max_onnx_err << ")\n";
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
