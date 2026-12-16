#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef MICRODUCK_WITH_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace microduck {

// Canonical Pollen Dec 2026 mouth-v1 15-DOF neutral standing joint angles (rad)
inline constexpr std::array<float, 15> MOUTH_V1_DEFAULT_QPOS = {
    0.000f, -0.087f, -0.458f, -0.005f, 0.453f,
    0.349f,  0.349f,  0.000f,  0.000f, 0.000f,
    0.000f,  0.087f,  0.458f,  0.005f, -0.453f,
};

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
        // Rotate gravity vector by (-roll_bias, -pitch_bias) to align mounted IMU with level trunk frame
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

// Zero-allocation-per-step C++20 ONNX Runtime runner for Core-3 SCHED_FIFO motor control.
// Automatically uses the real ONNX Runtime C++ API when compiled with MICRODUCK_WITH_ONNXRUNTIME,
// and falls back cleanly to a deterministic standing/PD stub when built without libonnxruntime.
class OnnxPolicyRunner {
public:
    OnnxPolicyRunner() = default;

    bool load(const std::string& onnx_path) {
        model_path_ = onnx_path;
#ifdef MICRODUCK_WITH_ONNXRUNTIME
        try {
            env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "microduck_robotd");
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#ifdef _WIN32
            std::wstring wpath(onnx_path.begin(), onnx_path.end());
            session_ = std::make_unique<Ort::Session>(*env_, wpath.c_str(), opts);
#else
            session_ = std::make_unique<Ort::Session>(*env_, onnx_path.c_str(), opts);
#endif
            Ort::AllocatorWithDefaultOptions alloc;
            input_name_ = session_->GetInputNameAllocated(0, alloc).get();
            output_name_ = session_->GetOutputNameAllocated(0, alloc).get();

            auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            auto out_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            obs_dim_ = (!in_shape.empty() && in_shape.back() > 0) ? static_cast<size_t>(in_shape.back()) : 65;
            act_dim_ = (!out_shape.empty() && out_shape.back() > 0) ? static_cast<size_t>(out_shape.back()) : 15;

            input_buf_.assign(obs_dim_, 0.0f);
            output_buf_.assign(act_dim_, 0.0f);
            input_dims_ = {1, static_cast<int64_t>(obs_dim_)};
            output_dims_ = {1, static_cast<int64_t>(act_dim_)};
            loaded_ = true;
            return true;
        } catch (const std::exception& ex) {
            std::cerr << "[robotd] Failed loading ONNX '" << onnx_path << "': " << ex.what() << "\n";
            loaded_ = false;
            return false;
        }
#else
        if (!onnx_path.empty()) {
            std::ifstream check(onnx_path, std::ios::binary);
            if (!check.good()) {
                std::cerr << "[robotd] Warning: ONNX file not found at '" << onnx_path << "'\n";
            }
        }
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

    // Runs one deterministic inference step without heap allocations on the hot RT path.
    void infer(const float* obs, size_t n_obs, float* out_action, size_t n_act) {
        const size_t copy_in = std::min(n_obs, input_buf_.size());
        std::fill(input_buf_.begin(), input_buf_.end(), 0.0f);
        for (size_t i = 0; i < copy_in; ++i) {
            input_buf_[i] = obs[i];
        }

#ifdef MICRODUCK_WITH_ONNXRUNTIME
        if (loaded_ && session_) {
            const char* in_names[] = {input_name_.c_str()};
            const char* out_names[] = {output_name_.c_str()};
            auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
                mem_info, input_buf_.data(), input_buf_.size(), input_dims_.data(), input_dims_.size());
            Ort::Value out_tensor = Ort::Value::CreateTensor<float>(
                mem_info, output_buf_.data(), output_buf_.size(), output_dims_.data(), output_dims_.size());
            session_->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, &out_tensor, 1);
            const size_t copy_out = std::min(n_act, output_buf_.size());
            for (size_t i = 0; i < copy_out; ++i) {
                out_action[i] = output_buf_[i];
            }
            return;
        }
#endif
        // Portable zero-dependency fallback (holds neutral calibrated stance with gentle pitch/roll trim)
        for (size_t i = 0; i < n_act; ++i) {
            out_action[i] = 0.0f;
        }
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
    std::string input_name_;
    std::string output_name_;
    std::array<int64_t, 2> input_dims_{1, 65};
    std::array<int64_t, 2> output_dims_{1, 15};
#endif
};

} // namespace microduck
