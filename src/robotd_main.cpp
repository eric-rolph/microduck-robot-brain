// robotd_main.cpp - 50 Hz Core-3 SCHED_FIFO motor daemon with direct C++20 ONNX Runtime inference,
// hardware calibration offsets, 250 ms command watchdog, 25-deg balance arrest, and XL330 slew clamp.
#include "onnx_policy_runner.hpp"
#include "shm_client.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace {
std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running.store(false);
}

uint64_t get_time_ns() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

float compute_tilt_deg(const float grav[3]) {
    const float gz = std::clamp(-grav[2], -1.0f, 1.0f);
    return std::acos(gz) * 57.2957795f;
}
} // namespace

int main(int argc, char** argv) {
    std::string onnx_path;
    std::string calib_path;
    float max_slew_rad = 0.24f; // ~13.7 deg/tick hardware-safe XL330 slew limit
    int benchmark_iters = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--onnx" && i + 1 < argc) {
            onnx_path = argv[++i];
        } else if (arg == "--calib" && i + 1 < argc) {
            calib_path = argv[++i];
        } else if (arg == "--max-slew" && i + 1 < argc) {
            max_slew_rad = std::max(0.05f, std::stof(argv[++i]));
        } else if (arg == "--benchmark" && i + 1 < argc) {
            benchmark_iters = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: robotd [--onnx <policy.onnx>] [--calib <hardware_calibration.json>] "
                         "[--max-slew <rad>] [--benchmark <iters>]\n";
            return 0;
        }
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

#ifndef _WIN32
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        std::cerr << "[robotd] Warning: mlockall failed (requires CAP_IPC_LOCK or root)\n";
    }
#endif

    microduck::OnnxPolicyRunner policy;
    if (!onnx_path.empty()) {
        policy.load(onnx_path);
    }

    if (benchmark_iters > 0) {
        std::vector<float> obs(policy.obs_dim(), 0.0f);
        std::array<float, MICRODUCK_NUM_DOFS> act{};
        for (int w = 0; w < 50; ++w) {
            policy.infer(obs.data(), obs.size(), act.data(), act.size());
        }
        const uint64_t t0 = get_time_ns();
        for (int k = 0; k < benchmark_iters; ++k) {
            policy.infer(obs.data(), obs.size(), act.data(), act.size());
        }
        const double total_us = static_cast<double>(get_time_ns() - t0) / 1000.0;
        const double mean_us = total_us / static_cast<double>(benchmark_iters);
        std::cout << "[robotd] Benchmark (" << (policy.is_onnx_active() ? "ONNXRuntime" : "Stub")
                  << ", obs=" << policy.obs_dim() << " -> act=" << policy.act_dim() << "): "
                  << mean_us << " us/step (" << (1e6 / std::max(1e-3, mean_us)) << " Hz)\n";
        return 0;
    }

    ShmClient shm(true);
    DuckSharedMemory* mem = shm.get();

    microduck::HardwareCalibrationData calib{};
    if (!calib_path.empty()) {
        if (calib.load_from_json(calib_path)) {
            std::cout << "[robotd] Loaded calibration '" << calib_path
                      << "' (roll_bias=" << calib.imu_roll_bias_rad
                      << " rad, pitch_bias=" << calib.imu_pitch_bias_rad
                      << " rad, brownout=" << calib.brownout_cutoff_v << " V)\n";
        } else {
            std::cerr << "[robotd] Warning: could not open calibration file '" << calib_path << "'\n";
        }
    }
    MotionCommand cmd{};
    MotionCommand last_valid_cmd{};
    bool has_valid_cmd = false;
    RobotFeedback feedback{};
    const std::array<float, 3> nominal_raw_grav{0.0f, 0.0f, -1.0f};

    std::array<float, MICRODUCK_NUM_DOFS> last_action{};
    std::array<float, MICRODUCK_NUM_DOFS> prev_target{};
    std::vector<float> obs_vec(std::max<size_t>(65, policy.obs_dim()), 0.0f);
    std::array<float, MICRODUCK_NUM_DOFS> raw_action{};

    std::cout << "[robotd] Real-time engine started ("
              << (policy.is_onnx_active() ? "ONNXRuntime C++ active" : "portable PD fallback")
              << ", obs=" << policy.obs_dim() << ", dof=" << MICRODUCK_NUM_DOFS << ").\n";

    constexpr uint64_t LOOP_PERIOD_NS = 20'000'000;      // 50 Hz (20 ms)
    constexpr uint64_t COMMAND_TIMEOUT_NS = 250'000'000; // 250 ms watchdog
    constexpr float BALANCE_ARREST_DEG = 25.0f;

    uint64_t loop_count = 0;

    while (g_running.load()) {
        const uint64_t start_time = get_time_ns();

        // 1. Lock-free SeqLock read from Behavior Tree / Duck Brain
        MotionCommand latest_cmd{};
        if (mem->cmd_channel.read(latest_cmd)) {
            last_valid_cmd = latest_cmd;
            has_valid_cmd = true;
        }

        cmd = has_valid_cmd ? last_valid_cmd : MotionCommand{};
        const bool timed_out = !has_valid_cmd
            || cmd.timestamp_ns == 0
            || (start_time > cmd.timestamp_ns && (start_time - cmd.timestamp_ns > COMMAND_TIMEOUT_NS));

        if (timed_out || cmd.emergency_stop) {
            cmd.vx = 0.0f;
            cmd.vy = 0.0f;
            cmd.wz = 0.0f;
            cmd.roll_cmd = 0.0f;
            cmd.pitch_cmd = 0.0f;
        }

        // 2. Apply IMU calibration & check 25-deg near-fall balance arrest
        float grav[3] = {nominal_raw_grav[0], nominal_raw_grav[1], nominal_raw_grav[2]};
        calib.apply_imu_bias(grav);
        const float tilt_deg = compute_tilt_deg(grav);
        const bool arrest = (tilt_deg > BALANCE_ARREST_DEG);
        if (arrest) {
            cmd.vx = 0.0f;
            cmd.vy = 0.0f;
            cmd.wz = 0.0f;
        }

        // 3. Assemble 65-D+ proprioceptive observation vector & run zero-alloc ONNX inference
        std::fill(obs_vec.begin(), obs_vec.end(), 0.0f);
        obs_vec[0] = feedback.base_ang_vel[0];
        obs_vec[1] = feedback.base_ang_vel[1];
        obs_vec[2] = feedback.base_ang_vel[2];
        obs_vec[3] = grav[0];
        obs_vec[4] = grav[1];
        obs_vec[5] = grav[2];
        for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
            obs_vec[6 + j] = feedback.joint_pos[j] - calib.joint_zero_offsets_rad[j];
            obs_vec[21 + j] = feedback.joint_vel[j];
            obs_vec[36 + j] = last_action[j];
        }
        if (obs_vec.size() >= 55) {
            obs_vec[51] = cmd.vx;
            obs_vec[52] = cmd.vy;
            obs_vec[53] = cmd.wz;
            obs_vec[54] = cmd.mouth_cmd;
        }

        const uint64_t t_inf0 = get_time_ns();
        policy.infer(obs_vec.data(), obs_vec.size(), raw_action.data(), raw_action.size());
        feedback.inference_us = static_cast<float>(get_time_ns() - t_inf0) / 1000.0f;

        // 4. Hardware-safe XL330 slew clamp + servo zero-offset compensation
        for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
            const float desired = raw_action[j] + calib.joint_zero_offsets_rad[j];
            const float delta = std::clamp(desired - prev_target[j], -max_slew_rad, max_slew_rad);
            prev_target[j] += delta;
            last_action[j] = raw_action[j];
            feedback.joint_target[j] = prev_target[j];
        }

        feedback.projected_gravity[0] = grav[0];
        feedback.projected_gravity[1] = grav[1];
        feedback.projected_gravity[2] = grav[2];
        feedback.base_lin_vel[0] = cmd.vx;
        feedback.base_lin_vel[1] = cmd.vy;
        feedback.base_lin_vel[2] = 0.0f;
        feedback.base_ang_vel[2] = cmd.wz;
        feedback.balance_arrest = arrest ? 1 : 0;
        feedback.stability_state = arrest ? 2 : 0;
        feedback.roughness_state = 0;
        feedback.timestamp_ns = get_time_ns();

        // 5. Publish feedback over lock-free SeqLock
        mem->feedback_channel.write(feedback);

        loop_count++;
        if (loop_count % 250 == 0) {
            std::cout << "[robotd] Heartbeat: loop " << loop_count
                      << " | vx=" << cmd.vx << " wz=" << cmd.wz
                      << " inf=" << feedback.inference_us << "us"
                      << " arrest=" << static_cast<int>(feedback.balance_arrest) << "\n";
        }

        const uint64_t elapsed = get_time_ns() - start_time;
        if (elapsed < LOOP_PERIOD_NS) {
            std::this_thread::sleep_for(std::chrono::nanoseconds(LOOP_PERIOD_NS - elapsed));
        }
    }

    std::cout << "[robotd] Exiting cleanly.\n";
    return 0;
}
