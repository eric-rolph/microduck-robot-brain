// robotd_main.cpp - 50 Hz Core-3 SCHED_FIFO motor daemon with direct C++20 ONNX Runtime inference,
// explicit HardwareTransport HAL (ShmSimTransport / DynamixelTransport / SyntheticBenchmarkTransport),
// hardware calibration offsets, 250 ms command watchdog, 25-deg balance arrest, and XL330 slew clamp.
#include "hardware_transport.hpp"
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
#include <memory>
#include <string>
#include <thread>
#include <vector>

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
} // namespace

int main(int argc, char** argv) {
    std::string onnx_path;
    std::string calib_path;
    std::string verify_golden_path;
    std::string ort_lib_path;
    bool require_onnx = false;
    std::string transport_mode = "shm"; // "shm" | "dynamixel" | "synthetic"
    std::string dxl_port = "/dev/ttyAMA0";
    float max_slew_rad = 0.24f; // ~13.7 deg/tick hardware-safe XL330 slew limit
    int benchmark_iters = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--onnx" && i + 1 < argc) {
            onnx_path = argv[++i];
        } else if (arg == "--calib" && i + 1 < argc) {
            calib_path = argv[++i];
        } else if (arg == "--transport" && i + 1 < argc) {
            transport_mode = argv[++i];
        } else if (arg == "--dxl-port" && i + 1 < argc) {
            dxl_port = argv[++i];
        } else if (arg == "--max-slew" && i + 1 < argc) {
            max_slew_rad = std::max(0.05f, std::stof(argv[++i]));
        } else if (arg == "--benchmark" && i + 1 < argc) {
            benchmark_iters = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--verify-golden" && i + 1 < argc) {
            verify_golden_path = argv[++i];
        } else if (arg == "--ort-lib" && i + 1 < argc) {
            ort_lib_path = argv[++i];
        } else if (arg == "--require-onnx") {
            require_onnx = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: robotd [--onnx <policy.onnx>] [--calib <hardware_calibration.json>] "
                         "[--transport shm|dynamixel|synthetic|stdio] [--dxl-port /dev/ttyAMA0] "
                         "[--max-slew <rad>] [--benchmark <iters>] [--verify-golden <golden.json>] "
                         "[--ort-lib <onnxruntime.dll|libonnxruntime.so>] [--require-onnx]\n";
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

    if (!verify_golden_path.empty()) {
        return microduck::OnnxPolicyRunner::verify_golden_json(verify_golden_path, require_onnx, ort_lib_path) ? 0 : 1;
    }

    microduck::OnnxPolicyRunner policy;
    if (!onnx_path.empty()) {
        policy.load(onnx_path, ort_lib_path);
    }

    if (benchmark_iters > 0) {
        microduck::SyntheticBenchmarkTransport bench_hal(microduck::MOUTH_V1_DEFAULT_QPOS);
        microduck::HalSensorFrame sf{};
        bench_hal.read_sensors(sf);
        std::vector<float> obs(policy.obs_dim(), 0.0f);
        std::array<float, MICRODUCK_NUM_DOFS> act{};
        for (int w = 0; w < 50; ++w) {
            policy.infer(obs.data(), obs.size(), act.data(), act.size());
        }
        std::vector<double> lat_us;
        lat_us.reserve(static_cast<size_t>(benchmark_iters));
        double sum_us = 0.0;
        for (int k = 0; k < benchmark_iters; ++k) {
            const uint64_t tk0 = get_time_ns();
            policy.infer(obs.data(), obs.size(), act.data(), act.size());
            const double dt_us = static_cast<double>(get_time_ns() - tk0) / 1000.0;
            lat_us.push_back(dt_us);
            sum_us += dt_us;
        }
        std::sort(lat_us.begin(), lat_us.end());
        auto pct = [&](double q) -> double {
            const size_t idx = std::min(lat_us.size() - 1, static_cast<size_t>(q * static_cast<double>(lat_us.size() - 1)));
            return lat_us[idx];
        };
        const double mean_us = sum_us / static_cast<double>(benchmark_iters);
        std::cout << "[robotd] Benchmark (" << (policy.is_onnx_active() ? "ONNXRuntime" : "Stub")
                  << ", hal=" << bench_hal.backend_name()
                  << ", obs=" << policy.obs_dim() << " -> act=" << policy.act_dim() << "): "
                  << "mean=" << mean_us << " us/step (" << (1e6 / std::max(1e-3, mean_us)) << " Hz)"
                  << " | p50=" << pct(0.50) << " us | p95=" << pct(0.95) << " us | p99=" << pct(0.99) << " us\n";
        return 0;
    }

    if (transport_mode == "stdio") {
        // Cross-platform closed-loop Hardware-in-the-Loop (HIL) bridge over line-delimited stdin/stdout.
        // Input  (41 floats): gyro[3] grav[3] qpos[15] qvel[15] battery_v vx vy wz mouth_cmd
        // Output (18 values): target_q[15] arrest(0|1) tilt_deg inference_us
        microduck::HardwareCalibrationData hil_calib{};
        if (!calib_path.empty()) {
            hil_calib.load_from_json(calib_path);
        }
        if (require_onnx && !policy.is_onnx_active()) {
            std::cerr << "[robotd] ERROR: --require-onnx set in stdio HIL mode, but ONNX policy is not loaded.\n";
            return 3;
        }
        std::array<float, MICRODUCK_NUM_DOFS> last_act{};
        std::array<float, MICRODUCK_NUM_DOFS> prev_tgt = microduck::MOUTH_V1_DEFAULT_QPOS;
        std::vector<float> obs_buf(std::max<size_t>(65, policy.obs_dim()), 0.0f);
        std::array<float, MICRODUCK_NUM_DOFS> raw_act{};
        std::array<float, MICRODUCK_NUM_DOFS> tgt_out{};
        constexpr float HIL_ARREST_DEG = 25.0f;

        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            float gyro[3]{}, grav[3]{}, qpos[15]{}, qvel[15]{}, batt_v = 7.4f, cmd_vel[3]{}, mouth_cmd = 0.0f;
            bool ok = true;
            for (int k = 0; k < 3; ++k) ok = ok && static_cast<bool>(iss >> gyro[k]);
            for (int k = 0; k < 3; ++k) ok = ok && static_cast<bool>(iss >> grav[k]);
            for (int j = 0; j < 15; ++j) ok = ok && static_cast<bool>(iss >> qpos[j]);
            for (int j = 0; j < 15; ++j) ok = ok && static_cast<bool>(iss >> qvel[j]);
            ok = ok && static_cast<bool>(iss >> batt_v >> cmd_vel[0] >> cmd_vel[1] >> cmd_vel[2] >> mouth_cmd);
            if (!ok) continue;

            hil_calib.apply_imu_bias(grav);
            hil_calib.apply_gyro_bias(gyro);
            const float tilt_deg = microduck::compute_tilt_deg_from_grav(grav);
            const bool arrest = (tilt_deg > HIL_ARREST_DEG) || (batt_v < hil_calib.brownout_cutoff_v);
            if (arrest) {
                cmd_vel[0] = 0.0f;
                cmd_vel[1] = 0.0f;
                cmd_vel[2] = 0.0f;
            }

            std::fill(obs_buf.begin(), obs_buf.end(), 0.0f);
            microduck::assemble_velocity_obs_65(
                gyro, grav, qpos, qvel, last_act.data(), cmd_vel, hil_calib, obs_buf.data(), mouth_cmd
            );
            const uint64_t t0 = get_time_ns();
            policy.infer(obs_buf.data(), obs_buf.size(), raw_act.data(), raw_act.size());
            const float inf_us = static_cast<float>(get_time_ns() - t0) / 1000.0f;

            microduck::compute_calibrated_targets_15(
                raw_act.data(), prev_tgt.data(), hil_calib, 1.0f, max_slew_rad, tgt_out.data()
            );
            prev_tgt = tgt_out;
            last_act = raw_act;

            for (int j = 0; j < 15; ++j) {
                std::cout << tgt_out[j] << ' ';
            }
            std::cout << (arrest ? 1 : 0) << ' ' << tilt_deg << ' ' << inf_us << '\n' << std::flush;
        }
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

    std::unique_ptr<microduck::HardwareTransport> transport;
    if (transport_mode == "dynamixel") {
        auto dxl = std::make_unique<microduck::DynamixelTransport>(dxl_port, 1000000);
        if (!dxl->open()) {
            std::cerr << "[robotd] ERROR: DynamixelTransport failed to open '" << dxl_port
                      << "'. Refusing to run with fabricated zero sensors; connect CM4 bus or use "
                         "--transport shm for MuJoCo HIL.\n";
            return 2;
        }
        transport = std::move(dxl);
    } else if (transport_mode == "synthetic") {
        transport = std::make_unique<microduck::SyntheticBenchmarkTransport>(microduck::MOUTH_V1_DEFAULT_QPOS);
    } else {
        transport = std::make_unique<microduck::ShmSimTransport>(mem);
    }

    MotionCommand cmd{};
    MotionCommand last_valid_cmd{};
    bool has_valid_cmd = false;
    RobotFeedback feedback{};

    std::array<float, MICRODUCK_NUM_DOFS> last_action{};
    std::array<float, MICRODUCK_NUM_DOFS> prev_target = microduck::MOUTH_V1_DEFAULT_QPOS;
    constexpr float ACTION_SCALE = 1.0f;
    std::vector<float> obs_vec(std::max<size_t>(65, policy.obs_dim()), 0.0f);
    std::array<float, MICRODUCK_NUM_DOFS> raw_action{};

    std::cout << "[robotd] Real-time engine started ("
              << (policy.is_onnx_active() ? "ONNXRuntime C++ active" : "portable PD fallback")
              << ", hal=" << transport->backend_name()
              << ", obs=" << policy.obs_dim() << ", dof=" << MICRODUCK_NUM_DOFS << ").\n";

    constexpr uint64_t LOOP_PERIOD_NS = 20'000'000;      // 50 Hz (20 ms)
    constexpr uint64_t COMMAND_TIMEOUT_NS = 250'000'000; // 250 ms watchdog
    constexpr float BALANCE_ARREST_DEG = 25.0f;

    uint64_t loop_count = 0;

    while (g_running.load()) {
        const uint64_t start_time = get_time_ns();

        // 1. Read causal sensors from HardwareTransport HAL (never fabricates zero state if invalid!)
        microduck::HalSensorFrame sf{};
        const bool sensor_ok = transport->read_sensors(sf) && sf.valid;

        // 2. Lock-free SeqLock read from Behavior Tree / Duck Brain
        MotionCommand latest_cmd{};
        if (mem->cmd_channel.read(latest_cmd)) {
            last_valid_cmd = latest_cmd;
            has_valid_cmd = true;
        }

        cmd = has_valid_cmd ? last_valid_cmd : MotionCommand{};
        const bool timed_out = !has_valid_cmd
            || cmd.timestamp_ns == 0
            || (start_time > cmd.timestamp_ns && (start_time - cmd.timestamp_ns > COMMAND_TIMEOUT_NS));

        if (!sensor_ok || timed_out || cmd.emergency_stop) {
            cmd.vx = 0.0f;
            cmd.vy = 0.0f;
            cmd.wz = 0.0f;
            cmd.roll_cmd = 0.0f;
            cmd.pitch_cmd = 0.0f;
        }

        // 3. Apply IMU gravity & gyro bias calibration + check 25-deg near-fall balance arrest
        float grav[3] = {sf.grav[0], sf.grav[1], sf.grav[2]};
        float gyro[3] = {sf.gyro[0], sf.gyro[1], sf.gyro[2]};
        calib.apply_imu_bias(grav);
        calib.apply_gyro_bias(gyro);
        const float tilt_deg = sensor_ok ? microduck::compute_tilt_deg_from_grav(grav) : 0.0f;
        const bool arrest = (!sensor_ok) || (tilt_deg > BALANCE_ARREST_DEG) || (sf.battery_volts < calib.brownout_cutoff_v);
        if (arrest) {
            cmd.vx = 0.0f;
            cmd.vy = 0.0f;
            cmd.wz = 0.0f;
        }

        // 4. Assemble canonical 65-D mouth-v1 observation vector using the golden-verified helper
        std::fill(obs_vec.begin(), obs_vec.end(), 0.0f);
        const float cmd_vel[3] = {cmd.vx, cmd.vy, cmd.wz};
        microduck::assemble_velocity_obs_65(
            gyro, grav, sf.joint_pos.data(), sf.joint_vel.data(),
            last_action.data(), cmd_vel, calib, obs_vec.data(), cmd.mouth_cmd
        );
        for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
            feedback.joint_pos[j] = sf.joint_pos[j];
            feedback.joint_vel[j] = sf.joint_vel[j];
        }

        // 5. Infer & compute calibrated, slew-clamped 15-DOF servo targets only when sensor_ok is true
        std::array<float, MICRODUCK_NUM_DOFS> target_out = prev_target;
        if (sensor_ok) {
            const uint64_t t_inf0 = get_time_ns();
            policy.infer(obs_vec.data(), obs_vec.size(), raw_action.data(), raw_action.size());
            feedback.inference_us = static_cast<float>(get_time_ns() - t_inf0) / 1000.0f;
            microduck::compute_calibrated_targets_15(
                raw_action.data(), prev_target.data(), calib, ACTION_SCALE, max_slew_rad, target_out.data()
            );
            for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
                prev_target[j] = target_out[j];
                last_action[j] = raw_action[j];
                feedback.joint_target[j] = prev_target[j];
            }
            transport->write_targets(target_out);
        } else {
            feedback.inference_us = 0.0f;
            for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
                feedback.joint_target[j] = prev_target[j];
            }
        }

        feedback.projected_gravity[0] = grav[0];
        feedback.projected_gravity[1] = grav[1];
        feedback.projected_gravity[2] = grav[2];
        feedback.base_ang_vel[0] = gyro[0];
        feedback.base_ang_vel[1] = gyro[1];
        feedback.base_ang_vel[2] = gyro[2];
        feedback.battery_volts = sf.battery_volts;
        feedback.balance_arrest = arrest ? 1 : 0;
        feedback.stability_state = arrest ? 2 : 0;
        feedback.roughness_state = 0;
        feedback.timestamp_ns = get_time_ns();

        // 6. Publish feedback over lock-free SeqLock
        mem->feedback_channel.write(feedback);

        loop_count++;
        if (loop_count % 250 == 0) {
            std::cout << "[robotd] Heartbeat: loop " << loop_count
                      << " | hal=" << transport->backend_name()
                      << " sensor_ok=" << (sensor_ok ? 1 : 0)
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
