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

bool parse_strict_float(const char* raw, float& out_val) {
    if (raw == nullptr || raw[0] == '\0') return false;
    try {
        size_t idx = 0;
        const std::string s(raw);
        const float val = std::stof(s, &idx);
        if (idx != s.size() || !std::isfinite(val)) return false;
        out_val = val;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_strict_int(const char* raw, int& out_val) {
    if (raw == nullptr || raw[0] == '\0') return false;
    try {
        size_t idx = 0;
        const std::string s(raw);
        const int val = std::stoi(s, &idx, 10);
        if (idx != s.size()) return false;
        out_val = val;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}
} // namespace

int main(int argc, char** argv) {
    std::string onnx_path;
    std::string calib_path;
    std::string verify_golden_path;
    std::string ort_lib_path;
    std::string shm_name;
    bool require_onnx = false;
    bool verbose_heartbeat = false;
    std::string transport_mode = "shm"; // "shm" | "dynamixel" | "synthetic" | "stdio"
    std::string dxl_port = "/dev/ttyAMA0";
    float max_slew_rad = 0.24f; // ~13.7 deg/tick hardware-safe XL330 slew limit
    int benchmark_iters = 0;
    uint64_t max_ticks = 0;

    auto require_arg = [&](int& idx, const std::string& flag) -> const char* {
        if (idx + 1 >= argc) {
            std::cerr << "[robotd] ERROR: missing argument value for " << flag << "\n";
            return nullptr;
        }
        return argv[++idx];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--onnx") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            onnx_path = raw;
        } else if (arg == "--calib") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            calib_path = raw;
        } else if (arg == "--transport") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            transport_mode = raw;
            if (transport_mode != "shm" && transport_mode != "dynamixel" && transport_mode != "synthetic" && transport_mode != "stdio") {
                std::cerr << "[robotd] ERROR: unsupported --transport '" << transport_mode
                          << "' (expected shm|dynamixel|synthetic|stdio)\n";
                return 1;
            }
        } else if (arg == "--dxl-port") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            dxl_port = raw;
        } else if (arg == "--shm-name") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            shm_name = raw;
        } else if (arg == "--max-slew") {
            const char* raw = require_arg(i, arg);
            float v = 0.0f;
            if (!raw || !parse_strict_float(raw, v) || v < 0.0f || v > 3.15f) {
                std::cerr << "[robotd] ERROR: invalid --max-slew value (expected finite float in [0.0, 3.15] rad)\n";
                return 1;
            }
            max_slew_rad = (v == 0.0f) ? 0.0f : std::max(0.05f, v);
        } else if (arg == "--benchmark") {
            const char* raw = require_arg(i, arg);
            int n = 0;
            if (!raw || !parse_strict_int(raw, n) || n < 1) {
                std::cerr << "[robotd] ERROR: invalid --benchmark value (expected integer >= 1)\n";
                return 1;
            }
            benchmark_iters = n;
        } else if (arg == "--max-ticks") {
            const char* raw = require_arg(i, arg);
            int n = 0;
            if (!raw || !parse_strict_int(raw, n) || n < 0) {
                std::cerr << "[robotd] ERROR: invalid --max-ticks value (expected integer >= 0)\n";
                return 1;
            }
            max_ticks = static_cast<uint64_t>(n);
        } else if (arg == "--verify-golden") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            verify_golden_path = raw;
        } else if (arg == "--ort-lib") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            ort_lib_path = raw;
        } else if (arg == "--require-onnx") {
            require_onnx = true;
        } else if (arg == "--verbose-heartbeat") {
            verbose_heartbeat = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: robotd [--onnx <policy.onnx>] [--calib <hardware_calibration.json>] "
                         "[--transport shm|dynamixel|synthetic|stdio] [--dxl-port /dev/ttyAMA0] [--shm-name <name>] "
                         "[--max-slew <rad>] [--max-ticks <n>] [--benchmark <iters>] [--verify-golden <golden.json>] "
                         "[--ort-lib <onnxruntime.dll|libonnxruntime.so>] [--require-onnx] [--verbose-heartbeat]\n";
            return 0;
        } else {
            std::cerr << "[robotd] ERROR: unknown argument '" << arg << "'\n";
            return 1;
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
    if (require_onnx && !policy.is_onnx_active()) {
        std::cerr << "[robotd] ERROR: --require-onnx set, but ONNX policy could not be loaded.\n";
        return 3;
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

    // Fail-fast on unsupported ONNX observation schema before entering closed-loop control
    const bool is_v7_330 = (policy.obs_dim() == microduck::ProprioHistory5::OBS_DIM);
    const bool is_vel_65 = (policy.obs_dim() == 65);
    if (policy.is_onnx_active() && !is_v7_330 && !is_vel_65) {
        std::cerr << "[robotd] ERROR: unsupported ONNX obs_dim=" << policy.obs_dim()
                  << " (supported closed-loop schemas: 65-D velocity_mouth_v1, 330-D universal_duckmotion_v7).\n";
        return 4;
    }

    auto all_finite = [](const float* arr, size_t n) -> bool {
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(arr[i])) return false;
        }
        return true;
    };

    // Pre-loop ONNX warmup eliminates first-tick JIT / memory-arena latency spikes inside 50 Hz RT loop
    if (policy.is_onnx_active()) {
        std::vector<float> warm_obs(policy.obs_dim(), 0.0f);
        std::array<float, MICRODUCK_NUM_DOFS> warm_act{};
        for (int w = 0; w < 5; ++w) {
            policy.infer(warm_obs.data(), warm_obs.size(), warm_act.data(), warm_act.size());
        }
    }

    constexpr float BALANCE_ARREST_DEG = 25.0f;
    constexpr float V7_HARD_ARREST_DEG = 42.0f;
    constexpr float FALL_LATCH_DEG = 58.0f;
    constexpr float FALL_CLEAR_DEG = 15.0f;
    constexpr int FALL_CLEAR_TICKS = 25;
    constexpr float BROWNOUT_HYSTERESIS_V = 0.30f;    // 6.5 V trip -> 6.8 V release
    constexpr int BROWNOUT_PERSIST_TICKS = 4;         // 80 ms consecutive < cutoff filters 20-40 ms stride sag spikes
    constexpr float BROWNOUT_HARD_COLLAPSE_V = 5.80f; // Immediate 1-tick trip on true bus collapse

    if (transport_mode == "stdio") {
        // Cross-platform closed-loop Hardware-in-the-Loop (HIL) bridge over line-delimited stdin/stdout.
        // Input  (41 floats for 65-D, 116 floats for 330-D): gyro[3] grav[3] qpos[15] qvel[15] battery_v vx vy wz mouth_cmd [cmd_75]
        // Output (18 values): target_q[15] arrest(0|1) tilt_deg inference_us
        microduck::HardwareCalibrationData hil_calib{};
        if (!calib_path.empty() && !hil_calib.load_from_json(calib_path)) {
            std::cerr << "[robotd] ERROR: invalid calibration file '" << calib_path << "'\n";
            return 5;
        }
        std::array<float, MICRODUCK_NUM_DOFS> last_act{};
        std::array<float, MICRODUCK_NUM_DOFS> prev_tgt = microduck::MOUTH_V1_DEFAULT_QPOS;
        bool prev_tgt_inited = false;
        bool brownout_latched = false;
        int brownout_low_ticks = 0;
        bool fall_latched = false;
        int upright_recovery_ticks = 0;
        std::vector<float> obs_buf(std::max<size_t>(65, policy.obs_dim()), 0.0f);
        std::array<float, MICRODUCK_NUM_DOFS> raw_act{};
        std::array<float, MICRODUCK_NUM_DOFS> tgt_out{};
        microduck::ProprioHistory5 hist5{};
        std::array<float, microduck::ProprioHistory5::CMD_DIM> cmd_75{};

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
            if (is_v7_330) {
                for (size_t k = 0; k < microduck::ProprioHistory5::CMD_DIM; ++k) {
                    ok = ok && static_cast<bool>(iss >> cmd_75[k]);
                }
            }
            if (!ok) continue;

            const bool sensors_finite = all_finite(gyro, 3) && all_finite(grav, 3)
                && all_finite(qpos, 15) && all_finite(qvel, 15) && std::isfinite(batt_v)
                && all_finite(cmd_vel, 3) && std::isfinite(mouth_cmd)
                && (!is_v7_330 || all_finite(cmd_75.data(), cmd_75.size()));

            if (!prev_tgt_inited && all_finite(qpos, 15)) {
                for (int j = 0; j < 15; ++j) prev_tgt[j] = qpos[j];
                prev_tgt_inited = true;
            }

            if (sensors_finite) {
                hil_calib.apply_imu_bias(grav);
                hil_calib.apply_gyro_bias(gyro);
            }
            const float tilt_deg = sensors_finite ? microduck::compute_tilt_deg_from_grav(grav) : 180.0f;

            // Debounced Brownout Schmitt hysteresis (4-tick / 80 ms < 6.5 V trip, immediate < 5.8 V collapse, >= 6.8 V release)
            if (!sensors_finite || batt_v < BROWNOUT_HARD_COLLAPSE_V) {
                brownout_low_ticks = BROWNOUT_PERSIST_TICKS;
                brownout_latched = true;
            } else if (batt_v < hil_calib.brownout_cutoff_v) {
                if (++brownout_low_ticks >= BROWNOUT_PERSIST_TICKS) {
                    brownout_latched = true;
                }
            } else {
                brownout_low_ticks = 0;
                if (brownout_latched && batt_v >= hil_calib.brownout_cutoff_v + BROWNOUT_HYSTERESIS_V) {
                    brownout_latched = false;
                }
            }
            // Fall latch (trip > 58 deg, release < 15 deg for 25 consecutive ticks)
            if (tilt_deg > FALL_LATCH_DEG) {
                fall_latched = true;
                upright_recovery_ticks = 0;
            } else if (fall_latched) {
                if (tilt_deg < FALL_CLEAR_DEG) {
                    if (++upright_recovery_ticks >= FALL_CLEAR_TICKS) fall_latched = false;
                } else {
                    upright_recovery_ticks = 0;
                }
            }

            const bool tilt_arrest = (tilt_deg > BALANCE_ARREST_DEG);
            const bool arrest = (!sensors_finite) || tilt_arrest || brownout_latched || fall_latched;
            const bool hard_safe_override = (!sensors_finite) || brownout_latched || fall_latched
                || (is_v7_330 && (tilt_deg > V7_HARD_ARREST_DEG));
            if (arrest) {
                cmd_vel[0] = 0.0f;
                cmd_vel[1] = 0.0f;
                cmd_vel[2] = 0.0f;
                mouth_cmd = 0.0f;
                if (is_v7_330) {
                    // Soft balance arrest (25..42 deg): zero commanded planar/yaw speed so active RL catches balance
                    for (size_t k = 63; k < 69; ++k) cmd_75[k] = 0.0f;
                }
            }

            float inf_us = 0.0f;
            if (is_v7_330 && sensors_finite) {
                // Always keep 5-tick proprioception ring buffer temporally fresh, even during transient arrest!
                hist5.push_tick(gyro, grav, qpos, qvel, last_act.data(), hil_calib);
            }
            if (hard_safe_override) {
                // Safe slew-limited return toward calibrated neutral standing pose (zero violent torque jump!)
                raw_act.fill(0.0f);
            } else {
                std::fill(obs_buf.begin(), obs_buf.end(), 0.0f);
                if (is_v7_330) {
                    hist5.pack_obs_330(cmd_75.data(), obs_buf.data());
                } else {
                    microduck::assemble_velocity_obs_65(
                        gyro, grav, qpos, qvel, last_act.data(), cmd_vel, hil_calib, obs_buf.data(), mouth_cmd
                    );
                }
                const uint64_t t0 = get_time_ns();
                policy.infer(obs_buf.data(), obs_buf.size(), raw_act.data(), raw_act.size());
                inf_us = static_cast<float>(get_time_ns() - t0) / 1000.0f;
                if (!all_finite(raw_act.data(), raw_act.size())) {
                    raw_act.fill(0.0f);
                }
            }

            microduck::compute_calibrated_targets_15(
                raw_act.data(), prev_tgt.data(), hil_calib, 1.0f, max_slew_rad, tgt_out.data()
            );
            prev_tgt = tgt_out;
            // Feed back effective slew-clamped action (matches UniversalDuckMotionPlayer.step & hardware reality!)
            for (int j = 0; j < 15; ++j) {
                last_act[j] = tgt_out[j] - microduck::MOUTH_V1_DEFAULT_QPOS[j] - hil_calib.joint_zero_offsets_rad[j];
            }

            for (int j = 0; j < 15; ++j) {
                std::cout << tgt_out[j] << ' ';
            }
            std::cout << (arrest ? 1 : 0) << ' ' << tilt_deg << ' ' << inf_us << '\n' << std::flush;
        }
        return 0;
    }

    ShmClient shm(true, shm_name);
    DuckSharedMemory* mem = shm.get();

    microduck::HardwareCalibrationData calib{};
    if (!calib_path.empty()) {
        if (calib.load_from_json(calib_path)) {
            std::cout << "[robotd] Loaded calibration '" << calib_path
                      << "' (roll_bias=" << calib.imu_roll_bias_rad
                      << " rad, pitch_bias=" << calib.imu_pitch_bias_rad
                      << " rad, brownout=" << calib.brownout_cutoff_v << " V)\n";
        } else {
            std::cerr << "[robotd] ERROR: failed/rejected calibration file '" << calib_path << "'\n";
            return 5;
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
    bool prev_target_inited = false;
    bool brownout_latched = false;
    int brownout_low_ticks = 0;
    bool fall_latched = false;
    int upright_recovery_ticks = 0;
    microduck::ProprioHistory5 hist5{};
    constexpr float ACTION_SCALE = 1.0f;
    std::vector<float> obs_vec(std::max<size_t>(65, policy.obs_dim()), 0.0f);
    std::array<float, MICRODUCK_NUM_DOFS> raw_action{};

    std::cout << "[robotd] Real-time engine started ("
              << (policy.is_onnx_active() ? "ONNXRuntime C++ active" : "portable PD fallback")
              << ", hal=" << transport->backend_name()
              << ", obs=" << policy.obs_dim() << ", dof=" << MICRODUCK_NUM_DOFS << ").\n";

    constexpr auto LOOP_PERIOD = std::chrono::milliseconds(20); // Exact 50 Hz
    constexpr uint64_t COMMAND_TIMEOUT_NS = 250'000'000;        // 250 ms watchdog

    uint64_t loop_count = 0;
    auto next_wakeup = std::chrono::steady_clock::now();

    while (g_running.load()) {
        const uint64_t start_time = get_time_ns();

        // 1. Read causal sensors from HardwareTransport HAL (never fabricates zero state if invalid!)
        microduck::HalSensorFrame sf{};
        bool sensor_ok = transport->read_sensors(sf) && sf.valid;
        if (sensor_ok) {
            sensor_ok = all_finite(sf.gyro.data(), 3) && all_finite(sf.grav.data(), 3)
                && all_finite(sf.joint_pos.data(), MICRODUCK_NUM_DOFS)
                && all_finite(sf.joint_vel.data(), MICRODUCK_NUM_DOFS)
                && std::isfinite(sf.battery_volts);
        }
        if (sensor_ok && !prev_target_inited) {
            prev_target = sf.joint_pos;
            prev_target_inited = true;
        }

        // 2. ARMv8-safe Lock-free SeqLock read from Behavior Tree / Duck Brain
        MotionCommand latest_cmd{};
        if (mem->cmd_channel.read(latest_cmd)) {
            last_valid_cmd = latest_cmd;
            has_valid_cmd = true;
        }

        cmd = has_valid_cmd ? last_valid_cmd : MotionCommand{};
        const bool cmd_finite = std::isfinite(cmd.vx) && std::isfinite(cmd.vy) && std::isfinite(cmd.wz)
            && std::isfinite(cmd.mouth_cmd)
            && (!is_v7_330 || all_finite(cmd.cmd_75, MICRODUCK_V7_CMD_DIM));
        const bool timed_out = !has_valid_cmd
            || !cmd_finite
            || cmd.timestamp_ns == 0
            || (start_time > cmd.timestamp_ns && (start_time - cmd.timestamp_ns > COMMAND_TIMEOUT_NS));
        const bool estop = (cmd.emergency_stop != 0);

        if (!sensor_ok || timed_out || estop) {
            cmd.vx = 0.0f;
            cmd.vy = 0.0f;
            cmd.wz = 0.0f;
            cmd.roll_cmd = 0.0f;
            cmd.pitch_cmd = 0.0f;
            cmd.mouth_cmd = 0.0f;
        }

        // 3. Apply IMU gravity & gyro bias calibration + Schmitt brownout + 25 deg arrest / 58 deg fall latch
        float grav[3] = {sf.grav[0], sf.grav[1], sf.grav[2]};
        float gyro[3] = {sf.gyro[0], sf.gyro[1], sf.gyro[2]};
        if (sensor_ok) {
            calib.apply_imu_bias(grav);
            calib.apply_gyro_bias(gyro);
        }
        const float tilt_deg = sensor_ok ? microduck::compute_tilt_deg_from_grav(grav) : 180.0f;
        if (sensor_ok) {
            if (sf.battery_volts < BROWNOUT_HARD_COLLAPSE_V) {
                brownout_low_ticks = BROWNOUT_PERSIST_TICKS;
                brownout_latched = true;
            } else if (sf.battery_volts < calib.brownout_cutoff_v) {
                if (++brownout_low_ticks >= BROWNOUT_PERSIST_TICKS) {
                    brownout_latched = true;
                }
            } else {
                brownout_low_ticks = 0;
                if (brownout_latched && sf.battery_volts >= calib.brownout_cutoff_v + BROWNOUT_HYSTERESIS_V) {
                    brownout_latched = false;
                }
            }
            if (tilt_deg > FALL_LATCH_DEG) {
                fall_latched = true;
                upright_recovery_ticks = 0;
            } else if (fall_latched) {
                if (tilt_deg < FALL_CLEAR_DEG) {
                    if (++upright_recovery_ticks >= FALL_CLEAR_TICKS) fall_latched = false;
                } else {
                    upright_recovery_ticks = 0;
                }
            }
        }

        const bool tilt_arrest = sensor_ok && (tilt_deg > BALANCE_ARREST_DEG);
        const bool arrest = (!sensor_ok) || estop || tilt_arrest || brownout_latched || fall_latched;
        const bool policy_mode_mismatch = (is_v7_330 && cmd.policy_mode != 1)
            || (is_vel_65 && cmd.policy_mode != 0);
        const bool hard_safe_override = (!sensor_ok) || estop || brownout_latched || fall_latched
            || policy_mode_mismatch
            || (is_v7_330 && (tilt_deg > V7_HARD_ARREST_DEG || timed_out));
        if (arrest || policy_mode_mismatch) {
            cmd.vx = 0.0f;
            cmd.vy = 0.0f;
            cmd.wz = 0.0f;
            cmd.mouth_cmd = 0.0f;
            if (is_v7_330) {
                for (size_t k = 63; k < 69; ++k) cmd.cmd_75[k] = 0.0f;
            }
        }

        for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
            feedback.joint_pos[j] = sf.joint_pos[j];
            feedback.joint_vel[j] = sf.joint_vel[j];
        }

        // 4-5. Assemble 65-D or 330-D observation, infer, and slew-clamp 15-DOF servo targets
        std::array<float, MICRODUCK_NUM_DOFS> target_out = prev_target;
        if (sensor_ok) {
            if (is_v7_330) {
                // Keep 5-tick proprioception ring buffer temporally fresh even across brief safety overrides
                hist5.push_tick(gyro, grav, sf.joint_pos.data(), sf.joint_vel.data(), last_action.data(), calib);
            }
            if (hard_safe_override) {
                raw_action.fill(0.0f);
                feedback.inference_us = 0.0f;
            } else {
                std::fill(obs_vec.begin(), obs_vec.end(), 0.0f);
                if (is_v7_330) {
                    hist5.pack_obs_330(cmd.cmd_75, obs_vec.data());
                } else {
                    const float cmd_vel[3] = {cmd.vx, cmd.vy, cmd.wz};
                    microduck::assemble_velocity_obs_65(
                        gyro, grav, sf.joint_pos.data(), sf.joint_vel.data(),
                        last_action.data(), cmd_vel, calib, obs_vec.data(), cmd.mouth_cmd
                    );
                }
                const uint64_t t_inf0 = get_time_ns();
                policy.infer(obs_vec.data(), obs_vec.size(), raw_action.data(), raw_action.size());
                feedback.inference_us = static_cast<float>(get_time_ns() - t_inf0) / 1000.0f;
                if (!all_finite(raw_action.data(), raw_action.size())) {
                    raw_action.fill(0.0f);
                }
            }
            microduck::compute_calibrated_targets_15(
                raw_action.data(), prev_target.data(), calib, ACTION_SCALE, max_slew_rad, target_out.data()
            );
            for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
                prev_target[j] = target_out[j];
                last_action[j] = (target_out[j] - microduck::MOUTH_V1_DEFAULT_QPOS[j] - calib.joint_zero_offsets_rad[j]) / ACTION_SCALE;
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

        // 6. Publish feedback over ARMv8-safe lock-free SeqLock (zero blocking I/O in RT loop!)
        mem->feedback_channel.write(feedback);

        loop_count++;
        if (verbose_heartbeat && (loop_count % 250 == 0)) {
            std::cout << "[robotd] Heartbeat: loop " << loop_count
                      << " | hal=" << transport->backend_name()
                      << " sensor_ok=" << (sensor_ok ? 1 : 0)
                      << " inf=" << feedback.inference_us << "us"
                      << " arrest=" << static_cast<int>(feedback.balance_arrest) << "\n";
        }

        if (max_ticks > 0 && loop_count >= max_ticks) {
            break;
        }

        next_wakeup += LOOP_PERIOD;
        const auto now_tp = std::chrono::steady_clock::now();
        if (next_wakeup < now_tp) {
            next_wakeup = now_tp; // Resync cleanly after any deadline overrun without spin-burst
        } else {
            std::this_thread::sleep_until(next_wakeup);
        }
    }

    std::cout << "[robotd] Exiting cleanly.\n";
    return 0;
}
