// robotd_main.cpp - Hardened 50 Hz Core-3 SCHED_FIFO motor daemon with C++20 ONNX Runtime inference,
// 3-tier SafetySupervisor (SOFT_ARREST -> DAMPED_STAND -> LIMP_TORQUE_OFF), hard XL330 joint limits,
// multi-policy cosine cross-fade blending, Protocol 2.0 DynamixelTransport HAL, --preflight bench self-test,
// lock-free 512-tick black-box FlightRecorder, and zero blocking I/O inside the RT loop.
#include "flight_recorder.hpp"
#include "hardware_transport.hpp"
#include "onnx_policy_runner.hpp"
#include "safety_controller.hpp"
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
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {
std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running.store(false);
}

uint64_t get_time_ns() noexcept {
#ifndef _WIN32
    timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(ts.tv_nsec);
#else
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
#endif
}

#ifndef _WIN32
void configure_linux_rt_thread(int cpu_core, int rt_prio) noexcept {
    // Pre-fault 64 KiB stack before entering SCHED_FIFO loop to prevent runtime page faults
    volatile uint8_t stack_prefault[65536];
    for (size_t i = 0; i < sizeof(stack_prefault); i += 4096) {
        stack_prefault[i] = 0;
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_core, &cpuset);
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);

    sched_param sp{};
    sp.sched_priority = rt_prio;
    (void)::sched_setscheduler(0, SCHED_FIFO, &sp);
}

void sd_notify_raw(const char* msg) noexcept {
    const std::string sock_path = microduck::get_env_safe("NOTIFY_SOCKET");
    if (sock_path.empty() || !msg) return;
    int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path[0] == '@') {
        addr.sun_path[0] = '\0';
        std::strncpy(addr.sun_path + 1, sock_path.c_str() + 1, sizeof(addr.sun_path) - 2);
    } else {
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    }
    (void)::sendto(fd, msg, std::strlen(msg), MSG_NOSIGNAL, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    ::close(fd);
}
#endif

bool all_finite(const float* arr, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(arr[i])) return false;
    }
    return true;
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
    std::string v7_onnx_path;
    std::string calib_path;
    std::string verify_golden_path;
    std::string ort_lib_path;
    std::string shm_name;
    std::string flight_log_path;
    bool require_onnx = false;
    bool verbose_heartbeat = false;
    bool preflight_only = false;
    std::string transport_mode = "shm"; // "shm" | "dynamixel" | "pollen_sock" | "synthetic" | "stdio"
    std::string dxl_port = "/dev/ttyAMA0";
    std::string pollen_sock = "/run/robotd.sock";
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
        } else if (arg == "--v7-onnx") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            v7_onnx_path = raw;
        } else if (arg == "--calib") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            calib_path = raw;
        } else if (arg == "--transport") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            transport_mode = raw;
            if (transport_mode != "shm" && transport_mode != "dynamixel" && transport_mode != "pollen_sock"
                && transport_mode != "synthetic" && transport_mode != "stdio") {
                std::cerr << "[robotd] ERROR: unsupported --transport '" << transport_mode
                          << "' (expected shm|dynamixel|pollen_sock|synthetic|stdio)\n";
                return 1;
            }
        } else if (arg == "--dxl-port") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            dxl_port = raw;
        } else if (arg == "--pollen-sock") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            pollen_sock = raw;
        } else if (arg == "--shm-name") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            shm_name = raw;
        } else if (arg == "--flight-log") {
            const char* raw = require_arg(i, arg);
            if (!raw) return 1;
            flight_log_path = raw;
        } else if (arg == "--max-slew") {
            const char* raw = require_arg(i, arg);
            float v = 0.0f;
            if (!raw || !parse_strict_float(raw, v) || v < microduck::MIN_SAFE_SLEW_RAD || v > microduck::MAX_SAFE_SLEW_RAD) {
                std::cerr << "[robotd] ERROR: invalid --max-slew value (expected finite float within ["
                          << microduck::MIN_SAFE_SLEW_RAD << ", " << microduck::MAX_SAFE_SLEW_RAD
                          << "] rad/tick)\n";
                return 1;
            }
            max_slew_rad = v;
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
        } else if (arg == "--preflight") {
            preflight_only = true;
        } else if (arg == "--verbose-heartbeat") {
            verbose_heartbeat = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: robotd [--onnx <policy.onnx>] [--v7-onnx <v7_330d.onnx>] [--calib <hardware_calibration.json>] "
                         "[--transport shm|dynamixel|pollen_sock|synthetic|stdio] [--dxl-port /dev/ttyAMA0] [--shm-name <name>] "
                         "[--flight-log <out.csv>] [--max-slew <0.05..0.55>] [--max-ticks <n>] [--benchmark <iters>] "
                         "[--preflight] [--verify-golden <golden.json>] [--ort-lib <path>] [--require-onnx] [--verbose-heartbeat]\n";
            return 0;
        } else {
            std::cerr << "[robotd] ERROR: unknown argument '" << arg << "'\n";
            return 1;
        }
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    if (!verify_golden_path.empty()) {
        return microduck::OnnxPolicyRunner::verify_golden_json(verify_golden_path, require_onnx, ort_lib_path) ? 0 : 1;
    }

    microduck::HardwareCalibrationData calib{};
    if (!calib_path.empty()) {
        if (!calib.load_from_json(calib_path)) {
            std::cerr << "[robotd] ERROR: failed/rejected calibration file '" << calib_path << "'\n";
            return 5;
        }
    }

    if (preflight_only) {
        std::unique_ptr<microduck::HardwareTransport> pf_transport;
        std::unique_ptr<ShmClient> pf_shm;
        if (transport_mode == "dynamixel") {
            std::cerr << "[robotd] ERROR: Path A uses Pollen's factory Rust robotd on RK3566; "
                         "standalone --transport dynamixel lacks imu_to_dxl (ID 200) integration "
                         "and is disabled here. Use shm|stdio|synthetic for HIL/CM4.\n";
            return 2;
        } else if (transport_mode == "pollen_sock") {
            std::cerr << "[robotd] ERROR: --transport pollen_sock is unsupported under Path A "
                         "(Pollen's Rust robotd at '" << pollen_sock << "' refuses raw joint streaming). "
                         "Use microduck_brain.pollen_bridge.PollenRobotdClient JSON-RPC instead.\n";
            return 2;
        } else if (transport_mode == "synthetic") {
            pf_transport = std::make_unique<microduck::SyntheticBenchmarkTransport>(microduck::MOUTH_V1_DEFAULT_QPOS);
        } else {
            pf_shm = std::make_unique<ShmClient>(true, shm_name);
            pf_transport = std::make_unique<microduck::ShmSimTransport>(pf_shm->get());
        }
        const auto rep = microduck::run_preflight_check(*pf_transport, calib);
        std::cout << "[robotd] Preflight: " << (rep.passed ? "PASS" : "FAIL")
                  << " | hal=" << pf_transport->backend_name()
                  << " | servos=" << rep.servos_present << "/15"
                  << " | batt=" << rep.battery_volts << "V"
                  << " | max_temp=" << rep.max_temp_c << "C"
                  << " | hw_errs=" << rep.hw_error_count
                  << " | max_zoff_err=" << rep.max_zero_offset_err_deg << "deg"
                  << " | grav_norm=" << rep.grav_norm
                  << " | tilt=" << rep.tilt_deg << "deg"
                  << (rep.passed ? "" : (" | reason=" + rep.failure_reason)) << "\n";
        return rep.passed ? 0 : 7;
    }

    microduck::OnnxPolicyRunner primary_policy;
    if (!onnx_path.empty()) {
        primary_policy.load(onnx_path, ort_lib_path);
    }
    if (require_onnx && !primary_policy.is_onnx_active()) {
        std::cerr << "[robotd] ERROR: --require-onnx set, but primary ONNX policy could not be loaded.\n";
        return 3;
    }

    microduck::OnnxPolicyRunner secondary_v7_policy;
    if (!v7_onnx_path.empty()) {
        if (!secondary_v7_policy.load(v7_onnx_path, ort_lib_path) && require_onnx) {
            std::cerr << "[robotd] ERROR: --v7-onnx failed to load.\n";
            return 3;
        }
    }

    if (benchmark_iters > 0) {
        microduck::SyntheticBenchmarkTransport bench_hal(microduck::MOUTH_V1_DEFAULT_QPOS);
        microduck::HalSensorFrame sf{};
        bench_hal.read_sensors(sf);
        std::vector<float> obs(primary_policy.obs_dim(), 0.0f);
        std::array<float, MICRODUCK_NUM_DOFS> act{};
        for (int w = 0; w < 50; ++w) {
            primary_policy.infer(obs.data(), obs.size(), act.data(), act.size());
        }
        std::vector<double> lat_us;
        lat_us.reserve(static_cast<size_t>(benchmark_iters));
        double sum_us = 0.0;
        for (int k = 0; k < benchmark_iters; ++k) {
            const uint64_t tk0 = get_time_ns();
            primary_policy.infer(obs.data(), obs.size(), act.data(), act.size());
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
        std::cout << "[robotd] Benchmark (" << (primary_policy.is_onnx_active() ? "ONNXRuntime" : "Stub")
                  << ", hal=" << bench_hal.backend_name()
                  << ", obs=" << primary_policy.obs_dim() << " -> act=" << primary_policy.act_dim() << "): "
                  << "mean=" << mean_us << " us/step (" << (1e6 / std::max(1e-3, mean_us)) << " Hz)"
                  << " | p50=" << pct(0.50) << " us | p95=" << pct(0.95) << " us | p99=" << pct(0.99) << " us\n";
        return 0;
    }

    const bool primary_is_v7 = (primary_policy.obs_dim() == microduck::ProprioHistory5::OBS_DIM);
    const bool primary_is_vel = (primary_policy.obs_dim() == 65);
    if (primary_policy.is_onnx_active() && !primary_is_v7 && !primary_is_vel) {
        std::cerr << "[robotd] ERROR: unsupported ONNX obs_dim=" << primary_policy.obs_dim() << "\n";
        return 4;
    }

    // Pre-loop ONNX warmup eliminates first-tick latency spikes inside 50 Hz RT loop
    auto warmup_policy = [](microduck::OnnxPolicyRunner& pol) {
        if (!pol.is_onnx_active()) return;
        std::vector<float> warm_obs(pol.obs_dim(), 0.0f);
        std::array<float, MICRODUCK_NUM_DOFS> warm_act{};
        for (int w = 0; w < 5; ++w) {
            pol.infer(warm_obs.data(), warm_obs.size(), warm_act.data(), warm_act.size());
        }
    };
    warmup_policy(primary_policy);
    warmup_policy(secondary_v7_policy);

    microduck::SafetyConfig scfg{};
    scfg.brownout_cutoff_v = calib.brownout_cutoff_v;

    if (transport_mode == "stdio") {
        // Cross-platform closed-loop HIL bridge over line-delimited stdin/stdout.
        // Output (18 values): target_q[15] arrest(0|1) tilt_deg inference_us
        std::array<float, MICRODUCK_NUM_DOFS> last_act{};
        std::array<float, MICRODUCK_NUM_DOFS> prev_tgt = microduck::MOUTH_V1_DEFAULT_QPOS;
        bool prev_tgt_inited = false;
        microduck::SafetySupervisor safety(scfg);
        std::vector<float> obs_buf(std::max<size_t>(65, primary_policy.obs_dim()), 0.0f);
        std::array<float, MICRODUCK_NUM_DOFS> raw_act{};
        std::array<float, MICRODUCK_NUM_DOFS> tgt_out{};
        microduck::ProprioHistory5 hist5{};
        std::array<float, microduck::ProprioHistory5::CMD_DIM> cmd_75{};

        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        std::string line;
        uint64_t tick_idx = 0;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            microduck::HalSensorFrame sf{};
            float cmd_vel[3]{}, mouth_cmd = 0.0f;
            bool ok = true;
            for (int k = 0; k < 3; ++k) ok = ok && static_cast<bool>(iss >> sf.gyro[static_cast<size_t>(k)]);
            for (int k = 0; k < 3; ++k) ok = ok && static_cast<bool>(iss >> sf.grav[static_cast<size_t>(k)]);
            for (int j = 0; j < 15; ++j) ok = ok && static_cast<bool>(iss >> sf.joint_pos[static_cast<size_t>(j)]);
            for (int j = 0; j < 15; ++j) ok = ok && static_cast<bool>(iss >> sf.joint_vel[static_cast<size_t>(j)]);
            ok = ok && static_cast<bool>(iss >> sf.battery_volts >> cmd_vel[0] >> cmd_vel[1] >> cmd_vel[2] >> mouth_cmd);
            if (primary_is_v7) {
                for (size_t k = 0; k < microduck::ProprioHistory5::CMD_DIM; ++k) {
                    ok = ok && static_cast<bool>(iss >> cmd_75[k]);
                }
            }
            if (!ok) continue;

            const bool sensors_finite = all_finite(sf.gyro.data(), 3) && all_finite(sf.grav.data(), 3)
                && all_finite(sf.joint_pos.data(), 15) && all_finite(sf.joint_vel.data(), 15)
                && std::isfinite(sf.battery_volts) && all_finite(cmd_vel, 3) && std::isfinite(mouth_cmd)
                && (!primary_is_v7 || all_finite(cmd_75.data(), cmd_75.size()));
            sf.valid = sensors_finite;

            if (!prev_tgt_inited && all_finite(sf.joint_pos.data(), 15)) {
                prev_tgt = sf.joint_pos;
                prev_tgt_inited = true;
            }

            float grav[3] = {sf.grav[0], sf.grav[1], sf.grav[2]};
            float gyro[3] = {sf.gyro[0], sf.gyro[1], sf.gyro[2]};
            if (sensors_finite) {
                calib.apply_imu_bias(grav);
                calib.apply_gyro_bias(gyro);
            }
            const float tilt_deg = sensors_finite ? microduck::compute_tilt_deg_from_grav(grav) : 180.0f;

            MotionCommand fake_cmd{};
            fake_cmd.vx = cmd_vel[0];
            fake_cmd.vy = cmd_vel[1];
            fake_cmd.wz = cmd_vel[2];
            fake_cmd.mouth_cmd = mouth_cmd;
            fake_cmd.policy_mode = primary_is_v7 ? 1u : 0u;
            fake_cmd.cmd_seq = static_cast<uint32_t>(++tick_idx);
            const uint64_t now_ns = tick_idx * 20'000'000ull;
            fake_cmd.timestamp_ns = now_ns;
            // Allow stdio HIL tests to clear fall/brownout latches automatically once upright + voltage restored
            if (sensors_finite && tilt_deg < 15.0f && sf.battery_volts >= calib.brownout_cutoff_v + 0.30f) {
                fake_cmd.rearm_fault = 1u;
            }

            const auto dec = safety.evaluate(now_ns, sensors_finite, sf, tilt_deg, true, sensors_finite, fake_cmd);
            const bool arrest = (dec.tier >= microduck::SAFETY_SOFT_ARREST);
            if (arrest) {
                cmd_vel[0] = 0.0f;
                cmd_vel[1] = 0.0f;
                cmd_vel[2] = 0.0f;
                mouth_cmd = 0.0f;
                if (primary_is_v7) {
                    for (size_t k = 63; k < 69; ++k) cmd_75[k] = 0.0f;
                }
            }

            float inf_us = 0.0f;
            if (primary_is_v7 && sensors_finite) {
                hist5.push_tick(gyro, grav, sf.joint_pos.data(), sf.joint_vel.data(), last_act.data(), calib);
            }
            if (dec.force_neutral_targets || !sensors_finite) {
                raw_act.fill(0.0f);
            } else {
                std::fill(obs_buf.begin(), obs_buf.end(), 0.0f);
                if (primary_is_v7) {
                    hist5.pack_obs_330(cmd_75.data(), obs_buf.data());
                } else {
                    microduck::assemble_velocity_obs_65(
                        gyro, grav, sf.joint_pos.data(), sf.joint_vel.data(), last_act.data(), cmd_vel, calib, obs_buf.data(), mouth_cmd
                    );
                }
                const uint64_t t0 = get_time_ns();
                const bool inf_ok = primary_policy.infer(obs_buf.data(), obs_buf.size(), raw_act.data(), raw_act.size());
                inf_us = static_cast<float>(get_time_ns() - t0) / 1000.0f;
                safety.report_onnx_result(inf_ok);
                if (!inf_ok) raw_act.fill(0.0f);
            }

            microduck::compute_calibrated_targets_15(
                raw_act.data(), prev_tgt.data(), calib, 1.0f, max_slew_rad, tgt_out.data(), nullptr, true
            );
            prev_tgt = tgt_out;
            for (int j = 0; j < 15; ++j) {
                last_act[static_cast<size_t>(j)] = tgt_out[static_cast<size_t>(j)]
                    - microduck::MOUTH_V1_DEFAULT_QPOS[static_cast<size_t>(j)]
                    - calib.joint_zero_offsets_rad[static_cast<size_t>(j)];
            }

            for (int j = 0; j < 15; ++j) std::cout << tgt_out[static_cast<size_t>(j)] << ' ';
            std::cout << (arrest ? 1 : 0) << ' ' << tilt_deg << ' ' << inf_us << '\n' << std::flush;
        }
        return 0;
    }

    ShmClient shm(true, shm_name);
    DuckSharedMemory* mem = shm.get();

    std::unique_ptr<microduck::HardwareTransport> transport;
    if (transport_mode == "dynamixel") {
        std::cerr << "[robotd] ERROR: Path A uses Pollen's factory Rust robotd on RK3566; "
                     "standalone --transport dynamixel lacks imu_to_dxl (ID 200) integration "
                     "and is disabled here. Use shm|stdio|synthetic for HIL/CM4.\n";
        return 2;
    } else if (transport_mode == "pollen_sock") {
        std::cerr << "[robotd] ERROR: --transport pollen_sock is unsupported under Path A "
                     "(Pollen's Rust robotd at '" << pollen_sock << "' refuses raw joint streaming). "
                     "Use microduck_brain.pollen_bridge.PollenRobotdClient JSON-RPC instead.\n";
        return 2;
    } else if (transport_mode == "synthetic") {
        transport = std::make_unique<microduck::SyntheticBenchmarkTransport>(microduck::MOUTH_V1_DEFAULT_QPOS);
    } else {
        transport = std::make_unique<microduck::ShmSimTransport>(mem);
    }

    microduck::FlightRecorder<512> flight_recorder;
    std::atomic<bool> fault_dump_requested{false};
    std::atomic<bool> observer_stop{false};

    // Low-priority non-RT observer thread for heartbeat logging, systemd watchdog kicks, and async black-box dump
    std::thread observer_thread([&]() {
        uint64_t ticks_seen = 0;
        while (!observer_stop.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
#ifndef _WIN32
            sd_notify_raw("WATCHDOG=1");
#endif
            if (fault_dump_requested.exchange(false, std::memory_order_acq_rel) && !flight_log_path.empty()) {
                flight_recorder.dump_csv(flight_log_path);
            }
            if (verbose_heartbeat) {
                ++ticks_seen;
                if (ticks_seen % 50 == 0) {
                    RobotFeedback fb{};
                    if (mem->feedback_channel.read(fb)) {
                        std::cout << "[robotd] Heartbeat: tier=" << static_cast<int>(fb.safety_tier)
                                  << " torque=" << static_cast<int>(fb.torque_enabled)
                                  << " inf=" << fb.inference_us << "us"
                                  << " jitter=" << fb.loop_jitter_us << "us"
                                  << " overruns=" << fb.deadline_overrun_count
                                  << " faults=0x" << std::hex << fb.fault_flags << std::dec << "\n";
                    }
                }
            }
        }
    });

#ifndef _WIN32
    // Lock all mapped ONNX weights, SHM buffers, and RT stacks AFTER dlopen() + session warmup
    // so finite container/systemd RLIMIT_MEMLOCK never blocks initial libonnxruntime.so mmap().
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        std::cerr << "[robotd] Warning: mlockall failed (requires CAP_IPC_LOCK or root)\n";
    }
    configure_linux_rt_thread(3, 80);
    sd_notify_raw("READY=1");
#endif

    MotionCommand cmd{};
    MotionCommand last_valid_cmd{};
    bool has_valid_cmd = false;
    RobotFeedback feedback{};
    microduck::SafetySupervisor safety(scfg);
    microduck::CosinePolicyBlender blender(10);

    std::array<float, MICRODUCK_NUM_DOFS> last_action{};
    std::array<float, MICRODUCK_NUM_DOFS> prev_target = microduck::MOUTH_V1_DEFAULT_QPOS;
    std::array<float, MICRODUCK_NUM_DOFS> raw_action{};
    std::array<float, MICRODUCK_NUM_DOFS> desired_target{};
    std::array<float, MICRODUCK_NUM_DOFS> blended_target{};
    std::array<float, MICRODUCK_NUM_DOFS> target_out{};
    bool prev_target_inited = false;
    bool prev_limp_state = false;
    microduck::ProprioHistory5 hist5{};
    std::array<float, 65> obs_65{};
    std::array<float, microduck::ProprioHistory5::OBS_DIM> obs_330{};

    constexpr uint64_t PERIOD_NS = 20'000'000ull; // Exact 50 Hz
    uint64_t loop_count = 0;
    uint32_t overrun_count = 0;
    uint64_t next_wakeup_ns = get_time_ns() + PERIOD_NS;

    // Zero blocking I/O, zero heap allocations inside this 50 Hz RT loop!
    while (g_running.load(std::memory_order_relaxed)) {
        const uint64_t start_ns = get_time_ns();

        // 1. Read causal sensors from HardwareTransport HAL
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
            blender.reset(0, prev_target);
            prev_target_inited = true;
        }

        // 2. ARMv8-safe Lock-free SeqLock read from Behavior Tree / Duck Brain
        MotionCommand latest_cmd{};
        if (mem->cmd_channel.read(latest_cmd)) {
            last_valid_cmd = latest_cmd;
            has_valid_cmd = true;
        }
        cmd = has_valid_cmd ? last_valid_cmd : MotionCommand{};
        const bool want_v7 = (cmd.policy_mode == 1u) && (primary_is_v7 || secondary_v7_policy.is_onnx_active());
        const bool cmd_finite = std::isfinite(cmd.vx) && std::isfinite(cmd.vy) && std::isfinite(cmd.wz)
            && std::isfinite(cmd.roll_cmd) && std::isfinite(cmd.pitch_cmd) && std::isfinite(cmd.mouth_cmd)
            && (!want_v7 || all_finite(cmd.cmd_75, MICRODUCK_V7_CMD_DIM));

        // 3. Calibration + deterministic 3-tier SafetySupervisor
        float grav[3] = {sf.grav[0], sf.grav[1], sf.grav[2]};
        float gyro[3] = {sf.gyro[0], sf.gyro[1], sf.gyro[2]};
        if (sensor_ok) {
            calib.apply_imu_bias(grav);
            calib.apply_gyro_bias(gyro);
        }
        const float tilt_deg = sensor_ok ? microduck::compute_tilt_deg_from_grav(grav) : 180.0f;
        auto dec = safety.evaluate(start_ns, sensor_ok, sf, tilt_deg, has_valid_cmd, cmd_finite, cmd);

        // Apply torque & damping profile transitions cleanly to HAL
        if (dec.tier == microduck::SAFETY_LIMP_TORQUE_OFF) {
            if (!dec.torque_enable) {
                transport->emergency_limp();
            } else {
                transport->set_damping_profile(dec.kp_scale, dec.current_limit_ma);
            }
            if (!prev_limp_state) {
                fault_dump_requested.store(true, std::memory_order_release);
            }
            prev_limp_state = true;
        } else {
            if (prev_limp_state && dec.torque_enable) {
                transport->set_torque_enable(true);
            }
            prev_limp_state = false;
            transport->set_damping_profile(dec.kp_scale, dec.current_limit_ma);
        }

        // 4. Policy mode selection, soft-arrest handover, & cosine cross-fade
        uint8_t active_mode = want_v7 ? 1u : 0u;
        const bool policy_mode_mismatch = has_valid_cmd
            && ((cmd.policy_mode == 1u && !want_v7) || (cmd.policy_mode == 0u && primary_is_v7));
        if (dec.tier >= microduck::SAFETY_SOFT_ARREST || policy_mode_mismatch) {
            cmd.vx = 0.0f;
            cmd.vy = 0.0f;
            cmd.wz = 0.0f;
            cmd.roll_cmd = 0.0f;
            cmd.pitch_cmd = 0.0f;
            cmd.mouth_cmd = 0.0f;
            // On soft arrest during v7 playback, hand over to 65-D velocity stand arrest if available!
            if (active_mode == 1u && primary_is_vel && primary_policy.is_onnx_active()) {
                active_mode = 0u;
            } else if (active_mode == 1u) {
                for (size_t k = 63; k < 69; ++k) cmd.cmd_75[k] = 0.0f;
            }
        }
        blender.notify_mode(active_mode, prev_target);

        bool joint_clipped = false;
        feedback.inference_us = 0.0f;
        target_out = prev_target;

        if (sensor_ok && dec.torque_enable) {
            if (primary_is_v7 || secondary_v7_policy.is_onnx_active()) {
                hist5.push_tick(gyro, grav, sf.joint_pos.data(), sf.joint_vel.data(), last_action.data(), calib);
            }
            if (dec.force_neutral_targets) {
                raw_action.fill(0.0f);
            } else {
                microduck::OnnxPolicyRunner* active_pol = (active_mode == 1u)
                    ? (primary_is_v7 ? &primary_policy : &secondary_v7_policy)
                    : &primary_policy;
                const uint64_t t_inf0 = get_time_ns();
                bool inf_ok = true;
                if (active_pol->obs_dim() == microduck::ProprioHistory5::OBS_DIM) {
                    hist5.pack_obs_330(cmd.cmd_75, obs_330.data());
                    inf_ok = active_pol->infer(obs_330.data(), obs_330.size(), raw_action.data(), raw_action.size());
                } else {
                    const float cmd_vel[3] = {cmd.vx, cmd.vy, cmd.wz};
                    microduck::assemble_velocity_obs_65(
                        gyro, grav, sf.joint_pos.data(), sf.joint_vel.data(),
                        last_action.data(), cmd_vel, calib, obs_65.data(), cmd.mouth_cmd
                    );
                    inf_ok = active_pol->infer(obs_65.data(), obs_65.size(), raw_action.data(), raw_action.size());
                }
                feedback.inference_us = static_cast<float>(get_time_ns() - t_inf0) / 1000.0f;
                safety.report_onnx_result(inf_ok);
                if (!inf_ok) raw_action.fill(0.0f);
            }

            // Compute hard-limited target -> apply 10-tick cosine policy blend -> apply scaled slew cap
            const float eff_slew = std::max(microduck::MIN_SAFE_SLEW_RAD, max_slew_rad * dec.slew_scale);
            microduck::compute_calibrated_targets_15(
                raw_action.data(), prev_target.data(), calib, 1.0f, 0.0f, desired_target.data(), &joint_clipped, true
            );
            blender.blend(desired_target, blended_target);
            for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
                const float d = std::clamp(blended_target[static_cast<size_t>(j)] - prev_target[static_cast<size_t>(j)], -eff_slew, eff_slew);
                target_out[static_cast<size_t>(j)] = std::clamp(
                    prev_target[static_cast<size_t>(j)] + d,
                    microduck::MOUTH_V1_Q_MIN[static_cast<size_t>(j)],
                    microduck::MOUTH_V1_Q_MAX[static_cast<size_t>(j)]
                );
                prev_target[static_cast<size_t>(j)] = target_out[static_cast<size_t>(j)];
                // Feed back slew-clamped applied action (matches v7 SlewCappedJointPositionAction
                // `_prev_applied_actions` and UniversalDuckMotionPlayer; verified by 240-tick HIL parity test).
                last_action[static_cast<size_t>(j)] = target_out[static_cast<size_t>(j)]
                    - microduck::MOUTH_V1_DEFAULT_QPOS[static_cast<size_t>(j)]
                    - calib.joint_zero_offsets_rad[static_cast<size_t>(j)];
            }
            transport->write_targets(target_out);
        }

        if (joint_clipped) dec.fault_flags |= microduck::FAULT_JOINT_LIMIT_CLIP;

        // 5. Measure loop duration, record overrun / jitter, populate SHM feedback + black-box ring buffer
        const uint64_t end_ns = get_time_ns();
        const float loop_us = static_cast<float>(end_ns - start_ns) / 1000.0f;
        safety.report_loop_duration_us(loop_us);
        if (loop_us > 20000.0f) ++overrun_count;

        for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
            feedback.joint_pos[j] = sf.joint_pos[static_cast<size_t>(j)];
            feedback.joint_vel[j] = sf.joint_vel[static_cast<size_t>(j)];
            feedback.joint_target[j] = prev_target[static_cast<size_t>(j)];
            feedback.servo_temp_c[j] = sf.servo_temp_c[static_cast<size_t>(j)];
            feedback.servo_current_ma[j] = sf.servo_current_ma[static_cast<size_t>(j)];
            feedback.servo_hw_error[j] = sf.servo_hw_error[static_cast<size_t>(j)];
        }
        feedback.projected_gravity[0] = grav[0];
        feedback.projected_gravity[1] = grav[1];
        feedback.projected_gravity[2] = grav[2];
        feedback.base_ang_vel[0] = gyro[0];
        feedback.base_ang_vel[1] = gyro[1];
        feedback.base_ang_vel[2] = gyro[2];
        feedback.battery_volts = sf.battery_volts;
        feedback.safety_tier = static_cast<uint8_t>(dec.tier);
        feedback.torque_enabled = dec.torque_enable ? 1u : 0u;
        feedback.balance_arrest = (dec.tier >= microduck::SAFETY_SOFT_ARREST) ? 1u : 0u;
        feedback.stability_state = (dec.tier == microduck::SAFETY_NORMAL) ? 0u : (dec.tier == microduck::SAFETY_SOFT_ARREST ? 1u : 2u);
        feedback.roughness_state = 0u;
        feedback.loop_jitter_us = loop_us;
        feedback.deadline_overrun_count = overrun_count;
        feedback.fault_flags = dec.fault_flags;
        feedback.timestamp_ns = end_ns;
        mem->feedback_channel.write(feedback);

        microduck::FlightFrame ff{};
        ff.tick = loop_count;
        ff.timestamp_ns = end_ns;
        ff.fault_flags = dec.fault_flags;
        ff.safety_tier = static_cast<uint8_t>(dec.tier);
        ff.torque_enabled = dec.torque_enable ? 1u : 0u;
        ff.policy_mode = active_mode;
        ff.sensor_ok = sensor_ok ? 1u : 0u;
        ff.tilt_deg = tilt_deg;
        ff.battery_volts = sf.battery_volts;
        ff.max_temp_c = dec.max_temp_c;
        ff.max_current_ma = dec.max_current_ma;
        ff.inference_us = feedback.inference_us;
        ff.loop_jitter_us = loop_us;
        ff.joint_pos = sf.joint_pos;
        ff.joint_target = prev_target;
        flight_recorder.record(ff);

        ++loop_count;
        if (max_ticks > 0 && loop_count >= max_ticks) break;

        // 6. Deterministic absolute monotonic sleep (Linux clock_nanosleep TIMER_ABSTIME)
        const uint64_t now_ns = get_time_ns();
        if (now_ns >= next_wakeup_ns) {
            next_wakeup_ns = now_ns + PERIOD_NS;
        } else {
#ifndef _WIN32
            timespec ts{};
            ts.tv_sec = static_cast<time_t>(next_wakeup_ns / 1'000'000'000ull);
            ts.tv_nsec = static_cast<long>(next_wakeup_ns % 1'000'000'000ull);
            (void)::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
#else
            std::this_thread::sleep_for(std::chrono::nanoseconds(next_wakeup_ns - now_ns));
#endif
            next_wakeup_ns += PERIOD_NS;
        }
    }

    // Safe shutdown: disarm torque + flush black-box flight recorder cleanly
    transport->emergency_limp();
    observer_stop.store(true, std::memory_order_release);
    if (observer_thread.joinable()) observer_thread.join();
    if (!flight_log_path.empty()) {
        flight_recorder.dump_csv(flight_log_path);
    }
    return 0;
}
