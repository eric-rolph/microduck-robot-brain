// bt_bridge_node.cpp - Deterministic 50 Hz SHM command bridge supporting dual-policy switching
// (65-D velocity_mouth_v1 <-> 330-D Universal DuckMotion v7) with explicit STOP on SIGINT/SIGTERM.
#include "shm_client.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>

namespace {
std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running.store(false);
}

uint64_t get_time_ns() noexcept {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}
} // namespace

int main(int argc, char** argv) {
    std::string shm_name;
    int max_ticks = 100;
    float cmd_vx = 0.0f;
    float cmd_vy = 0.0f;
    float cmd_wz = 0.0f;
    uint8_t policy_mode = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--shm-name" && i + 1 < argc) shm_name = argv[++i];
        else if (arg == "--max-ticks" && i + 1 < argc) max_ticks = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--vx" && i + 1 < argc) cmd_vx = std::stof(argv[++i]);
        else if (arg == "--vy" && i + 1 < argc) cmd_vy = std::stof(argv[++i]);
        else if (arg == "--wz" && i + 1 < argc) cmd_wz = std::stof(argv[++i]);
        else if (arg == "--policy-mode" && i + 1 < argc) policy_mode = static_cast<uint8_t>(std::stoi(argv[++i]));
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    ShmClient shm(false, shm_name);
    DuckSharedMemory* mem = shm.get();

    MotionCommand cmd{};
    uint32_t seq = 0;
    constexpr auto PERIOD = std::chrono::milliseconds(20);
    auto next_wakeup = std::chrono::steady_clock::now();

    for (int tick = 0; tick < max_ticks && g_running.load(std::memory_order_relaxed); ++tick) {
        cmd.vx = cmd_vx;
        cmd.vy = cmd_vy;
        cmd.wz = cmd_wz;
        cmd.policy_mode = policy_mode;
        cmd.emergency_stop = 0;
        cmd.cmd_seq = ++seq;
        cmd.timestamp_ns = get_time_ns();
        mem->cmd_channel.write(cmd);

        next_wakeup += PERIOD;
        std::this_thread::sleep_until(next_wakeup);
    }

    // Always send an explicit zero-velocity STOP command before exiting cleanly
    MotionCommand stop_cmd{};
    stop_cmd.policy_mode = 0;
    stop_cmd.emergency_stop = 0;
    stop_cmd.cmd_seq = ++seq;
    stop_cmd.timestamp_ns = get_time_ns();
    mem->cmd_channel.write(stop_cmd);
    return 0;
}
