#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define MICRODUCK_SHM_NAME "/microduck_ipc_shm"
constexpr int MICRODUCK_NUM_DOFS = 15; // 14-DOF legs/head + 15th mouth-v1 beak actuator
constexpr int MICRODUCK_V7_CMD_DIM = 75; // 75-D Universal DuckMotion v7 lookahead command vector

// Command payload: BehaviorTree -> robotd
struct alignas(64) MotionCommand {
    float vx{0.0f};            // Linear x velocity (m/s)
    float vy{0.0f};            // Linear y velocity (m/s)
    float wz{0.0f};            // Yaw angular velocity (rad/s)
    float roll_cmd{0.0f};      // Lean trim roll (rad)
    float pitch_cmd{0.0f};     // Lean trim pitch (rad)
    float mouth_cmd{0.0f};     // Actuated beak target (rad, Dec 2026 mouth-v1)
    uint8_t policy_mode{0};    // 0 = 65-D velocity_mouth_v1, 1 = 330-D universal_duckmotion_v7
    uint8_t emergency_stop{0}; // 1 = immediate safety arrest + slew-limited neutral hold
    float cmd_75[MICRODUCK_V7_CMD_DIM]{0.0f}; // 75-D lookahead target payload when policy_mode == 1
    uint64_t timestamp_ns{0};  // Watchdog timestamp
};

// State payload: robotd -> BehaviorTree (matches 15-DOF mouth-v1 contract)
struct alignas(64) RobotFeedback {
    float projected_gravity[3]{0.0f, 0.0f, -1.0f};
    float base_lin_vel[3]{0.0f};
    float base_ang_vel[3]{0.0f};
    float joint_pos[MICRODUCK_NUM_DOFS]{0.0f};
    float joint_vel[MICRODUCK_NUM_DOFS]{0.0f};
    float joint_target[MICRODUCK_NUM_DOFS]{0.0f};
    float battery_volts{7.8f};
    float inference_us{0.0f};
    uint8_t stability_state{0}; // 0 = HIGH, 1 = MEDIUM, 2 = LOW
    uint8_t roughness_state{0}; // 0 = LOW, 1 = MEDIUM, 2 = HIGH
    uint8_t balance_arrest{0};  // 1 when tilt > 25 deg, brownout, fall latch, or e-stop is active
    uint64_t timestamp_ns{0};
};

// ARMv8-safe, C++20-UB-free Lock-Free SeqLock Channel (single-writer / multi-reader).
// Stores payload in atomic uint32_t words so concurrent torn reads never trigger C++ data-race UB,
// and enforces strict DMB ISH / LDAR / STLR ordering on weak-memory ARMv8 (CM4 / RK3566).
template <typename T>
struct alignas(64) SeqLockChannel {
    static_assert(std::is_trivially_copyable_v<T>, "SeqLockChannel payload must be trivially copyable");
    static constexpr size_t WORD_COUNT = (sizeof(T) + sizeof(uint32_t) - 1) / sizeof(uint32_t);

    std::atomic<uint32_t> sequence{0};
    std::atomic<uint32_t> words[WORD_COUNT]{};

    void write(const T& payload) noexcept {
        uint32_t tmp[WORD_COUNT]{};
        std::memcpy(tmp, &payload, sizeof(T));

        const uint32_t seq = sequence.load(std::memory_order_relaxed);
        sequence.store(seq + 1u, std::memory_order_relaxed); // Odd: write in progress
        std::atomic_thread_fence(std::memory_order_acq_rel); // Prevents payload stores hoisting before seq+1 on ARMv8

        for (size_t i = 0; i < WORD_COUNT; ++i) {
            words[i].store(tmp[i], std::memory_order_relaxed);
        }

        sequence.store(seq + 2u, std::memory_order_release); // Even: write complete (STLR orders all payload stores before seq+2)
    }

    bool read(T& dest) const noexcept {
        uint32_t tmp[WORD_COUNT]{};
        uint32_t s1 = 0;
        uint32_t s2 = 0;
        constexpr int MAX_RETRIES = 16;
        int retries = 0;

        do {
            s1 = sequence.load(std::memory_order_acquire); // LDAR prevents payload loads hoisting before s1
            if (s1 & 1u) {
                ++retries;
                continue;
            }
            for (size_t i = 0; i < WORD_COUNT; ++i) {
                tmp[i] = words[i].load(std::memory_order_relaxed);
            }
            std::atomic_thread_fence(std::memory_order_acquire); // DMB prevents s2 load hoisting before payload loads
            s2 = sequence.load(std::memory_order_relaxed);
            ++retries;
        } while ((s1 != s2 || (s1 & 1u)) && retries < MAX_RETRIES);

        if (s1 == s2 && !(s1 & 1u)) {
            std::memcpy(&dest, tmp, sizeof(T));
            return true;
        }
        return false;
    }
};

// Raw sensor payload: HIL simulator or hardware driver -> robotd
struct alignas(64) RawSensorInput {
    float projected_gravity[3]{0.0f, 0.0f, -1.0f};
    float gyro[3]{0.0f};
    float joint_pos[MICRODUCK_NUM_DOFS]{0.0f};
    float joint_vel[MICRODUCK_NUM_DOFS]{0.0f};
    float battery_volts{7.4f};
    uint8_t valid{0};
    uint64_t timestamp_ns{0};
};

// Joint target payload: robotd -> HIL simulator or hardware driver
struct alignas(64) JointTargetOutput {
    float joint_target[MICRODUCK_NUM_DOFS]{0.0f};
    uint8_t valid{0};
    uint64_t timestamp_ns{0};
};

struct alignas(64) DuckSharedMemory {
    SeqLockChannel<MotionCommand> cmd_channel;       // Written by BT, read by robotd
    SeqLockChannel<RobotFeedback> feedback_channel;  // Written by robotd, read by BT
    SeqLockChannel<RawSensorInput> sensor_channel;   // Written by HIL simulator/driver, read by robotd
    SeqLockChannel<JointTargetOutput> target_channel; // Written by robotd HAL, read by HIL simulator/driver
};
