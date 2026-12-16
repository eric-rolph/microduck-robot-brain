#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>

#define MICRODUCK_SHM_NAME "/microduck_ipc_shm"
constexpr int MICRODUCK_NUM_DOFS = 15; // 14-DOF legs/head + 15th mouth-v1 beak actuator

// Command payload: BehaviorTree -> robotd
struct alignas(64) MotionCommand {
    float vx{0.0f};            // Linear x velocity (m/s)
    float vy{0.0f};            // Linear y velocity (m/s)
    float wz{0.0f};            // Yaw angular velocity (rad/s)
    float roll_cmd{0.0f};      // Lean trim roll (rad)
    float pitch_cmd{0.0f};     // Lean trim pitch (rad)
    float mouth_cmd{0.0f};     // Actuated beak target (rad, Dec 2026 mouth-v1)
    bool emergency_stop{false};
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
    uint8_t balance_arrest{0};  // 1 when tilt > 25 deg arrest is engaged
    uint64_t timestamp_ns{0};
};

// Lock-Free SeqLock Channel (Non-blocking, single-writer / multi-reader)
template <typename T>
struct alignas(64) SeqLockChannel {
    std::atomic<uint32_t> sequence{0};
    T data;

    void write(const T& payload) {
        uint32_t seq = sequence.load(std::memory_order_relaxed);
        sequence.store(seq + 1, std::memory_order_release); // Odd: write in progress
        std::atomic_thread_fence(std::memory_order_release);

        data = payload;

        std::atomic_thread_fence(std::memory_order_release);
        sequence.store(seq + 2, std::memory_order_release); // Even: write complete
    }

    bool read(T& dest) const {
        uint32_t s1 = 0;
        uint32_t s2 = 0;
        constexpr int MAX_RETRIES = 10;
        int retries = 0;

        do {
            s1 = sequence.load(std::memory_order_acquire);
            if (s1 & 1) { // Writer currently updating
                retries++;
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            dest = data;
            std::atomic_thread_fence(std::memory_order_acquire);
            s2 = sequence.load(std::memory_order_acquire);
            retries++;
        } while ((s1 != s2 || (s1 & 1)) && retries < MAX_RETRIES);

        return (s1 == s2 && !(s1 & 1));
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
