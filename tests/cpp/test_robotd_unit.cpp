#include "duck_shm.hpp"
#include "flight_recorder.hpp"
#include "hardware_transport.hpp"
#include "mini_json.hpp"
#include "onnx_policy_runner.hpp"
#include "safety_controller.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {

// Thread-local allocation counter proving strictly 0 heap allocations during 10,000 RT ticks
thread_local bool g_count_allocs = false;
thread_local uint64_t g_alloc_count = 0;

} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define MICRODUCK_TEST_NOINLINE __attribute__((noinline))
#else
#define MICRODUCK_TEST_NOINLINE
#endif

MICRODUCK_TEST_NOINLINE void* operator new(std::size_t sz) {
    if (g_count_allocs) ++g_alloc_count;
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

MICRODUCK_TEST_NOINLINE void* operator new[](std::size_t sz) {
    if (g_count_allocs) ++g_alloc_count;
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

MICRODUCK_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
MICRODUCK_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
MICRODUCK_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
MICRODUCK_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "[FAIL] " << __func__ << ": " << (msg) << "\n";       \
            ++g_failures;                                                       \
        }                                                                       \
    } while (0)

/// Deterministic in-memory Protocol 2.0 15-servo XL330 bus simulator for loopback verification.
class MockDxlLoopbackStream final : public microduck::SerialByteStream {
public:
    bool open_state{true};
    bool corrupt_next_crc{false};
    bool drop_next_reply{false};
    int32_t last_goal_ticks[MICRODUCK_NUM_DOFS]{};
    uint8_t last_goal_ids[MICRODUCK_NUM_DOFS]{};
    uint8_t torque_state{1};
    uint16_t p_gain{200};
    uint16_t goal_current_ma{1000};
    uint8_t sim_temp_c{34};
    uint16_t sim_voltage_dv{74}; // 7.4 V
    int16_t sim_current_ma{220};
    uint8_t sim_err_flags{0};
    uint8_t sim_return_delay[MICRODUCK_NUM_DOFS]{};
    uint8_t sim_shutdown[MICRODUCK_NUM_DOFS]{};
    int32_t sim_homing_offset[MICRODUCK_NUM_DOFS]{};
    uint8_t sim_imu_block[microduck::dxl2::IMU_BLOCK_LEN]{};
    std::array<float, MICRODUCK_NUM_DOFS> sim_q = microduck::MOUTH_V1_DEFAULT_QPOS;

    bool is_open() const noexcept override { return open_state; }
    void flush_rx() noexcept override { rx_q_.clear(); }

    bool write_all(const uint8_t* data, size_t len) noexcept override {
        if (!open_state || len < 10u) return false;
        if (data[0] != 0xFFu || data[1] != 0xFFu || data[2] != 0xFDu || data[3] != 0x00u) return false;
        const uint16_t exp_crc = microduck::dxl2::crc16_update(data, len - 2u);
        const uint16_t got_crc = static_cast<uint16_t>(data[len - 2u]) | (static_cast<uint16_t>(data[len - 1u]) << 8);
        if (exp_crc != got_crc) return false;

        const uint8_t id = data[4];
        const uint8_t inst = data[7];
        const uint8_t* p = data + 8;

        if (drop_next_reply) {
            drop_next_reply = false;
            return true;
        }
        if (inst == microduck::dxl2::INST_PING) {
            uint8_t params[3] = {0xB2, 0x04, 0x04}; // XL330 model + V4 firmware
            push_status(id, sim_err_flags, params, 3);
        } else if (inst == microduck::dxl2::INST_READ) {
            const uint16_t addr = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
            size_t slot = 0;
            for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
                if (microduck::dxl2::DEFAULT_SERVO_IDS[i] == id) { slot = i; break; }
            }
            uint8_t val = 0u;
            if (addr == microduck::dxl2::ADDR_RETURN_DELAY_TIME) {
                val = sim_return_delay[slot];
                push_status(id, sim_err_flags, &val, 1);
            } else if (addr == microduck::dxl2::ADDR_SHUTDOWN) {
                val = sim_shutdown[slot];
                push_status(id, sim_err_flags, &val, 1);
            } else if (addr == microduck::dxl2::ADDR_HOMING_OFFSET) {
                const int32_t ho = sim_homing_offset[slot];
                uint8_t hbytes[4] = {
                    static_cast<uint8_t>(ho & 0xFF),
                    static_cast<uint8_t>((ho >> 8) & 0xFF),
                    static_cast<uint8_t>((ho >> 16) & 0xFF),
                    static_cast<uint8_t>((ho >> 24) & 0xFF)
                };
                push_status(id, sim_err_flags, hbytes, 4);
            } else {
                push_status(id, sim_err_flags, &val, 1);
            }
        } else if (inst == microduck::dxl2::INST_WRITE) {
            const uint16_t addr = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
            if (addr == microduck::dxl2::ADDR_TORQUE_ENABLE) {
                torque_state = p[2];
            } else if (addr == microduck::dxl2::ADDR_POS_P_GAIN) {
                p_gain = static_cast<uint16_t>(p[2]) | (static_cast<uint16_t>(p[3]) << 8);
            } else if (addr == microduck::dxl2::ADDR_GOAL_CURRENT) {
                goal_current_ma = static_cast<uint16_t>(p[2]) | (static_cast<uint16_t>(p[3]) << 8);
            } else if (addr == microduck::dxl2::ADDR_RETURN_DELAY_TIME) {
                for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
                    if (microduck::dxl2::DEFAULT_SERVO_IDS[i] == id) sim_return_delay[i] = p[2];
                }
            } else if (addr == microduck::dxl2::ADDR_SHUTDOWN) {
                for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
                    if (microduck::dxl2::DEFAULT_SERVO_IDS[i] == id) sim_shutdown[i] = p[2];
                }
            } else if (addr == microduck::dxl2::ADDR_HOMING_OFFSET) {
                const int32_t ho = static_cast<int32_t>(
                    static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 8)
                    | (static_cast<uint32_t>(p[4]) << 16) | (static_cast<uint32_t>(p[5]) << 24)
                );
                for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
                    if (microduck::dxl2::DEFAULT_SERVO_IDS[i] == id) sim_homing_offset[i] = ho;
                }
            }
        } else if (inst == microduck::dxl2::INST_FAST_SYNC_READ) {
            // Single chained Protocol 2.0 Fast Sync Read response for [IMU 200, 15 XL330s]
            const size_t n_dev = 1u + MICRODUCK_NUM_DOFS;
            const size_t seg_sz = 1u + 1u + microduck::dxl2::FAST_READ_LEN + 2u; // err + id + 12 B + crc2 = 16 B
            std::vector<uint8_t> pkt(8u + n_dev * seg_sz, 0u);
            pkt[0] = 0xFFu; pkt[1] = 0xFFu; pkt[2] = 0xFDu; pkt[3] = 0x00u;
            pkt[4] = microduck::dxl2::BROADCAST_ID;
            const uint16_t l = static_cast<uint16_t>(1u + n_dev * seg_sz);
            pkt[5] = static_cast<uint8_t>(l & 0xFFu);
            pkt[6] = static_cast<uint8_t>((l >> 8) & 0xFFu);
            pkt[7] = microduck::dxl2::INST_STATUS;
            // Device 0: IMU ID 200
            pkt[8] = 0u;
            pkt[9] = microduck::dxl2::IMU_DXL_ID;
            std::memcpy(pkt.data() + 10, sim_imu_block, microduck::dxl2::IMU_BLOCK_LEN);
            for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
                const size_t off = 8u + (i + 1u) * seg_sz;
                pkt[off] = sim_err_flags;
                pkt[off + 1u] = p[5u + i];
                uint8_t* blk = pkt.data() + off + 2u;
                blk[2] = static_cast<uint8_t>(sim_current_ma & 0xFF);
                blk[3] = static_cast<uint8_t>((sim_current_ma >> 8) & 0xFF);
                const int32_t ticks = microduck::dxl2::rad_to_xl330_ticks(sim_q[i]);
                blk[8] = static_cast<uint8_t>(ticks & 0xFF);
                blk[9] = static_cast<uint8_t>((ticks >> 8) & 0xFF);
                blk[10] = static_cast<uint8_t>((ticks >> 16) & 0xFF);
                blk[11] = static_cast<uint8_t>((ticks >> 24) & 0xFF);
            }
            const uint16_t crc = microduck::dxl2::crc16_update(pkt.data(), pkt.size() - 2u);
            pkt[pkt.size() - 2u] = static_cast<uint8_t>(crc & 0xFFu);
            pkt[pkt.size() - 1u] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
            for (uint8_t b : pkt) rx_q_.push_back(b);
        } else if (inst == microduck::dxl2::INST_SYNC_WRITE) {
            for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
                const size_t off = 4u + i * 5u;
                last_goal_ids[i] = p[off];
                last_goal_ticks[i] = static_cast<int32_t>(
                    static_cast<uint32_t>(p[off + 1])
                    | (static_cast<uint32_t>(p[off + 2]) << 8)
                    | (static_cast<uint32_t>(p[off + 3]) << 16)
                    | (static_cast<uint32_t>(p[off + 4]) << 24)
                );
            }
        } else if (inst == microduck::dxl2::INST_SYNC_READ) {
            const uint16_t r_len = static_cast<uint16_t>(p[2]) | (static_cast<uint16_t>(p[3]) << 8);
            for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
                const uint8_t sid = p[4u + i];
                if (r_len == microduck::dxl2::SLOW_READ_LEN) {
                    uint8_t sblk[microduck::dxl2::SLOW_READ_LEN]{};
                    sblk[0] = static_cast<uint8_t>(sim_voltage_dv & 0xFFu);
                    sblk[1] = static_cast<uint8_t>((sim_voltage_dv >> 8) & 0xFFu);
                    sblk[2] = sim_temp_c;
                    push_status(sid, sim_err_flags, sblk, sizeof(sblk));
                } else {
                    uint8_t blk[microduck::dxl2::TELEM_BLOCK_LEN]{};
                    blk[0] = static_cast<uint8_t>(sim_current_ma & 0xFF);
                    blk[1] = static_cast<uint8_t>((sim_current_ma >> 8) & 0xFF);
                    const int32_t ticks = microduck::dxl2::rad_to_xl330_ticks(sim_q[i]);
                    blk[6] = static_cast<uint8_t>(ticks & 0xFF);
                    blk[7] = static_cast<uint8_t>((ticks >> 8) & 0xFF);
                    blk[8] = static_cast<uint8_t>((ticks >> 16) & 0xFF);
                    blk[9] = static_cast<uint8_t>((ticks >> 24) & 0xFF);
                    blk[18] = static_cast<uint8_t>(sim_voltage_dv & 0xFFu);
                    blk[19] = static_cast<uint8_t>((sim_voltage_dv >> 8) & 0xFFu);
                    blk[20] = sim_temp_c;
                    push_status(sid, sim_err_flags, blk, sizeof(blk));
                }
            }
        }
        return true;
    }

    size_t read_exact(uint8_t* dst, size_t len, int) noexcept override {
        size_t got = 0;
        while (got < len && !rx_q_.empty()) {
            dst[got++] = rx_q_.front();
            rx_q_.pop_front();
        }
        return got;
    }

private:
    void push_status(uint8_t id, uint8_t err, const uint8_t* params, size_t plen) {
        std::vector<uint8_t> pkt(11u + plen, 0u);
        pkt[0] = 0xFFu; pkt[1] = 0xFFu; pkt[2] = 0xFDu; pkt[3] = 0x00u;
        pkt[4] = id;
        const uint16_t l = static_cast<uint16_t>(plen + 4u);
        pkt[5] = static_cast<uint8_t>(l & 0xFFu);
        pkt[6] = static_cast<uint8_t>((l >> 8) & 0xFFu);
        pkt[7] = microduck::dxl2::INST_STATUS;
        pkt[8] = err;
        if (plen > 0) std::memcpy(pkt.data() + 9, params, plen);
        uint16_t crc = microduck::dxl2::crc16_update(pkt.data(), 9u + plen);
        if (corrupt_next_crc) {
            crc ^= 0x00FFu;
            corrupt_next_crc = false;
        }
        pkt[9u + plen] = static_cast<uint8_t>(crc & 0xFFu);
        pkt[10u + plen] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
        for (uint8_t b : pkt) rx_q_.push_back(b);
    }

    std::deque<uint8_t> rx_q_;
};

void test_zero_heap_alloc_10k_ticks() {
    auto shm = std::make_unique<DuckSharedMemory>();
    shm->stamp_abi_header();
    microduck::ShmSimTransport hal(shm.get());
    microduck::HardwareCalibrationData cal{};
    microduck::SafetySupervisor safety{};
    microduck::ProprioHistory5 hist5{};
    microduck::CosinePolicyBlender blender(10);
    microduck::FlightRecorder<512> recorder;

    RawSensorInput raw_in{};
    raw_in.valid = 1;
    raw_in.battery_volts = 7.4f;
    for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
        raw_in.joint_pos[j] = microduck::MOUTH_V1_DEFAULT_QPOS[static_cast<size_t>(j)];
        raw_in.servo_temp_c[j] = 32.0f;
    }
    shm->sensor_channel.write(raw_in);

    MotionCommand cmd{};
    cmd.vx = 0.2f;
    cmd.policy_mode = 0;
    std::array<float, MICRODUCK_NUM_DOFS> last_act{};
    std::array<float, MICRODUCK_NUM_DOFS> prev_tgt = microduck::MOUTH_V1_DEFAULT_QPOS;
    std::array<float, MICRODUCK_NUM_DOFS> raw_act{};
    std::array<float, MICRODUCK_NUM_DOFS> desired_tgt{};
    std::array<float, MICRODUCK_NUM_DOFS> blended_tgt{};
    std::array<float, 65> obs65{};
    std::array<float, microduck::ProprioHistory5::OBS_DIM> obs330{};
    blender.reset(0, prev_tgt);

    g_alloc_count = 0;
    g_count_allocs = true;
    for (uint64_t tick = 0; tick < 10000; ++tick) {
        const uint64_t now_ns = (tick + 1) * 20'000'000ull;
        cmd.cmd_seq = static_cast<uint32_t>(tick + 1);
        cmd.timestamp_ns = now_ns;
        cmd.policy_mode = static_cast<uint8_t>((tick / 500) % 2);
        shm->cmd_channel.write(cmd);

        microduck::HalSensorFrame sf{};
        hal.read_sensors(sf);
        float grav[3] = {sf.grav[0], sf.grav[1], sf.grav[2]};
        float gyro[3] = {sf.gyro[0], sf.gyro[1], sf.gyro[2]};
        cal.apply_imu_bias(grav);
        cal.apply_gyro_bias(gyro);
        const float tilt = microduck::compute_tilt_deg_from_grav(grav);
        const auto dec = safety.evaluate(now_ns, sf.valid, sf, tilt, true, true, cmd);
        hist5.push_tick(gyro, grav, sf.joint_pos.data(), sf.joint_vel.data(), last_act.data(), cal);
        hist5.pack_obs_330(cmd.cmd_75, obs330.data());
        const float cvel[3] = {cmd.vx, cmd.vy, cmd.wz};
        microduck::assemble_velocity_obs_65(gyro, grav, sf.joint_pos.data(), sf.joint_vel.data(), last_act.data(), cvel, cal, obs65.data(), 0.0f);
        blender.notify_mode(cmd.policy_mode, prev_tgt);
        bool clipped = false;
        microduck::compute_calibrated_targets_15(raw_act.data(), prev_tgt.data(), cal, 1.0f, 0.24f, desired_tgt.data(), &clipped, true);
        blender.blend(desired_tgt, blended_tgt);
        prev_tgt = blended_tgt;
        hal.write_targets(prev_tgt);

        RobotFeedback fb{};
        fb.safety_tier = static_cast<uint8_t>(dec.tier);
        fb.torque_enabled = dec.torque_enable ? 1u : 0u;
        fb.timestamp_ns = now_ns;
        shm->feedback_channel.write(fb);

        microduck::FlightFrame ff{};
        ff.tick = tick;
        ff.timestamp_ns = now_ns;
        ff.joint_target = prev_tgt;
        recorder.record(ff);
    }
    g_count_allocs = false;
    CHECK(g_alloc_count == 0, "Heap allocation occurred inside 10,000-tick RT loop: count=" + std::to_string(g_alloc_count));
    CHECK(recorder.total_recorded() == 10000, "FlightRecorder count mismatch");
    CHECK(recorder.buffered_count() == 512, "FlightRecorder wrap capacity mismatch");
}

void test_hard_joint_limits_and_slew() {
    microduck::HardwareCalibrationData cal{};
    cal.joint_zero_offsets_rad.fill(0.05f);
    std::array<float, 15> prev_q = microduck::MOUTH_V1_DEFAULT_QPOS;
    std::array<float, 15> adv_pos{};
    adv_pos.fill(10.0f);
    std::array<float, 15> adv_neg{};
    adv_neg.fill(-10.0f);
    std::array<float, 15> out{};
    bool clipped = false;

    for (int step = 0; step < 30; ++step) {
        microduck::compute_calibrated_targets_15(adv_pos.data(), prev_q.data(), cal, 1.0f, 0.24f, out.data(), &clipped, true);
        CHECK(clipped, "Adversarial +10 rad must trigger joint-limit clip flag");
        for (int j = 0; j < 15; ++j) {
            CHECK(out[static_cast<size_t>(j)] >= microduck::MOUTH_V1_Q_MIN[static_cast<size_t>(j)] - 1e-6f
                  && out[static_cast<size_t>(j)] <= microduck::MOUTH_V1_Q_MAX[static_cast<size_t>(j)] + 1e-6f,
                  "Target violated hard joint limits (+10 rad)");
            CHECK(std::fabs(out[static_cast<size_t>(j)] - prev_q[static_cast<size_t>(j)]) <= 0.2401f, "Slew exceeded 0.24 rad/tick");
        }
        prev_q = out;
    }
    for (int step = 0; step < 30; ++step) {
        microduck::compute_calibrated_targets_15(adv_neg.data(), prev_q.data(), cal, 1.0f, 0.24f, out.data(), &clipped, true);
        CHECK(clipped, "Adversarial -10 rad must trigger joint-limit clip flag");
        for (int j = 0; j < 15; ++j) {
            CHECK(out[static_cast<size_t>(j)] >= microduck::MOUTH_V1_Q_MIN[static_cast<size_t>(j)] - 1e-6f
                  && out[static_cast<size_t>(j)] <= microduck::MOUTH_V1_Q_MAX[static_cast<size_t>(j)] + 1e-6f,
                  "Target violated hard joint limits (-10 rad)");
        }
        prev_q = out;
    }
}

void test_three_tier_safety_and_rearm() {
    microduck::SafetySupervisor sup;
    microduck::HalSensorFrame sf{};
    sf.valid = true;
    sf.battery_volts = 7.4f;
    sf.servo_temp_c.fill(30.0f);
    sf.servo_current_ma.fill(200.0f);
    sf.servo_hw_error.fill(0u);
    MotionCommand cmd{};
    cmd.cmd_seq = 1;
    uint64_t t = 1'000'000'000ull;
    cmd.timestamp_ns = t;

    // 1. Nominal
    auto d = sup.evaluate(t, true, sf, 2.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_NORMAL && d.torque_enable, "Expected SAFETY_NORMAL");

    // 2. Future-timestamp watchdog exploit (+500 ms ahead of monotonic clock!)
    cmd.timestamp_ns = t + 500'000'000ull;
    d = sup.evaluate(t, true, sf, 2.0f, true, true, cmd);
    CHECK((d.fault_flags & microduck::FAULT_CMD_TIMEOUT) != 0u && d.tier == microduck::SAFETY_SOFT_ARREST,
          "Future timestamp MUST trigger CMD_TIMEOUT -> SOFT_ARREST");
    cmd.timestamp_ns = t;

    // 3. Soft arrest (30 deg) & Damped stand (48 deg)
    d = sup.evaluate(t, true, sf, 30.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_SOFT_ARREST && d.torque_enable, "30 deg must enter SOFT_ARREST");
    d = sup.evaluate(t, true, sf, 48.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_DAMPED_STAND && d.kp_scale <= 0.45f, "48 deg must enter DAMPED_STAND");

    // 4. E-STOP -> immediate torque off in 1 tick (<= 20 ms)
    cmd.emergency_stop = 1;
    d = sup.evaluate(t, true, sf, 2.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_LIMP_TORQUE_OFF && !d.torque_enable && (d.fault_flags & microduck::FAULT_ESTOP),
          "ESTOP must disable torque in 1 tick");

    // Releasing ESTOP without explicit rearm keeps LIMP latched!
    cmd.emergency_stop = 0;
    d = sup.evaluate(t + 20'000'000ull, true, sf, 2.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_LIMP_TORQUE_OFF && !d.torque_enable, "Must stay LIMP until explicit rearm");

    // Explicit rearm restores NORMAL
    cmd.rearm_fault = 1;
    cmd.cmd_seq = 2;
    cmd.timestamp_ns = t + 40'000'000ull;
    d = sup.evaluate(cmd.timestamp_ns, true, sf, 2.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_NORMAL && d.torque_enable, "Explicit rearm should restore NORMAL");
    cmd.rearm_fault = 0;

    // 5. Thermal warn (60 C) -> DAMPED_STAND; Thermal critical (70 C) -> LIMP_TORQUE_OFF
    sf.servo_temp_c[3] = 60.0f;
    d = sup.evaluate(cmd.timestamp_ns, true, sf, 2.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_DAMPED_STAND && (d.fault_flags & microduck::FAULT_THERMAL_WARN), "60C -> thermal warn");
    sf.servo_temp_c[3] = 70.0f;
    for (int k = 0; k < 6; ++k) {
        d = sup.evaluate(cmd.timestamp_ns, true, sf, 2.0f, true, true, cmd);
    }
    CHECK(d.tier == microduck::SAFETY_LIMP_TORQUE_OFF && !d.torque_enable && (d.fault_flags & microduck::FAULT_THERMAL_CRIT),
          "70C must ramp to LIMP_TORQUE_OFF");

    // 6. Stall current (> 1500 mA for 25 ticks)
    sup.reset();
    sf.servo_temp_c.fill(30.0f);
    sf.servo_current_ma[2] = 1750.0f;
    for (int k = 0; k < 31; ++k) {
        d = sup.evaluate(cmd.timestamp_ns, true, sf, 2.0f, true, true, cmd);
    }
    CHECK(d.tier == microduck::SAFETY_LIMP_TORQUE_OFF && !d.torque_enable && (d.fault_flags & microduck::FAULT_STALL_CURRENT),
          "Sustained 1750 mA stall must trip LIMP_TORQUE_OFF");

    // 7. XL330 HW error bit -> immediate 1-tick torque off
    sup.reset();
    sf.servo_current_ma.fill(200.0f);
    sf.servo_hw_error[4] = 0x84u;
    d = sup.evaluate(cmd.timestamp_ns, true, sf, 2.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_LIMP_TORQUE_OFF && !d.torque_enable && (d.fault_flags & microduck::FAULT_SERVO_HW_ERR),
          "HW error bit must trip immediate LIMP_TORQUE_OFF");

    // 8. Sensor loss > 3 ticks (60 ms) -> LIMP_TORQUE_OFF
    sup.reset();
    sf.servo_hw_error.fill(0u);
    for (int k = 0; k < 10; ++k) {
        d = sup.evaluate(cmd.timestamp_ns, false, sf, 180.0f, true, true, cmd);
    }
    CHECK(d.tier == microduck::SAFETY_LIMP_TORQUE_OFF && !d.torque_enable && (d.fault_flags & microduck::FAULT_SENSOR_LOSS),
          "Sensor loss > 3 ticks must trip LIMP_TORQUE_OFF");

    // 9. ONNX NaN fault (2 ticks) & Deadline overrun (3 ticks > 20 ms)
    sup.reset();
    sup.report_onnx_result(false);
    sup.report_onnx_result(false);
    for (int k = 0; k < 6; ++k) d = sup.evaluate(cmd.timestamp_ns, true, sf, 2.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_LIMP_TORQUE_OFF && (d.fault_flags & microduck::FAULT_ONNX_NAN), "2 ONNX NaNs -> LIMP");

    sup.reset();
    sup.report_loop_duration_us(24000.0f);
    sup.report_loop_duration_us(24000.0f);
    sup.report_loop_duration_us(24000.0f);
    d = sup.evaluate(cmd.timestamp_ns, true, sf, 2.0f, true, true, cmd);
    CHECK(d.tier == microduck::SAFETY_DAMPED_STAND && (d.fault_flags & microduck::FAULT_DEADLINE_OVERRUN),
          "3 consecutive deadline overruns -> DAMPED_STAND");
}

void test_dynamixel_protocol2_loopback() {
    // Guard against scrambled servo IDs: must match Pollen duck-ipc-proto::JOINT_IDS verbatim
    // [left_leg: 20..24, neck/head/mouth: 30..34, right_leg: 10..14] (factory ID 1 & IMU ID 200 absent).
    static constexpr std::array<uint8_t, MICRODUCK_NUM_DOFS> EXPECTED_POLLEN_IDS = {
        20, 21, 22, 23, 24,
        30, 31, 32, 33, 34,
        10, 11, 12, 13, 14
    };
    CHECK(microduck::dxl2::DEFAULT_SERVO_IDS == EXPECTED_POLLEN_IDS,
          "DEFAULT_SERVO_IDS must match Pollen duck-ipc-proto::JOINT_IDS");
    for (uint8_t sid : microduck::dxl2::DEFAULT_SERVO_IDS) {
        CHECK(sid != 1u && sid != 200u, "Servo IDs must exclude factory ID 1 and imu_to_dxl ID 200");
    }

    // Path A: PollenSocketBridgeTransport must fail closed and target /run/robotd.sock
    microduck::PollenSocketBridgeTransport ps_stub;
    CHECK(ps_stub.sock_path() == "/run/robotd.sock", "PollenSocketBridgeTransport default socket must be /run/robotd.sock");
    CHECK(!ps_stub.open() && !ps_stub.is_connected(), "PollenSocketBridgeTransport must refuse raw joint streaming under Path A");

    auto stream = std::make_shared<MockDxlLoopbackStream>();
    auto imu = std::make_shared<microduck::MockImuSource>();
    microduck::DynamixelTransport dxl("/dev/null", 1000000, stream, imu);
    CHECK(dxl.open() && dxl.is_connected(), "Loopback DynamixelTransport must open cleanly");

    std::array<bool, MICRODUCK_NUM_DOFS> present{};
    CHECK(dxl.ping_servos(present), "All 15 mock servos must answer Protocol 2.0 PING");

    CHECK(dxl.set_damping_profile(0.4f, 650u), "set_damping_profile failed");
    CHECK(stream->p_gain == 80u && stream->goal_current_ma == 650u, "P-gain/current registers mismatch");

    CHECK(dxl.set_torque_enable(true) && stream->torque_state == 1u, "Torque enable failed");
    std::array<float, MICRODUCK_NUM_DOFS> cmd_q = microduck::MOUTH_V1_DEFAULT_QPOS;
    cmd_q[9] = 0.25f;
    CHECK(dxl.write_targets(cmd_q), "SYNC_WRITE failed");
    CHECK(stream->last_goal_ids[9] == 34u, "Index 9 (mouth) must address Dynamixel ID 34");
    CHECK(std::abs(stream->last_goal_ticks[9] - microduck::dxl2::rad_to_xl330_ticks(0.25f)) <= 1, "Goal ticks mismatch");

    microduck::HalSensorFrame sf{};
    CHECK(dxl.read_sensors(sf) && sf.valid, "SYNC_READ failed");
    CHECK(std::fabs(sf.battery_volts - 7.4f) < 0.05f && std::fabs(sf.servo_temp_c[0] - 34.0f) < 0.5f, "Telemetry values mismatch");

    // Corrupted CRC & dropped packet MUST fail cleanly
    stream->corrupt_next_crc = true;
    CHECK(!dxl.read_sensors(sf) && !sf.valid, "Corrupted CRC must be rejected");
    stream->drop_next_reply = true;
    CHECK(!dxl.read_sensors(sf) && !sf.valid, "Bus timeout/drop must be rejected");

    // Emergency limp disables torque
    CHECK(dxl.emergency_limp() && stream->torque_state == 0u && !dxl.torque_enabled_state(), "emergency_limp must set TORQUE_ENABLE=0");
}

void test_flight_recorder_and_cosine_blend() {
    microduck::FlightRecorder<64> rec;
    for (uint64_t i = 0; i < 100; ++i) {
        microduck::FlightFrame f{};
        f.tick = i;
        f.tilt_deg = static_cast<float>(i) * 0.1f;
        rec.record(f);
    }
    CHECK(rec.buffered_count() == 64, "Expected 64 buffered frames");
    microduck::FlightFrame oldest{}, newest{};
    CHECK(rec.read_chronological(0, oldest) && oldest.tick == 36, "Oldest wrapped tick must be 36");
    CHECK(rec.read_chronological(63, newest) && newest.tick == 99, "Newest tick must be 99");
    const auto csv_p = (std::filesystem::temp_directory_path() / "microduck_unit_flight.csv").string();
    const auto bin_p = (std::filesystem::temp_directory_path() / "microduck_unit_flight.bin").string();
    CHECK(rec.dump_csv(csv_p) && rec.dump_binary(bin_p), "FlightRecorder CSV/binary dump failed");
    std::filesystem::remove(csv_p);
    std::filesystem::remove(bin_p);

    // CosinePolicyBlender continuity check
    microduck::CosinePolicyBlender blender(10);
    std::array<float, 15> q_a{}, q_b{}, prev{}, out{};
    q_a.fill(0.0f);
    q_b.fill(0.40f);
    blender.reset(0, q_a);
    blender.notify_mode(1, q_a);
    prev = q_a;
    for (int k = 0; k < 10; ++k) {
        blender.blend(q_b, out);
        CHECK(std::fabs(out[0] - prev[0]) <= 0.07f, "Cosine blend step too sharp");
        prev = out;
    }
    CHECK(std::fabs(out[0] - 0.40f) < 1e-5f && !blender.is_blending(), "Cosine blend must finish at target");
}

void test_strict_json_and_preflight() {
    microduck::HardwareCalibrationData cal{};
    // Reject trailing garbage after number ("0.01abc")
    CHECK(!cal.load_from_json_string(
        R"({"imu_roll_bias_rad": 0.01abc, "imu_pitch_bias_rad": 0.0, "brownout_cutoff_v": 6.5, "joint_zero_offsets_rad": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]})"
    ), "Parser must reject trailing garbage on number");
    // Reject missing required joint_zero_offsets_rad
    CHECK(!cal.load_from_json_string(
        R"({"imu_roll_bias_rad": 0.0, "imu_pitch_bias_rad": 0.0, "brownout_cutoff_v": 6.5})"
    ), "Parser must reject missing joint_zero_offsets_rad");
    // Accept nested metadata object cleanly (previously broke substring find('}')!)
    CHECK(cal.load_from_json_string(
        R"({"meta": {"nested": {"a": 1}}, "imu_roll_bias_rad": 0.01, "imu_pitch_bias_rad": -0.01, "brownout_cutoff_v": 6.5, "joint_zero_offsets_rad": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]})"
    ), "Parser must handle nested JSON objects cleanly");

    // Preflight PASS & FAIL checks
    auto stream = std::make_shared<MockDxlLoopbackStream>();
    auto imu = std::make_shared<microduck::MockImuSource>();
    microduck::DynamixelTransport dxl("/dev/null", 1000000, stream, imu);
    dxl.open();
    microduck::HardwareCalibrationData zero_cal{};
    auto rep_ok = microduck::run_preflight_check(dxl, zero_cal);
    CHECK(rep_ok.passed && !dxl.torque_enabled_state(), "Clean bench preflight must PASS with torque OFF");

    stream->sim_voltage_dv = 66; // 6.6 V < 7.0 V
    CHECK(!microduck::run_preflight_check(dxl, zero_cal).passed, "Preflight must FAIL on 6.6 V battery");
    stream->sim_voltage_dv = 74;
    stream->sim_temp_c = 55; // >= 50 C
    CHECK(!microduck::run_preflight_check(dxl, zero_cal).passed, "Preflight must FAIL on 55 C servo temp");
    stream->sim_temp_c = 32;
    imu->set_state({0, 0, 0}, {0.20f, 0.0f, -0.98f}, true); // ~11.5 deg tilt > 5 deg
    CHECK(!microduck::run_preflight_check(dxl, zero_cal).passed, "Preflight must FAIL on tilted robot");

    // TemporalActionEnsembler parity
    microduck::TemporalActionEnsemblerCpp ens(4, 2, 0.08f);
    const float c1[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const float c2[8] = {2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f, 14.0f, 16.0f};
    ens.push_chunk(c1, 8);
    ens.push_chunk(c2, 8);
    float out2[2]{};
    CHECK(ens.compute_action(out2, 2), "TemporalActionEnsembler compute failed");
    const float w0 = 1.0f;
    const float w1 = std::exp(-0.08f);
    const float exp0 = (w0 * 2.0f + w1 * 3.0f) / (w0 + w1);
    CHECK(std::fabs(out2[0] - exp0) < 1e-5f, "TemporalActionEnsembler weighted average mismatch");

    // SHM ABI check
    auto shm = std::make_unique<DuckSharedMemory>();
    shm->stamp_abi_header();
    CHECK(shm->is_abi_valid(), "Stamped SHM ABI must validate");
    shm->header.abi_version.store(999u, std::memory_order_release);
    CHECK(!shm->is_abi_valid(), "Corrupted SHM ABI version must fail validation");
}

void test_imu_to_dxl_sflp_and_stale_tracker() {
    // IEEE 754 binary16 parity with Pollen duck-control/src/imu.rs
    CHECK(microduck::dxl2::half_to_float(0x0000u) == 0.0f, "half(0x0000) must be 0");
    CHECK(microduck::dxl2::half_to_float(0x3C00u) == 1.0f, "half(0x3C00) must be 1");
    CHECK(microduck::dxl2::half_to_float(0xBC00u) == -1.0f, "half(0xBC00) must be -1");
    CHECK(std::fabs(microduck::dxl2::half_to_float(0x3800u) - 0.5f) < 1e-6f, "half(0x3800) must be 0.5");

    microduck::dxl2::ImuToDxlSflpDecoder dec(microduck::dxl2::ImuToDxlSflpDecoder::BETA_MOUNT);
    uint8_t zero_blk[microduck::dxl2::IMU_BLOCK_LEN]{};
    std::array<float, 3> gyro{}, grav{};
    std::array<float, 4> quat{};
    dec.decode(zero_blk, gyro, grav, quat);
    CHECK(!dec.ready(), "All-zero block must not count as live SFLP sample");
    CHECK(std::fabs(grav[2] + 1.0f) < 1e-5f, "Default BETA_MOUNT upright gravity must be [0,0,-1]");

    uint8_t live_blk[microduck::dxl2::IMU_BLOCK_LEN]{};
    live_blk[6] = 0x00u; live_blk[7] = 0x30u; // x = 0.125 in binary16
    for (int i = 0; i < 24; ++i) dec.decode(live_blk, gyro, grav, quat);
    CHECK(!dec.ready(), "ready() must stay false until 25th live SFLP sample");
    dec.decode(live_blk, gyro, grav, quat);
    CHECK(dec.ready(), "ready() must flip true at 25th live SFLP sample");
    const float gnorm = std::sqrt(grav[0] * grav[0] + grav[1] * grav[1] + grav[2] * grav[2]);
    CHECK(std::fabs(gnorm - 1.0f) < 1e-4f, "Steady-state gravity must be unit length");

    // Zero block must hold last good quaternion
    const auto held_q = quat;
    dec.decode(zero_blk, gyro, grav, quat);
    CHECK(std::fabs(quat[1] - held_q[1]) < 1e-6f, "Zero block must hold last good quaternion");

    // StaleImuTracker flags at STALE_RUN_WARN = 25 consecutive identical repeats
    microduck::dxl2::StaleImuTracker tracker;
    CHECK(tracker.observe(live_blk) == 0u, "First block must report run=0");
    uint64_t run = 0u;
    for (int i = 0; i < 25; ++i) run = tracker.observe(live_blk);
    CHECK(run == 25u && tracker.total() == 25u, "25 identical repeats must hit STALE_RUN_WARN=25");
}

void test_fast_sync_read_0x8a_and_eeprom_check() {
    auto stream = std::make_shared<MockDxlLoopbackStream>();
    for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
        stream->sim_return_delay[i] = 250u; // factory default bug!
        stream->sim_shutdown[i] = 0u;
    }
    stream->sim_return_delay[0] = 250u;
    stream->sim_imu_block[6] = 0x00u; stream->sim_imu_block[7] = 0x30u; // live x=0.125
    stream->sim_voltage_dv = 76u;
    stream->sim_temp_c = 38u;

    microduck::DynamixelTransport dxl("/dev/null", 1000000, stream, nullptr);
    CHECK(dxl.open(), "Fast Sync Read loopback must open");

    // EEPROM audit must disable torque first and repair all 30 mismatched registers + 2 knee homing_offsets (-512)
    size_t fixed = 0u;
    CHECK(dxl.verify_and_fix_eeprom(fixed, true), "verify_and_fix_eeprom failed");
    CHECK(fixed == MICRODUCK_NUM_DOFS * 2u + 2u, "Expected 32 EEPROM register repairs (return_delay + shutdown + 2 knee homing_offsets)");
    CHECK(stream->torque_state == 0u, "verify_and_fix_eeprom must disable torque before EEPROM writes");
    for (size_t i = 0; i < MICRODUCK_NUM_DOFS; ++i) {
        CHECK(stream->sim_return_delay[i] == 0u && stream->sim_shutdown[i] == 52u, "EEPROM repair values wrong");
        const uint8_t sid = microduck::dxl2::DEFAULT_SERVO_IDS[i];
        CHECK(stream->sim_homing_offset[i] == microduck::dxl2::expected_homing_offset(sid), "Knee homing_offset mismatch");
    }
    CHECK(dxl.verify_and_fix_eeprom(fixed, true) && fixed == 0u, "Second EEPROM pass must report 0 fixes");

    // Byte stuffing / unstuffing round-trip (Protocol 2.0 FF FF FD -> FF FF FD FD)
    const uint8_t raw_seq[6] = {0x01u, 0xFFu, 0xFFu, 0xFDu, 0x02u, 0x03u};
    uint8_t stuffed[16]{}, unstuffed[16]{};
    const size_t sn = microduck::dxl2::stuff_bytes(raw_seq, sizeof(raw_seq), stuffed, sizeof(stuffed));
    CHECK(sn == 7u && stuffed[4] == 0xFDu, "Byte stuffing must insert 0xFD after FF FF FD");
    const size_t un = microduck::dxl2::unstuff_bytes(stuffed, sn, unstuffed, sizeof(unstuffed));
    CHECK(un == sizeof(raw_seq) && std::memcmp(raw_seq, unstuffed, sizeof(raw_seq)) == 0, "Unstuff round-trip mismatch");

    // Missing/zero voltage must fail closed (never fabricate 7.4V!)
    stream->sim_voltage_dv = 0u;
    microduck::HalSensorFrame bad_v_sf{};
    CHECK(!dxl.read_sensors(bad_v_sf) && !bad_v_sf.valid, "0.0 V telemetry must fail closed instead of fabricating 7.4 V");
    stream->sim_voltage_dv = 76u;

    // Single 16-device Fast Sync Read (0x8A) + slow sensors (addr 144, len 3)
    microduck::dxl2::ImuToDxlSflpDecoder dec(microduck::dxl2::ImuToDxlSflpDecoder::BETA_MOUNT);
    microduck::dxl2::StaleImuTracker stale;
    microduck::HalSensorFrame sf{};
    bool stale_fault = false;
    CHECK(dxl.read_fast_sync_16dev(sf, dec, stale, stale_fault) && sf.valid, "Fast Sync Read 0x8A failed");
    CHECK(!stale_fault, "First IMU sample must not trigger stale fault");
    CHECK(std::fabs(sf.servo_current_ma[0] - 220.0f) < 0.5f, "Fast Sync current mismatch");
    CHECK(dxl.read_slow_sensors(sf), "read_slow_sensors failed");
    CHECK(std::fabs(sf.battery_volts - 7.6f) < 0.05f && std::fabs(sf.servo_temp_c[0] - 38.0f) < 0.5f, "Slow sensor mismatch");
    for (int i = 0; i < 25; ++i) {
        CHECK(dxl.read_fast_sync_16dev(sf, dec, stale, stale_fault), "Repeated Fast Sync Read failed");
    }
    CHECK(stale_fault, "25 repeated identical IMU blocks must assert imu_stale_fault");
}

} // namespace

int main() {
    test_zero_heap_alloc_10k_ticks();
    test_hard_joint_limits_and_slew();
    test_three_tier_safety_and_rearm();
    test_dynamixel_protocol2_loopback();
    test_imu_to_dxl_sflp_and_stale_tracker();
    test_fast_sync_read_0x8a_and_eeprom_check();
    test_flight_recorder_and_cosine_blend();
    test_strict_json_and_preflight();
    if (g_failures == 0) {
        std::cout << "[PASS] All C++20 robotd RT safety, Protocol 2.0 HAL, zero-alloc, preflight & JSON unit tests passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " C++20 robotd unit test(s) failed.\n";
    return 1;
}
