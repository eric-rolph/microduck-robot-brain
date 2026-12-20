#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "duck_shm.hpp"
#include "hardware_transport.hpp"

namespace microduck {

/// Deterministic 3-tier hardware safety supervisor (NORMAL -> SOFT_ARREST -> DAMPED_STAND -> LIMP_TORQUE_OFF).
/// Strictly zero heap allocations, noexcept, and designed for 50 Hz Core-3 RT loops.
struct SafetyConfig {
    float balance_arrest_deg{25.0f};
    float damped_stand_deg{42.0f};
    float fall_latch_deg{58.0f};
    float fall_clear_deg{15.0f};
    int fall_clear_ticks{25};

    float brownout_cutoff_v{6.5f};
    float brownout_hysteresis_v{0.30f};
    int brownout_persist_ticks{4};
    float brownout_hard_collapse_v{5.80f};

    float thermal_warn_c{58.0f};
    float thermal_warn_clear_c{54.0f};
    float thermal_crit_c{68.0f};

    float stall_current_ma{1500.0f};
    int stall_persist_ticks{25}; // 500 ms @ 50 Hz

    int sensor_loss_limp_ticks{3}; // 60 ms @ 50 Hz
    int onnx_nan_limp_ticks{2};
    int overrun_damped_ticks{3};   // >= 3 consecutive ticks > 20 ms
    float single_overrun_limp_us{50000.0f}; // > 50 ms single overrun -> immediate LIMP

    uint64_t cmd_timeout_ns{250'000'000ull};      // 250 ms stale timeout
    uint64_t cmd_future_skew_ns{50'000'000ull};   // 50 ms max future timestamp tolerance
    int limp_ramp_ticks{5};                       // <= 100 ms Kp ramp to 0 on non-immediate LIMP
};

struct SafetyDecision {
    SafetyTier tier{SAFETY_NORMAL};
    uint32_t fault_flags{FAULT_NONE};
    bool torque_enable{true};
    bool immediate_torque_off{false};
    bool force_neutral_targets{false};
    float kp_scale{1.0f};
    float slew_scale{1.0f};
    uint16_t current_limit_ma{1000};
    float max_temp_c{28.0f};
    float max_current_ma{0.0f};
};

class SafetySupervisor {
public:
    explicit SafetySupervisor(SafetyConfig cfg = {}) noexcept : cfg_(cfg) {}

    void reset() noexcept {
        brownout_low_ticks_ = 0;
        brownout_latched_ = false;
        fall_latched_ = false;
        upright_recovery_ticks_ = 0;
        thermal_warn_latched_ = false;
        thermal_crit_latched_ = false;
        stall_ticks_.fill(0);
        stall_latched_ = false;
        hw_err_latched_ = false;
        sensor_loss_ticks_ = 0;
        sensor_loss_latched_ = false;
        onnx_nan_ticks_ = 0;
        onnx_fault_latched_ = false;
        overrun_consec_ticks_ = 0;
        overrun_limp_latched_ = false;
        estop_latched_ = false;
        limp_latched_ = false;
        limp_ramp_step_ = 0;
        last_cmd_seq_ = 0;
        last_cmd_rx_ns_ = 0;
        has_seen_seq_ = false;
    }

    void report_onnx_result(bool ok_and_finite) noexcept {
        if (ok_and_finite) {
            onnx_nan_ticks_ = 0;
        } else {
            if (++onnx_nan_ticks_ >= cfg_.onnx_nan_limp_ticks) {
                onnx_fault_latched_ = true;
                limp_latched_ = true;
            }
        }
    }

    void report_loop_duration_us(float loop_us) noexcept {
        if (loop_us > cfg_.single_overrun_limp_us) {
            overrun_consec_ticks_ = cfg_.overrun_damped_ticks;
            overrun_limp_latched_ = true;
            limp_latched_ = true;
        } else if (loop_us > 20000.0f) {
            ++overrun_consec_ticks_;
        } else {
            overrun_consec_ticks_ = 0;
        }
    }

    SafetyDecision evaluate(
        uint64_t now_ns,
        bool sensor_ok,
        const HalSensorFrame& sf,
        float tilt_deg,
        bool has_valid_cmd,
        bool cmd_finite,
        const MotionCommand& cmd
    ) noexcept {
        SafetyDecision d{};

        // 1. Sensor loss watchdog (> 3 consecutive ticks = 60 ms -> LIMP_TORQUE_OFF)
        if (!sensor_ok) {
            d.fault_flags |= FAULT_SENSOR_LOSS;
            if (++sensor_loss_ticks_ > cfg_.sensor_loss_limp_ticks) {
                sensor_loss_latched_ = true;
                limp_latched_ = true;
            }
        } else {
            sensor_loss_ticks_ = 0;
        }

        // 2. Command watchdog (rejects zero ts, stale > 250ms, AND future ts > now + 50ms, plus local receipt freshness)
        if (has_valid_cmd && cmd.cmd_seq != 0u && (!has_seen_seq_ || cmd.cmd_seq != last_cmd_seq_)) {
            last_cmd_seq_ = cmd.cmd_seq;
            last_cmd_rx_ns_ = now_ns;
            has_seen_seq_ = true;
        }
        const bool ts_zero = (cmd.timestamp_ns == 0ull);
        const bool ts_stale = (now_ns >= cmd.timestamp_ns) && ((now_ns - cmd.timestamp_ns) > cfg_.cmd_timeout_ns);
        const bool ts_future = (cmd.timestamp_ns > now_ns) && ((cmd.timestamp_ns - now_ns) > cfg_.cmd_future_skew_ns);
        const bool rx_stale = has_seen_seq_ && (now_ns > last_cmd_rx_ns_) && ((now_ns - last_cmd_rx_ns_) > cfg_.cmd_timeout_ns);
        const bool cmd_timed_out = (!has_valid_cmd) || (!cmd_finite) || ts_zero || ts_stale || ts_future || rx_stale;
        if (cmd_timed_out) {
            d.fault_flags |= FAULT_CMD_TIMEOUT;
        }

        // 3. Emergency stop
        if (has_valid_cmd && cmd.emergency_stop != 0u) {
            estop_latched_ = true;
            limp_latched_ = true;
            d.immediate_torque_off = true;
        }

        // 4. Electrical, attitude, thermal, stall-current, and XL330 HW error supervision
        bool hard_collapse_now = false;
        if (sensor_ok) {
            // Brownout Schmitt trigger + immediate collapse arrest
            if (sf.battery_volts < cfg_.brownout_hard_collapse_v) {
                brownout_low_ticks_ = cfg_.brownout_persist_ticks;
                brownout_latched_ = true;
                limp_latched_ = true;
                hard_collapse_now = true;
                d.immediate_torque_off = true;
            } else if (sf.battery_volts < cfg_.brownout_cutoff_v) {
                if (++brownout_low_ticks_ >= cfg_.brownout_persist_ticks) {
                    brownout_latched_ = true;
                }
            } else {
                brownout_low_ticks_ = 0;
                if (brownout_latched_ && sf.battery_volts >= cfg_.brownout_cutoff_v + cfg_.brownout_hysteresis_v) {
                    brownout_latched_ = false;
                }
            }

            // Fall latch (> 58 deg -> LIMP_TORQUE_OFF; clear only after 25 upright ticks < 15 deg + explicit rearm)
            if (tilt_deg > cfg_.fall_latch_deg) {
                fall_latched_ = true;
                limp_latched_ = true;
                upright_recovery_ticks_ = 0;
            } else if (fall_latched_) {
                if (tilt_deg < cfg_.fall_clear_deg) {
                    if (++upright_recovery_ticks_ >= cfg_.fall_clear_ticks) {
                        fall_latched_ = false;
                    }
                } else {
                    upright_recovery_ticks_ = 0;
                }
            }

            // Per-servo thermal, stall current, & XL330 hardware error checks
            float max_t = 0.0f;
            float max_i = 0.0f;
            bool any_hw = false;
            for (int j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
                const float tj = std::isfinite(sf.servo_temp_c[static_cast<size_t>(j)]) ? sf.servo_temp_c[static_cast<size_t>(j)] : 100.0f;
                const float ij = std::isfinite(sf.servo_current_ma[static_cast<size_t>(j)]) ? std::fabs(sf.servo_current_ma[static_cast<size_t>(j)]) : 3000.0f;
                max_t = std::max(max_t, tj);
                max_i = std::max(max_i, ij);
                if (ij > cfg_.stall_current_ma) {
                    if (++stall_ticks_[static_cast<size_t>(j)] >= cfg_.stall_persist_ticks) {
                        stall_latched_ = true;
                        limp_latched_ = true;
                    }
                } else {
                    stall_ticks_[static_cast<size_t>(j)] = 0;
                }
                if (sf.servo_hw_error[static_cast<size_t>(j)] != 0u) {
                    any_hw = true;
                }
            }
            d.max_temp_c = max_t;
            d.max_current_ma = max_i;

            if (max_t >= cfg_.thermal_crit_c) {
                thermal_crit_latched_ = true;
                thermal_warn_latched_ = true;
                limp_latched_ = true;
            } else if (max_t >= cfg_.thermal_warn_c) {
                thermal_warn_latched_ = true;
            } else if (thermal_warn_latched_ && max_t <= cfg_.thermal_warn_clear_c) {
                thermal_warn_latched_ = false;
                if (thermal_crit_latched_ && max_t <= cfg_.thermal_warn_clear_c) {
                    thermal_crit_latched_ = false;
                }
            }

            if (any_hw) {
                hw_err_latched_ = true;
                limp_latched_ = true;
                d.immediate_torque_off = true;
            }
        }

        // 5. Explicit cleared-fault re-arm handshake required to exit LIMP_TORQUE_OFF
        if (limp_latched_ && has_valid_cmd && cmd.rearm_fault != 0u && cmd.emergency_stop == 0u) {
            const bool sensors_safe = sensor_ok
                && !hard_collapse_now
                && !brownout_latched_
                && !fall_latched_
                && (tilt_deg < cfg_.fall_clear_deg)
                && (d.max_temp_c <= cfg_.thermal_warn_clear_c);
            bool hw_clear_now = true;
            for (uint8_t e : sf.servo_hw_error) {
                if (e != 0u) hw_clear_now = false;
            }
            if (sensors_safe && hw_clear_now) {
                estop_latched_ = false;
                stall_latched_ = false;
                stall_ticks_.fill(0);
                hw_err_latched_ = false;
                sensor_loss_latched_ = false;
                onnx_fault_latched_ = false;
                onnx_nan_ticks_ = 0;
                overrun_limp_latched_ = false;
                overrun_consec_ticks_ = 0;
                limp_latched_ = false;
                limp_ramp_step_ = 0;
            }
        }

        // 6. Populate fault bitmask
        if (estop_latched_) d.fault_flags |= FAULT_ESTOP;
        if (fall_latched_) d.fault_flags |= FAULT_FALL;
        if (brownout_latched_) d.fault_flags |= FAULT_BROWNOUT;
        if (sensor_loss_latched_) d.fault_flags |= FAULT_SENSOR_LOSS;
        if (thermal_warn_latched_) d.fault_flags |= FAULT_THERMAL_WARN;
        if (thermal_crit_latched_) d.fault_flags |= FAULT_THERMAL_CRIT;
        if (stall_latched_) d.fault_flags |= FAULT_STALL_CURRENT;
        if (hw_err_latched_) d.fault_flags |= FAULT_SERVO_HW_ERR;
        if (onnx_fault_latched_) d.fault_flags |= FAULT_ONNX_NAN;
        if (overrun_limp_latched_ || overrun_consec_ticks_ >= cfg_.overrun_damped_ticks) {
            d.fault_flags |= FAULT_DEADLINE_OVERRUN;
        }

        // 7. Compute deterministic 3-tier output profile
        if (limp_latched_) {
            d.tier = SAFETY_LIMP_TORQUE_OFF;
            d.force_neutral_targets = true;
            if (d.immediate_torque_off || limp_ramp_step_ >= cfg_.limp_ramp_ticks) {
                d.torque_enable = false;
                d.kp_scale = 0.0f;
                d.current_limit_ma = 0u;
                d.slew_scale = 0.0f;
                limp_ramp_step_ = cfg_.limp_ramp_ticks;
            } else {
                ++limp_ramp_step_;
                const float frac = 1.0f - static_cast<float>(limp_ramp_step_) / static_cast<float>(std::max(1, cfg_.limp_ramp_ticks));
                d.torque_enable = (frac > 0.01f);
                d.kp_scale = std::max(0.0f, 0.4f * frac);
                d.current_limit_ma = static_cast<uint16_t>(350.0f * frac);
                d.slew_scale = 0.5f;
            }
            return d;
        }

        limp_ramp_step_ = 0;
        const bool damped_trigger = brownout_latched_
            || (sensor_ok && tilt_deg > cfg_.damped_stand_deg)
            || thermal_warn_latched_
            || (overrun_consec_ticks_ >= cfg_.overrun_damped_ticks);
        if (damped_trigger) {
            d.tier = SAFETY_DAMPED_STAND;
            d.torque_enable = true;
            d.force_neutral_targets = (brownout_latched_ || (sensor_ok && tilt_deg > cfg_.damped_stand_deg) || overrun_consec_ticks_ >= cfg_.overrun_damped_ticks);
            d.kp_scale = 0.40f;
            d.slew_scale = 0.60f;
            d.current_limit_ma = 650u;
            return d;
        }

        const bool soft_trigger = (!sensor_ok) || cmd_timed_out || (tilt_deg > cfg_.balance_arrest_deg);
        if (soft_trigger) {
            d.tier = SAFETY_SOFT_ARREST;
            d.torque_enable = true;
            d.force_neutral_targets = false;
            d.kp_scale = 1.0f;
            d.slew_scale = 1.0f;
            d.current_limit_ma = 1000u;
            return d;
        }

        d.tier = SAFETY_NORMAL;
        d.torque_enable = true;
        d.kp_scale = 1.0f;
        d.slew_scale = 1.0f;
        d.current_limit_ma = 1000u;
        return d;
    }

    bool is_limp_latched() const noexcept { return limp_latched_; }

private:
    SafetyConfig cfg_;
    int brownout_low_ticks_{0};
    bool brownout_latched_{false};
    bool fall_latched_{false};
    int upright_recovery_ticks_{0};
    bool thermal_warn_latched_{false};
    bool thermal_crit_latched_{false};
    std::array<int, MICRODUCK_NUM_DOFS> stall_ticks_{};
    bool stall_latched_{false};
    bool hw_err_latched_{false};
    int sensor_loss_ticks_{0};
    bool sensor_loss_latched_{false};
    int onnx_nan_ticks_{0};
    bool onnx_fault_latched_{false};
    int overrun_consec_ticks_{0};
    bool overrun_limp_latched_{false};
    bool estop_latched_{false};
    bool limp_latched_{false};
    int limp_ramp_step_{0};
    uint32_t last_cmd_seq_{0};
    uint64_t last_cmd_rx_ns_{0};
    bool has_seen_seq_{false};
};

/// Zero-allocation 10-tick (200 ms) cosine cross-fade policy blender for C++20 multi-policy transitions.
class CosinePolicyBlender {
public:
    explicit CosinePolicyBlender(int blend_ticks = 10) noexcept
        : blend_ticks_(std::max(1, blend_ticks)) {}

    void reset(uint8_t initial_mode, const std::array<float, MICRODUCK_NUM_DOFS>& initial_target) noexcept {
        active_mode_ = initial_mode;
        from_target_ = initial_target;
        tick_ = blend_ticks_;
    }

    void notify_mode(uint8_t requested_mode, const std::array<float, MICRODUCK_NUM_DOFS>& current_target) noexcept {
        if (requested_mode != active_mode_) {
            active_mode_ = requested_mode;
            from_target_ = current_target;
            tick_ = 0;
        }
    }

    void blend(
        const std::array<float, MICRODUCK_NUM_DOFS>& desired_target,
        std::array<float, MICRODUCK_NUM_DOFS>& out_target
    ) noexcept {
        if (tick_ >= blend_ticks_) {
            out_target = desired_target;
            return;
        }
        ++tick_;
        const float u = static_cast<float>(tick_) / static_cast<float>(blend_ticks_);
        const float w = 0.5f * (1.0f - std::cos(3.14159265359f * u));
        for (size_t j = 0; j < MICRODUCK_NUM_DOFS; ++j) {
            out_target[j] = (1.0f - w) * from_target_[j] + w * desired_target[j];
        }
    }

    bool is_blending() const noexcept { return tick_ < blend_ticks_; }
    uint8_t active_mode() const noexcept { return active_mode_; }

private:
    int blend_ticks_{10};
    int tick_{10};
    uint8_t active_mode_{0};
    std::array<float, MICRODUCK_NUM_DOFS> from_target_{};
};

} // namespace microduck
