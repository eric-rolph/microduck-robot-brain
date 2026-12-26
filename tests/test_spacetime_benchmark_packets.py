"""Exercise the eight-clip diagnostic without loading a model or running MuJoCo."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from scripts import benchmark_spacetime_retarget as bench


def packet(tick):
    def reading(name):
        def convert(dtype):
            if dtype != "float32":
                raise ValueError(dtype)
            return (name, tick)

        return SimpleNamespace(astype=convert)

    return SimpleNamespace(**{k: reading(k) for k in ("gyro", "grav", "qpos", "qvel")})


class PacketTests(unittest.TestCase):
    def test_both_references_start_from_reset_without_editing_plant_data(self):
        for clip in ("input", "output"):
            plant = Mock(spec_set=["reset"])
            player = Mock(spec_set=["start"])
            initial = packet(0)
            plant.reset.return_value = initial
            dr = object()
            sensor = bench._start_rollout(plant, player, clip, seed=107, dr=dr)
            self.assertIs(sensor, initial)
            plant.reset.assert_called_once_with(seed=107, dr_config=dr)
            player.start.assert_called_once_with(clip, start_frame=0)

    def test_first_and_next_ticks_use_one_complete_packet_each(self):
        plant = Mock(spec_set=["reset", "step"])
        player = Mock(spec_set=["start", "step"])
        packets = [packet(i) for i in range(4)]
        plant.reset.return_value = packets[0]
        plant.step.side_effect = packets[1:]
        player.step.side_effect = [(False, 10, 40), (False, 11, 41), (True, 12, 42)]
        sensor = bench._start_rollout(plant, player, "input", seed=101, dr=None)
        for i in range(3):
            done, sensor = bench._control_tick(plant, player, sensor, max_slew_rad=0.24)
            self.assertIs(done, i == 2)
            self.assertIs(sensor, packets[i + 1])
            player.step.assert_called_with(
                gyro=("gyro", i), grav=("grav", i), qpos=("qpos", i),
                prev_qvel=("qvel", i), max_action_slew=0.24, clamp_joint_limits=True,
            )
        self.assertEqual(plant.step.call_args_list, [call(10+i, raw_action=40+i) for i in range(3)])

    def test_controller_failure_does_not_advance_plant(self):
        plant, player = Mock(), Mock()
        player.step.side_effect = ValueError("controller rejected packet")
        with self.assertRaisesRegex(ValueError, "controller rejected packet"):
            bench._control_tick(plant, player, packet(0), max_slew_rad=0.24)
        plant.step.assert_not_called()


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"clip-{i}" for i in range(10)]
        self.labels = ["locomotion", "expressive"] * 5
        self.before = [{"max_slew_rad_per_tick": v} for v in (3, 5, 1, 0, 4, 2, 3, 1, 2, 4)]

    def test_top_four_in_each_original_class_keep_bank_order_on_ties(self):
        self.assertEqual(bench._select_subset(self.ids, self.labels, self.before), [4, 0, 6, 8, 1, 9, 5, 7])

    def test_ambiguous_or_missing_groups_fail_before_scoring(self):
        for ids, labels in (
            (self.ids[:-1] + self.ids[:1], self.labels),
            (self.ids, self.labels[:-1]),
            (self.ids, ["locomotion"] * 7 + ["expressive"] * 3),
            (self.ids, ["unknown"] + self.labels[1:]),
        ):
            with self.subTest(ids=ids, labels=labels), self.assertRaises(ValueError):
                bench._select_subset(ids, labels, self.before)

    def test_policy_and_clip_indices_are_paired_and_missing_policy_has_no_result(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.bin"
            path.write_bytes(b"unchanged")
            before, after = Path("original"), Path("optimized")
            subset = bench._select_subset(self.ids, self.labels, self.before)
            policies = {"found": path, "missing": path.with_name("missing.bin")}
            with (
                patch.object(bench, "CANDIDATES", policies),
                patch.object(bench, "HELD_OUT_BANK", before),
                patch.object(bench, "_eval_closed_loop_subset", side_effect=[{"v": 1}, {"v": 2}]) as evaluate,
            ):
                result = bench._compare_policies(after, subset)
            self.assertEqual(evaluate.call_args_list, [call(path, before, subset), call(path, after, subset)])
            self.assertEqual(set(result), {"found"})
            self.assertEqual(result["found"]["policy_sha256"], hashlib.sha256(b"unchanged").hexdigest())
            self.assertEqual(result["found"]["before_bank"], {"v": 1})
            self.assertEqual(result["found"]["after_spacetime_bank"], {"v": 2})

    def test_mid_comparison_policy_change_is_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.bin"
            path.write_bytes(b"original")

            def replace_policy(*args):
                path.write_bytes(b"replacement")
                return {}

            with (
                patch.object(bench, "CANDIDATES", {"test": path}),
                patch.object(bench, "_eval_closed_loop_subset", side_effect=replace_policy),
                self.assertRaisesRegex(RuntimeError, "Policy changed"),
            ):
                bench._compare_policies(Path("optimized"), [0])


if __name__ == "__main__":
    unittest.main()
