"""
Microduck Robot Brain & Research Platform
Decoupled four-tier autonomous brain, canonical 15-DOF BAM M6 MuJoCo plant,
Gymnasium environments, causal kinematic EKF, whole-body locomotion metrics,
and Universal DuckMotion runtime for the Pollen Robotics Microduck biped.
"""

from .intent_parser import ParsedIntent, parse_voice_command_stateless
from .world_state import SchmittTrigger, MultiLevelSchmittTrigger, TemporalDebouncer, WorldState
from .logit_masking import mask_invalid_actions
from .skill_latch import SkillStatus, SkillLatch
from .behavior_tree import (
    BehaviorNode,
    SequenceNode,
    SelectorNode,
    AsymmetricParallelNode,
    SafeExpressionNode,
    AmbientBodyLanguageNode,
    FailureExpressionBranch,
    Blackboard,
)
from .locomotion_engine import AttitudeCommandFilter, MicroduckLocomotionEngine
from .interfaces import (
    BaseStateEstimate,
    ControlCommand,
    HighLevelPlanner,
    LowLevelController,
    SensorPacket,
    StateEstimator,
)
from .sim.env import MicroduckMuJoCoEnv
from .sim.plant import DomainRandomizationConfig, MicroduckPlant
from .sim.bam_actuator import BamM6ActuatorModel, BamM6Config
from .sim.backlash import BacklashManager

__all__ = [
    "ParsedIntent",
    "parse_voice_command_stateless",
    "SchmittTrigger",
    "MultiLevelSchmittTrigger",
    "TemporalDebouncer",
    "WorldState",
    "mask_invalid_actions",
    "SkillStatus",
    "SkillLatch",
    "BehaviorNode",
    "SequenceNode",
    "SelectorNode",
    "AsymmetricParallelNode",
    "SafeExpressionNode",
    "AmbientBodyLanguageNode",
    "FailureExpressionBranch",
    "Blackboard",
    "AttitudeCommandFilter",
    "MicroduckLocomotionEngine",
    "BaseStateEstimate",
    "ControlCommand",
    "HighLevelPlanner",
    "LowLevelController",
    "SensorPacket",
    "StateEstimator",
    "MicroduckMuJoCoEnv",
    "MicroduckPlant",
    "DomainRandomizationConfig",
    "BamM6ActuatorModel",
    "BamM6Config",
    "BacklashManager",
]
