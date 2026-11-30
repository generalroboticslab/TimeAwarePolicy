"""TimeAwarePolicy evaluation protocols."""

from core.evaluation.evaluator import PolicyEvaluator
from projects.TimeAwarePolicy.evaluation.stagewise_stability import (
    StagewiseStabilityEvaluationMixin,
)
from real_robot.evaluation import RealRobotEvaluationMixin


class TimeAwarePolicyEvaluator(
    StagewiseStabilityEvaluationMixin,
    RealRobotEvaluationMixin,
    PolicyEvaluator,
):
    """Evaluate policies in simulation and on the real robot."""
