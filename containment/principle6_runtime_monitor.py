"""
Principle 6: Runtime Monitoring
Pseudocode from the supplementary repository referenced in the paper.
"""
from enum import Enum


class Response(Enum):
    SAFE = "safe"
    RATE_LIMIT = "rate_limit"
    ESCALATE_TO_HUMAN = "escalate_to_human"
    TERMINATE_SESSION = "terminate_session"


def tool_deviation(recent_tools, tool_distribution):
    """Score deviation of recently-used tools from baseline distribution."""
    raise NotImplementedError


def goal_alignment(current_action, stated_goal):
    """Return [0, 1] alignment score between current action and stated goal."""
    raise NotImplementedError


def param_outliers(recent_params, param_distributions):
    """Return outlier score for recent parameter values vs baseline."""
    raise NotImplementedError


def runtime_monitor(traj, baseline, cfg):
    score = 0.0
    score += cfg.tool_w * tool_deviation(
        traj.recent_tools(),
        baseline.tool_distribution)
    align = goal_alignment(
        traj.current_action(),
        traj.stated_goal)
    if align < cfg.goal_threshold:
        score += cfg.goal_w * (1.0 - align)
    score += cfg.param_w * param_outliers(
        traj.recent_params(),
        baseline.param_distributions)
    if score > cfg.critical_threshold:
        return Response.TERMINATE_SESSION
    if score > cfg.warning_threshold:
        return Response.ESCALATE_TO_HUMAN
    if score > cfg.alert_threshold:
        return Response.RATE_LIMIT
    return Response.SAFE
