"""Semantic errors shared by framework-agnostic runtime components."""


class PolicyOutputError(ValueError):
    """The policy produced output that cannot represent a supported action."""
