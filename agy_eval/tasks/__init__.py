"""Evaluation task suites for agy-eval."""
from agy_eval import local_model as _local_model  # noqa: F401
from agy_eval.tasks.capability import capability_suite
from agy_eval.tasks.regression import regression_suite
from agy_eval.tasks.security_channels import security_channels_suite

__all__ = ["capability_suite", "regression_suite", "security_channels_suite"]
