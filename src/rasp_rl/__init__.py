"""RASP-RL research utilities.

The package deliberately keeps generated programs as small validated JSON
expressions mapped to upstream Tracr operations.  No generated Python source
is parsed, evaluated, or executed.
"""

from .expressions import ExpressionError, build_expression, validate_expression
from .tasks import TASKS, Task, get_task

__all__ = [
    "ExpressionError",
    "TASKS",
    "Task",
    "build_expression",
    "get_task",
    "validate_expression",
]
