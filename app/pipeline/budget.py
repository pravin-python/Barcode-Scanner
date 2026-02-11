"""
Time budget manager with task counting for controlled fan-out.
Prevents runaway resource usage and ensures timely responses.
"""
import time
from app.core.config import settings

class TimeBudget:
    def __init__(self, budget_ms: int = None, max_tasks: int = None):
        self.budget_ms = budget_ms or settings.TIME_BUDGET_MS
        self.max_tasks = max_tasks or settings.MAX_TOTAL_TASKS
        self.start_time = time.perf_counter()
        self.tasks_launched = 0
        self.safety_margin_ms = getattr(settings, 'SAFETY_MARGIN_MS', 5)
        
    def elapsed_ms(self) -> float:
        """Return elapsed time in milliseconds."""
        return (time.perf_counter() - self.start_time) * 1000
        
    def remaining_ms(self) -> float:
        """Return remaining budget in milliseconds."""
        return max(0, self.budget_ms - self.elapsed_ms())
        
    def is_expired(self) -> bool:
        """Check if budget is exhausted."""
        return self.remaining_ms() <= 0
        
    def can_launch(self, estimated_ms: float = 0) -> bool:
        """
        Check if we can launch a new task.
        
        Args:
            estimated_ms: Estimated time for the task
            
        Returns:
            True if task can be launched, False otherwise
        """
        # Check task count
        if self.tasks_launched >= self.max_tasks:
            return False
            
        # Check time budget with safety margin
        if self.remaining_ms() < (self.safety_margin_ms + estimated_ms):
            return False
            
        return True
        
    def record_task(self) -> bool:
        """
        Record a task launch. Returns True if allowed, False if cap reached.
        """
        if self.tasks_launched >= self.max_tasks:
            return False
        self.tasks_launched += 1
        return True
        
    def get_stats(self) -> dict:
        """Return budget statistics."""
        return {
            'elapsed_ms': self.elapsed_ms(),
            'remaining_ms': self.remaining_ms(),
            'tasks_launched': self.tasks_launched,
            'max_tasks': self.max_tasks
        }
