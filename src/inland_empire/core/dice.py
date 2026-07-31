import random


class DiceRoll:
    def __init__(self, modifier: int, threshold: int = 12, is_passive: bool = True):
        self.d1 = random.randint(1, 6)
        self.d2 = random.randint(1, 6)
        self.modifier = modifier
        self.threshold = threshold
        self.is_passive = is_passive

    @property
    def total(self) -> int:
        return self.d1 + self.d2 + self.modifier

    @property
    def is_critical_success(self) -> bool:
        return self.d1 == 6 and self.d2 == 6

    @property
    def is_critical_failure(self) -> bool:
        if self.is_passive:
            return False
        return self.d1 == 1 and self.d2 == 1

    @property
    def success(self) -> bool:
        if self.is_critical_success:
            return True
        if self.is_critical_failure:
            return False
        return self.total >= self.threshold

    def __str__(self) -> str:
        res_str = "SUCCESS" if self.success else "FAILURE"
        return f"[Roll: {self.d1}+{self.d2} + {self.modifier} = {self.total} vs {self.threshold}] -> {res_str}"
