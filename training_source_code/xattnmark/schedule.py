"""Validation, fixed-sample observation, and gradient-probe schedules."""


def monitor_at(step: int) -> bool:
    return step > 0 and (
        step % 1000 == 0
        or (step <= 3000 and step % 250 == 0)
        or (step <= 10000 and step % 500 == 0)
    )


def fixed_at(step: int) -> bool:
    return monitor_at(step) or step % (100 if step <= 3000 else 250 if step <= 10000 else 500) == 0


def probe_at(step: int) -> bool:
    return step in (0, 1, 5, 50, 100, 200, 500, 1250, 1500, 1750) or step % 1000 == 0
