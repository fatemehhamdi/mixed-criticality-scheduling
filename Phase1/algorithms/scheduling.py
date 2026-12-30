def utilization_terms(tasks):
    lc_lo = sum(
        t.c_lo / t.period
        for t in tasks if t.criticality == "LC"
    )

    hc_lo = sum(
        t.c_lo / t.period
        for t in tasks if t.criticality == "HC"
    )

    hc_hi = sum(
        t.c_hi / t.period
        for t in tasks if t.criticality == "HC"
    )

    return lc_lo, hc_lo, hc_hi


def edf_check(tasks):
    utilization = sum(t.c_lo / t.period for t in tasks)
    return utilization <= 1.0 + 1e-12, utilization


def edf_vd_check(tasks):
    lc_lo, hc_lo, hc_hi = utilization_terms(tasks)
    eps = 1e-12

    # No HC tasks
    if hc_lo == 0:
        if lc_lo <= 1.0 + eps:
            return True, 1.0, 1.0, 1.0
        return False, None, None, None

    # Insufficient processor capacity
    if lc_lo >= 1.0 or hc_hi > 1.0 + eps:
        return False, None, None, None

    # Lower bound of x
    x_min = hc_lo / (1.0 - lc_lo)

    # Upper bound of x
    if lc_lo == 0:
        x_max = 1.0
    else:
        x_max = min(1.0, (1.0 - hc_hi) / lc_lo)

    # Check valid interval
    if x_min > x_max + eps or x_max <= 0:
        return False, x_min, x_max, None

    # Select a virtual deadline scaling factor
    x = min(1.0, (x_min + x_max) / 2.0)

    return True, x_min, x_max, x