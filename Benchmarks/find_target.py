import numpy as np

def find_target(objs, initial, ideal,
                   q=0.95, max_alpha=10.0, n_iter=50):
    objs = np.asarray(objs, dtype=float)
    #target = np.asarray(target, dtype=float)
    target = np.median(objs, axis=0)
    initial = np.asarray(initial, dtype=float)
    ideal = np.asarray(ideal, dtype=float)

    def point(alpha):
        return np.maximum(initial + alpha * direction, ideal)

    def pass_count(alpha):
        return np.all(objs <= point(alpha), axis=1).sum()

    def qualified(alpha):
        return pass_count(alpha) >= required

    def pass_rate(alpha):
        return pass_count(alpha) / len(objs)

    if np.all(target > initial):
        return initial.copy(), 0
    target = np.clip(target, ideal, initial)

    required = int(np.ceil(q * len(objs)))
    direction = target - initial

    crossing = (
        (ideal - initial)[direction < 0] /
        direction[direction < 0]
    )

    alpha_limit = min(
        max_alpha,
        crossing.min() if len(crossing) else max_alpha
    )
    alpha_limit = max(alpha_limit, 0.0)

    if not qualified(1.0):
        if not qualified(0.0):
            return initial.copy(), pass_rate(0.0)

        low, high = 0.0, 1.0

    else:
        low, high = 1.0, min(2.0, alpha_limit)

        while high < alpha_limit and qualified(high):
            low = high
            high = min(2.0 * high, alpha_limit)

        if qualified(high):
            result = point(high)
            return result, pass_rate(high)

    for _ in range(n_iter):
        middle = (low + high) / 2.0
        if qualified(middle):
            low = middle
        else:
            high = middle

    result = point(low)
    return result, pass_rate(low)
