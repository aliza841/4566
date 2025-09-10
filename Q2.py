# QID: Q6
# ENTRYPOINT: perceptron_epoch

def perceptron_epoch(X, y, w, b, lr):
    """
    Intentional bug:
    - Uses strict violation criterion y_i*(w·x + b) < 0 instead of <= 0.
      If the margin is exactly 0, it won't update (should update).
    """
    w = [float(v) for v in w]
    b = float(b)

    for xi, yi in zip(X, y):
        margin = yi * (dot(w, xi) + b)
        if margin < 0:  # BUG: should be <= 0
            for j in range(len(w)):
                w[j] += lr * yi * xi[j]
            b += lr * yi
    return [w, b]

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))
