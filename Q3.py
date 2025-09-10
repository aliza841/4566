# QID: Q10
# ENTRYPOINT: softmax_classify

def softmax_classify(W, b, X):
    """
    Intentional bug:
    - On ties, selects the LARGEST class index rather than the smallest.
    """
    out = []
    for x in X:
        logits = matvec(W, x)
        logits = [li + bi for li, bi in zip(logits, b)]
        # BUG: tie-break chooses max index instead of min
        best_val = None
        best_idx = None
        for i, v in enumerate(logits):
            if best_val is None or v > best_val or (v == best_val and i > best_idx):
                best_val = v
                best_idx = i
        out.append(best_idx)
    return out

def matvec(W, x):
    return [sum(wj * xj for wj, xj in zip(wrow, x)) for wrow in W]
