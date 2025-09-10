# QID: Q3
# ENTRYPOINT: bow_transform

def bow_transform(corpus, vocab):
    """
    Intentional bug:
    - Collapses consecutive duplicate tokens before counting (treats "hello hello" as one "hello"),
      so repeated adjacent tokens are undercounted.
    """
    vocab_index = {term: i for i, term in enumerate(vocab)}
    out = [[0] * len(vocab) for _ in corpus]

    for di, doc in enumerate(corpus):
        tokens = doc.split()
        # BUG: collapse runs of the same token
        collapsed = []
        for t in tokens:
            if not collapsed or collapsed[-1] != t:
                collapsed.append(t)
        for t in collapsed:
            if t in vocab_index:
                out[di][vocab_index[t]] += 1
    return out
