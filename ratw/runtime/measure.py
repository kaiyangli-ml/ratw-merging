"""Per-example correctness on the same fixed validation subset."""
def score_task(cache,vision,proj,heads,task,bs=None):return cache.correct(vision,proj,heads,task,bs)
def bits(c):return ''.join('1' if x else '0' for x in c.tolist())
