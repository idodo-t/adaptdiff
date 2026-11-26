from contextlib import contextmanager


@contextmanager
def activer(pipe, intervalle):
    from DeepCache import DeepCacheSDHelper
    aide = DeepCacheSDHelper(pipe=pipe)
    aide.set_params(cache_interval=intervalle, cache_branch_id=0)
    aide.enable()
    try:
        yield
    finally:
        aide.disable()
