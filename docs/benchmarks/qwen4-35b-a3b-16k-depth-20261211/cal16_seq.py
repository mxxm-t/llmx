"""Calibration sequential arm: chunked_eager_ref.py unchanged, with HF's chunk GDN call delegated to HF's own sequential GDN (the Flash-Next calibration's second arm).
Usage: python3 cal16_seq.py CHUNK <qwen4exp_file_reference.py arguments>; prints a witness line with the delegated call count.
"""
import atexit, runpy, sys
from pathlib import Path
import qwen4exp_file_reference as tool

calls = []
_init = tool.FileReference.__init__


def _seq_init(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    m = self.modeling
    recurrent = m.torch_recurrent_gated_delta_rule

    def delegated(query, key, value, *a, **kw):
        kw.pop("chunk_size", None)
        calls.append(tuple(query.shape))
        return recurrent(query, key, value, *a, **kw)
    m.torch_chunk_gated_delta_rule = delegated
    print("Calibration sequential GDN delegation installed", file=sys.stderr, flush=True)


tool.FileReference.__init__ = _seq_init
atexit.register(lambda: print("Calibration witness: chunk GDN calls delegated to sequential: %d, shapes %s" % (len(calls), sorted(set(calls))), file=sys.stderr, flush=True))
runpy.run_path(str(Path(__file__).with_name("chunked_eager_ref.py")), run_name="__main__")
