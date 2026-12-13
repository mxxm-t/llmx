"""Runs qwen4exp_file_reference.py with HF's eager attention split by query rows (env-free: chunk from argv[1]).

Each query row's scores, mask add, F32 softmax and value sum are HF's eager ops on the same full key range, so only
the GEMM M dimension changes; the 2048 control run checks the logits are bit-identical to the unchunked eager forward.
Usage: python3 chunked_eager_ref.py CHUNK <qwen4exp_file_reference.py arguments>
"""
import sys
import qwen4exp_file_reference as tool

CHUNK = int(sys.argv.pop(1))
_init = tool.FileReference.__init__


def _patched_init(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    modeling = self.modeling
    torch = self.torch
    repeat_kv = modeling.repeat_kv
    calls = [0]

    def eager_by_rows(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        calls[0] += 1
        if calls[0] == 1:
            print("Chunked eager reference: chunked eager ran: rows %d keys %d" % (query.shape[2], key.shape[2]), file=sys.stderr, flush=True)
        parts = []
        for start in range(0, query.shape[2], CHUNK):
            w = torch.matmul(query[:, :, start:start + CHUNK], key_states.transpose(2, 3)) * scaling
            if attention_mask is not None:
                w = w + attention_mask[:, :, start:start + CHUNK]
            w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            parts.append(torch.matmul(w, value_states))
            del w
        return torch.cat(parts, dim=2).transpose(1, 2).contiguous(), None

    modeling.eager_attention_forward = eager_by_rows
    print("Chunked eager reference: eager attention by query rows, chunk %d" % CHUNK, file=sys.stderr, flush=True)


tool.FileReference.__init__ = _patched_init
tool.main()
