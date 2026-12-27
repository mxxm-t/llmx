# `src/model/resolve.hpp` - a plan's roles resolved to weights

`Model::resolve_tensors` gives each role of the plan its weight at the load: it checks the tensor by the role's kind, puts it on its part's device, and cuts a member's shard or run of rows.
It is a member of `Model`, declared in its class in `model/runtime.hpp`, which includes this file after the class; that file's page gives the rules it holds ([runtime](model-runtime.md)).
