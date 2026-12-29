import sys, collections, onnx
from onnx import numpy_helper
m = onnx.load(sys.argv[1])
g = m.graph
print("ir", m.ir_version, "opset", [(o.domain, o.version) for o in m.opset_import], "producer", m.producer_name, m.producer_version)
print("inputs", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim], i.type.tensor_type.elem_type) for i in g.input if i.name not in {t.name for t in g.initializer}])
print("outputs", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.output])
print("ops", collections.Counter(n.op_type for n in g.node))
dt = collections.Counter(); tot = 0
for t in g.initializer:
    dt[t.data_type] += 1; tot += numpy_helper.to_array(t).size
print("initializer dtypes", dict(dt), "params", tot)
for n in g.node:
    attrs = {a.name: (onnx.helper.get_attribute_value(a) if a.type not in (onnx.AttributeProto.TENSOR, onnx.AttributeProto.GRAPH) else "<t>") for a in n.attribute}
    print(n.op_type, n.name, list(n.input), "->", list(n.output), attrs)
print("metadata", {p.key: p.value[:100] for p in m.metadata_props})
