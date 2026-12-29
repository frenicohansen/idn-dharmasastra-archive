"""Indra tiny rec.onnx rebuilt in PyTorch: a node-by-node executor of the ONNX graph, written from the graph itself.

Weights stored as int8 (DequantizeLinear with a per-output-channel fp16 scale) become float32 parameters (q * scale, as
fp16, then cast, exactly what the graph computes). Weights stored as fp16 (Cast to float32) become float32 parameters.
Everything else (shape arithmetic, masks, class gather, BatchNorm statistics) stays fixed.
`write_back` puts trained parameters into the original graph: int8 weights keep their scale and are re-rounded,
fp16 tensors are re-rounded to fp16. Nothing but initializer data changes, so the file runs under indra_ocr as is.
"""
import numpy as np, onnx, torch, torch.nn as nn, torch.nn.functional as F
from onnx import numpy_helper, TensorProto

_NP = {1: np.float32, 7: np.int64, 10: np.float16, 3: np.int8, 9: np.bool_, 6: np.int32, 11: np.float64}
_TORCH = {1: torch.float32, 7: torch.int64, 10: torch.float16, 3: torch.int8, 9: torch.bool, 6: torch.int32, 11: torch.float64}


def _attrs(n):
    return {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}


class IndraRec(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.model = m = onnx.load(path)
        g = m.graph
        self.nodes = list(g.node)
        init = {t.name: t for t in g.initializer}
        self.fixed = {}      # name -> tensor, never trained
        self.quant = {}      # param name -> (q initializer name, scale initializer name)
        self.half = {}       # param name -> fp16 initializer name
        self.params = nn.ParameterDict()
        self.bn_buffers = set()
        for n in self.nodes:
            if n.op_type == 'BatchNormalization':
                self.bn_buffers.update(n.input[1:])
        cast_src = {n.output[0]: n.input[0] for n in self.nodes if n.op_type == 'Cast'}
        deq = {n.output[0]: n for n in self.nodes if n.op_type == 'DequantizeLinear'}
        self.alias = {}      # output name of a Cast/Dequantize -> parameter name (the op is skipped)
        for n in self.nodes:
            if n.op_type == 'DequantizeLinear':
                q, s = init[n.input[0]], init[n.input[1]]
                assert len(n.input) == 2 or not n.input[2] or not numpy_helper.to_array(init[n.input[2]]).any()
                ax = _attrs(n).get('axis', 1)
                qa = numpy_helper.to_array(q).astype(np.float32)
                sa = numpy_helper.to_array(s)
                shape = [1] * qa.ndim
                shape[ax] = -1
                w = (qa * sa.astype(np.float32).reshape(shape)).astype(np.float16).astype(np.float32)
                name = n.output[0]
                self.quant[name] = (n.input[0], n.input[1])
                self.params[name] = nn.Parameter(torch.from_numpy(w))
                self.register_buffer('scale_' + name, torch.from_numpy(sa.astype(np.float32).reshape(shape)))
                self.alias[name] = name
        for n in self.nodes:
            if n.op_type == 'Cast' and n.input[0] in deq:
                self.alias[n.output[0]] = n.input[0]          # fp16 dequantised -> float32: already float32 here
            elif n.op_type == 'Cast' and n.input[0] in init and init[n.input[0]].data_type == 10:
                a = numpy_helper.to_array(init[n.input[0]]).astype(np.float32)
                name = n.output[0]
                if n.input[0] in self.bn_buffers or any(name in b.input[1:] for b in self.nodes if b.op_type == 'BatchNormalization'):
                    self.fixed[name] = torch.from_numpy(a)
                else:
                    self.half[name] = n.input[0]
                    self.params[name] = nn.Parameter(torch.from_numpy(a))
                self.alias[name] = name
        skip = {n.output[0] for n in self.nodes if n.op_type == 'Cast' and n.output[0] in self.alias}
        skip |= {n.output[0] for n in self.nodes if n.op_type == 'DequantizeLinear'}
        self.nodes = [n for n in self.nodes if n.output[0] not in skip]
        for k, t in init.items():
            self.fixed[k] = torch.from_numpy(numpy_helper.to_array(t).copy())
        self.input_names = [i.name for i in g.input if i.name not in init]
        self._fdev = torch.device('cpu')
        self.qat = False    # fake-quantise the int8 weights in the forward pass (straight-through), so training sees what the file will hold

    def value(self, env, name):
        if name == '':
            return None
        if name in env:
            return env[name]
        name = self.alias.get(name, name)
        if name in self.params:
            w = self.params[name]
            if self.qat and name in self.quant:
                sc = getattr(self, 'scale_' + name)
                q = torch.clamp(torch.round(w / sc), -127, 127)
                wq = (q * sc).half().float()
                w = w + (wq - w).detach()
            elif self.qat and name in self.half:
                w = w + (w.half().float() - w).detach()     # stored as fp16: train on what the file will hold
            return w
        return self.fixed[name]

    def forward(self, x, widths):
        dev = x.device
        if self._fdev != dev:    # constants follow the input to its device (they are not module buffers)
            self.fixed = {k: v.to(dev) for k, v in self.fixed.items()}; self._fdev = dev
        env = {'x': x, 'widths': widths}
        V = lambda n: self.value(env, n)
        for n in self.nodes:
            op, i, a = n.op_type, n.input, _attrs(n)
            if op == 'Constant':
                r = torch.from_numpy(numpy_helper.to_array(a['value']).copy()).to(dev)
            elif op == 'Cast':
                r = V(i[0]).to(_TORCH[a['to']])
            elif op == 'Add': r = V(i[0]) + V(i[1])
            elif op == 'Sub': r = V(i[0]) - V(i[1])
            elif op == 'Mul': r = V(i[0]) * V(i[1])
            elif op == 'Div':
                p, q = V(i[0]), V(i[1])
                r = torch.div(p, q, rounding_mode='trunc') if not (p.is_floating_point() or q.is_floating_point()) else p / q
            elif op == 'Mod': r = torch.remainder(V(i[0]), V(i[1]))
            elif op == 'Pow': r = torch.pow(V(i[0]), V(i[1]))
            elif op == 'Sigmoid': r = torch.sigmoid(V(i[0]))
            elif op == 'Sqrt': r = torch.sqrt(V(i[0]))
            elif op == 'Abs': r = torch.abs(V(i[0]))
            elif op == 'Erf': r = torch.erf(V(i[0]))
            elif op == 'Less': r = V(i[0]) < V(i[1])
            elif op == 'Equal': r = V(i[0]) == V(i[1])
            elif op == 'Not': r = ~V(i[0])
            elif op == 'And': r = V(i[0]) & V(i[1])
            elif op == 'Xor': r = V(i[0]) ^ V(i[1])
            elif op == 'Where': r = torch.where(V(i[0]), V(i[1]), V(i[2]))
            elif op == 'Clip':
                lo, hi = V(i[1]) if len(i) > 1 else None, V(i[2]) if len(i) > 2 else None
                r = torch.clamp(V(i[0]), lo, hi)
            elif op == 'Conv':
                xx, w = V(i[0]), V(i[1]); b = V(i[2]) if len(i) > 2 else None
                pads = a.get('pads', [0] * (2 * (w.dim() - 2)))
                k = w.dim() - 2
                assert pads[:k] == pads[k:]
                f = F.conv2d if k == 2 else F.conv1d
                r = f(xx, w, b, stride=tuple(a.get('strides', [1] * k)), padding=tuple(pads[:k]),
                      dilation=tuple(a.get('dilations', [1] * k)), groups=a.get('group', 1))
            elif op == 'MatMul': r = torch.matmul(V(i[0]), V(i[1]))
            elif op == 'Transpose': r = V(i[0]).permute(*a['perm'])
            elif op == 'Reshape':
                shp = [int(s) for s in V(i[1]).tolist()]
                r = V(i[0]).reshape(shp)
            elif op == 'Unsqueeze':
                r = V(i[0])
                for ax in sorted(int(s) for s in V(i[1]).tolist()):
                    r = r.unsqueeze(ax)
            elif op == 'Squeeze':
                r = V(i[0])
                for ax in sorted((int(s) for s in V(i[1]).tolist()), reverse=True):
                    r = r.squeeze(ax)
            elif op == 'Concat': r = torch.cat([V(j) for j in i], dim=a['axis'])
            elif op == 'Shape': r = torch.tensor(V(i[0]).shape, dtype=torch.int64, device=dev)
            elif op == 'Gather':
                xx, idx = V(i[0]), V(i[1]); ax = a.get('axis', 0) % xx.dim()
                r = torch.index_select(xx, ax, idx.reshape(-1)).reshape(tuple(xx.shape[:ax]) + tuple(idx.shape) + tuple(xx.shape[ax + 1:]))
            elif op in ('ReduceSum', 'ReduceMean'):
                ax = tuple(int(s) for s in V(i[1]).tolist()) if len(i) > 1 else None
                f = torch.sum if op == 'ReduceSum' else torch.mean
                r = f(V(i[0]), dim=ax, keepdim=bool(a.get('keepdims', 1)))
            elif op == 'Softmax': r = torch.softmax(V(i[0]), dim=a.get('axis', -1))
            elif op == 'LayerNormalization':
                xx = V(i[0]); assert a.get('axis', -1) in (-1, xx.dim() - 1)
                r = F.layer_norm(xx, (xx.shape[-1],), V(i[1]), V(i[2]) if len(i) > 2 else None, a.get('epsilon', 1e-5))
            elif op == 'BatchNormalization':
                xx, sc, bi, mu, var = (V(j) for j in i)
                sh = [1, -1] + [1] * (xx.dim() - 2)
                r = (xx - mu.reshape(sh)) / torch.sqrt(var.reshape(sh) + a['epsilon']) * sc.reshape(sh) + bi.reshape(sh)
            elif op == 'Range':
                s, e, d = V(i[0]), V(i[1]), V(i[2])
                r = torch.arange(int(s), int(e), int(d), dtype=s.dtype, device=dev)
            elif op == 'Slice':
                xx = V(i[0]); st, en = V(i[1]).tolist(), V(i[2]).tolist()
                axs = V(i[3]).tolist() if len(i) > 3 else list(range(len(st)))
                stp = V(i[4]).tolist() if len(i) > 4 else [1] * len(st)
                idx = [slice(None)] * xx.dim()
                for s_, e_, ax, p_ in zip(st, en, axs, stp):
                    idx[ax] = slice(int(s_), int(min(e_, 2 ** 62)), int(p_))
                r = xx[tuple(idx)]
            elif op == 'Split':
                sizes = [int(s) for s in V(i[1]).tolist()]
                r = torch.split(V(i[0]), sizes, dim=a.get('axis', 0))
            elif op == 'ConstantOfShape':
                val = torch.from_numpy(numpy_helper.to_array(a['value']).copy()).to(dev)
                r = val.expand([int(s) for s in V(i[0]).tolist()]).clone()
            elif op == 'ArgMax': r = torch.argmax(V(i[0]), dim=a.get('axis', 0), keepdim=bool(a.get('keepdims', 1)))
            else:
                raise NotImplementedError(op)
            if isinstance(r, tuple):
                for o, t in zip(n.output, r): env[o] = t
            else:
                env[n.output[0]] = r
        return env['ids'], env['lengths'], env['logits']

    @torch.no_grad()
    def write_back(self, out_path):
        """Original graph with trained weights: int8 weights re-rounded at their old scale, fp16 tensors re-rounded."""
        m = onnx.ModelProto(); m.CopyFrom(self.model)
        by = {t.name: t for t in m.graph.initializer}
        clipped = 0
        for name, (qn, sn) in self.quant.items():
            w = self.params[name].detach().cpu().numpy()
            s = getattr(self, 'scale_' + name).cpu().numpy()
            q = np.rint(w / s)
            clipped += int((np.abs(q) > 127).sum())
            by[qn].CopyFrom(numpy_helper.from_array(np.clip(q, -127, 127).astype(np.int8), qn))
        for name, hn in self.half.items():
            by[hn].CopyFrom(numpy_helper.from_array(self.params[name].detach().cpu().numpy().astype(np.float16), hn))
        onnx.save(m, out_path)
        return clipped
