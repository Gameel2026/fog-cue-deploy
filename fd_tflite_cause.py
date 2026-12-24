"""Analysis E: source of the TensorFlow Lite probability difference (post hoc, not pre-registered).

The frozen weights are converted with the built-in fused LSTM operator, and with the LSTM unrolled
into elementary operators, which keeps no state between calls. Each version runs with different
kernels, thread counts and state handling, and is compared with the PyTorch reference. The cell-state
limit (cell_clip) that the converter writes into the fused operator is read from the model file, removed
to test whether the difference disappears, and added to a NumPy LSTM to test whether it reproduces it.
Inputs are NPZ files with standardised features (Z), context rows (P), reference p and theta.

Run in an environment with TensorFlow only:  python fd_tflite_cause.py INPUT_DIR DATASET
Output: results/posthoc/tflite_cause_DATASET.csv
"""
import os
import sys
import numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import tensorflow as tf

R = tf.lite.experimental.OpResolverType


def keras_model(d, batch, unroll):
    inp = tf.keras.Input(shape=(int(d["n_past"]), len(d["mu"])), batch_size=batch)
    l1, l2 = tf.keras.layers.LSTM(64, return_sequences=True, unroll=unroll), tf.keras.layers.LSTM(64, unroll=unroll); head = tf.keras.layers.Dense(2)
    m = tf.keras.Model(inp, head(l2(l1(inp))))
    for k, l in enumerate([l1, l2]):
        l.set_weights([d[f"weight_ih_l{k}"].T, d[f"weight_hh_l{k}"].T, d[f"bias_ih_l{k}"] + d[f"bias_hh_l{k}"]])
    head.set_weights([d["head_weight"].T, d["head_bias"]]); return m


def softmax1(z):
    e = np.exp(z - z.max(1, keepdims=True)); return (e[:, 1] / e.sum(1)).astype(np.float64)


def batches(Z, P, n):
    for k in range(0, len(P), n):
        q = P[k:k + n]; x = Z[np.maximum(q, 0)]; x[q < 0] = 0
        yield len(q), np.concatenate([x, np.zeros((n - len(q),) + x.shape[1:], np.float32)]) if len(q) < n else x


def lite(blob, Z, P, n, resolver, threads, reset):
    it = tf.lite.Interpreter(model_content=blob, experimental_op_resolver_type=resolver, num_threads=threads); it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]; out = []
    for m, x in batches(Z, P, n):
        if reset == "new interpreter":
            it = tf.lite.Interpreter(model_content=blob, experimental_op_resolver_type=resolver, num_threads=threads); it.allocate_tensors()
        elif reset == "reset":
            it.reset_all_variables()
        it.set_tensor(i, x); it.invoke(); out.append(softmax1(it.get_tensor(o)[:m]))
    return np.concatenate(out)


def hysteresis_rows(p, P, th):
    """decisions in stored order; a row whose context has one window starts a new sequence"""
    first = (P >= 0).sum(1) == 1; on = np.zeros(len(p), bool); st = False
    for t in range(len(p)):
        st = False if first[t] else st
        st = p[t] >= th[1] if st else p[t] >= th[0]; on[t] = st
    return on


def cell_clip(blob, value=None):
    """read cell_clip of the fused operators; with a value, also return a copy of the model that uses it"""
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as schema
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(bytearray(blob), 0)); found = []
    for g in m.subgraphs:
        for op in g.operators:
            if op.builtinOptionsType == schema.BuiltinOptions.UnidirectionalSequenceLSTMOptions:
                found.append((float(op.builtinOptions.cellClip), float(op.builtinOptions.projClip)))
                if value is not None:
                    op.builtinOptions.cellClip = value
    if value is None:
        return found
    b = flatbuffers.Builder(1 << 20); b.Finish(m.Pack(b), file_identifier=b"TFL3"); return bytes(b.Output())


def numpy_lstm(d, Z, P, clip):
    """NumPy LSTM with an optional limit on the cell state; also returns the largest unclipped |cell| per row"""
    sig = lambda v: 1 / (1 + np.exp(-v)); out, peak = [], []
    for _, x in batches(Z, P, 2048):
        big = np.zeros(len(x), np.float32)
        for l in range(2):
            Wi, Wh, b = d[f"weight_ih_l{l}"].T, d[f"weight_hh_l{l}"].T, d[f"bias_ih_l{l}"] + d[f"bias_hh_l{l}"]
            h = np.zeros((len(x), 64), np.float32); c = h.copy(); hs = np.empty(x.shape[:2] + (64,), np.float32)
            for t in range(x.shape[1]):
                i, f, g, o = np.split(x[:, t] @ Wi + h @ Wh + b, 4, axis=1); c = sig(f) * c + sig(i) * np.tanh(g)
                big = np.maximum(big, np.abs(c).max(1)); c = np.clip(c, -clip, clip) if clip else c
                h = sig(o) * np.tanh(c); hs[:, t] = h
            x = hs
        out.append(softmax1(x[:, -1] @ d["head_weight"].T + d["head_bias"])); peak.append(big)
    return np.concatenate(out)[:len(P)], np.concatenate(peak)[:len(P)]


def save(name, rows):
    os.makedirs(os.path.join("results", "posthoc"), exist_ok=True)
    with open(os.path.join("results", "posthoc", f"tflite_cause_{name}.csv"), "w") as g:
        g.write("dataset,version,windows,max_abs_dp,p99.9_abs_dp,windows_over_1e-5,windows_over_1e-3,decisions_changed,worst_row,worst_row_context\n")
        g.writelines(",".join(f'"{v}"' if isinstance(v, str) else repr(v) if isinstance(v, int) else f"{v:.6g}" for v in r) + "\n" for r in rows)


def main(src, name):
    f = np.load(os.path.join(src, name + ".npz")); Z, P, ref, th = f["Z"], f["P"], f["p"], f["theta"]
    d = np.load(os.path.join("results", "model_fp32.npz" if name == "defog" else "model_lab_fp32.npz")); rows = []
    on0 = hysteresis_rows(ref, P, th)

    def add(label, p):
        a = np.abs(p - ref); k = int(a.argmax())
        rows.append([name, label, len(p), a.max(), np.quantile(a, .999), int((a > 1e-5).sum()), int((a > 1e-3).sum()), int((hysteresis_rows(p, P, th) != on0).sum()), k, int((P[k] >= 0).sum())])
        print("%-62s max %.2e  p99.9 %.1e  >1e-5 %6d  >1e-3 %5d  decisions changed %d  worst row %d (context %d)" % (label, *rows[-1][3:]), flush=True)
        return a

    n = 2048
    m = keras_model(d, n, False); add("TensorFlow Keras, no conversion", softmax1(np.concatenate([m.predict_on_batch(x)[:k] for k, x in batches(Z, P, n)])))
    fused = tf.lite.TFLiteConverter.from_keras_model(m).convert()
    ops = lambda b: sorted({o["op_name"] for o in tf.lite.Interpreter(model_content=b, experimental_op_resolver_type=R.BUILTIN_WITHOUT_DEFAULT_DELEGATES)._get_ops_details()})
    print("fused operators:", ops(fused))
    base = lite(fused, Z, P, n, R.AUTO, None, "reset"); diff = add("fused LSTM, default (XNNPACK on), reset", base)
    clip = cell_clip(fused)[0][0]; print("cell_clip, proj_clip of the fused operators:", cell_clip(fused))
    add(f"fused LSTM, cell_clip changed from {clip:g} to 0, reset", lite(cell_clip(fused, 0.0), Z, P, n, R.AUTO, None, "reset"))
    if name in ("tdcsfog", "defog"):  # large sets: conversion, limit and its removal only
        return save(name, rows)
    pn, peak = numpy_lstm(d, Z, P, None); add("NumPy LSTM, no cell limit", pn)
    pc, _ = numpy_lstm(d, Z, P, clip); add(f"NumPy LSTM, cell limited to {clip:g}", pc)
    hit = peak > clip
    print(f"NumPy with cell limit vs fused TensorFlow Lite: max {np.abs(pc - base).max():.2e}; windows with |cell| over {clip:g}: {hit.sum()}; "
          f"max |dp| in those {diff[hit].max() if hit.any() else 0:.2e}, in the others {diff[~hit].max():.2e}", flush=True)
    un = tf.lite.TFLiteConverter.from_keras_model(keras_model(d, n, True)).convert(); print("unrolled operators:", ops(un))
    add("unrolled LSTM, default (XNNPACK on)", lite(un, Z, P, n, R.AUTO, None, "none"))
    if name in ("Daphnet", "FoG-STAR", "Multimodal"):
        off = R.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        add("fused LSTM, XNNPACK off, reset", lite(fused, Z, P, n, off, None, "reset"))
        for k in (1, 4):
            add(f"fused LSTM, XNNPACK off, {k} thread(s), reset", lite(fused, Z, P, n, off, k, "reset"))
        add("fused LSTM, new interpreter for every batch", lite(fused, Z, P, n, R.AUTO, None, "new interpreter"))
        add("fused LSTM, no state reset", lite(fused, Z, P, n, R.AUTO, None, "none"))
        add("unrolled LSTM, XNNPACK off", lite(un, Z, P, n, off, None, "none"))
    if name == "FoG-STAR":
        add("fused LSTM, reference kernels, reset", lite(fused, Z, P, n, R.BUILTIN_REF, None, "reset"))
        add("unrolled LSTM, reference kernels", lite(un, Z, P, n, R.BUILTIN_REF, None, "none"))
    save(name, rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
