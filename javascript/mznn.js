// mznn — JavaScript binding (PyTorch-like).
//
// This is a *thin FFI binding*: it loads the shared C++ engine (libmznn.so)
// through the `koffi` library and forwards every call to it. All neural
// network computation happens in the single C++ core — none is reimplemented
// here. The API mirrors PyTorch: Sequential/Linear/ReLU..., MSELoss,
// optimizers (SGD/Adam/AdamW), train()/eval(), and JSON save/load.
//
// Requires: `npm install koffi`
const path = require('path');
const koffi = require('koffi');

// ---- locate the shared engine ----------------------------------------------
function findLib() {
    if (process.env.MZNN_LIB) return process.env.MZNN_LIB;
    const here = __dirname;
    const candidates = [
        path.join(here, '..', 'core', 'build', 'libmznn.so'),
        path.join(here, '..', 'core', 'build', 'libmznn.dylib'),
        path.join(here, '..', 'core', 'build', 'mznn.dll'),
        path.join(here, '_libmznn.so'),
    ];
    for (const c of candidates) {
        try { require('fs').accessSync(c); return c; } catch (e) {}
    }
    throw new Error('mznn: could not find the compiled core. Run `cd core && make`.');
}

const lib = koffi.load(findLib());

// ---- C function declarations ------------------------------------------------
const mznn_model_new        = lib.func('void *mznn_model_new(void)');
const mznn_model_free       = lib.func('void mznn_model_free(void *m)');
const mznn_model_add_linear = lib.func('void mznn_model_add_linear(void *m, int in, int out)');
const mznn_model_add_act    = lib.func('void mznn_model_add_activation(void *m, str kind)');
const mznn_model_add_drop   = lib.func('void mznn_model_add_dropout(void *m, double p)');
const mznn_model_output_size= lib.func('int mznn_model_output_size(void *m)');
const mznn_model_train      = lib.func('void mznn_model_train(void *m)');
const mznn_model_eval       = lib.func('void mznn_model_eval(void *m)');
const mznn_model_forward    = lib.func('int mznn_model_forward(void *m, double *input, int batch, int in_cols, double *out)');
const mznn_model_backward   = lib.func('int mznn_model_backward(void *m, double *upstream, int batch, int out_cols)');
const mznn_model_num_params = lib.func('int mznn_model_num_params(void *m)');
const mznn_model_get_params = lib.func('int mznn_model_get_params(void *m, double *out)');
const mznn_model_set_params = lib.func('int mznn_model_set_params(void *m, double *in)');
const mznn_model_num_grads  = lib.func('int mznn_model_num_grads(void *m)');
const mznn_model_get_grads  = lib.func('int mznn_model_get_grads(void *m, double *out)');
const mznn_model_zero_grad  = lib.func('int mznn_model_zero_grad(void *m)');
const mznn_model_to_json    = lib.func('str mznn_model_to_json(void *m)');
const mznn_model_from_json  = lib.func('int mznn_model_from_json(void *m, str json)');
const mznn_loss_fn          = lib.func('int mznn_loss(str kind, double *out, int or, int oc, double *tgt, int tr, int tc, double *val, double *grad)');
const mznn_optim_new        = lib.func('void *mznn_optim_new(void *m, str name, double lr, double momentum, double beta1, double beta2, double eps, double wd)');
const mznn_optim_free       = lib.func('void mznn_optim_free(void *o)');
const mznn_optim_step       = lib.func('void mznn_optim_step(void *o)');
const mznn_optim_zero_grad  = lib.func('void mznn_optim_zero_grad(void *o)');
const mznn_version          = lib.func('str mznn_version(void)');

// ---- tiny helpers ------------------------------------------------------------
function flat2d(a, rows, cols) {
    // a: nested [[..],[..]] -> Float64Array
    const buf = new Float64Array(rows * cols);
    for (let r = 0; r < rows; r++)
        for (let c = 0; c < cols; c++) buf[r * cols + c] = a[r][c];
    return buf;
}
function reshape2d(buf, rows, cols) {
    const out = [];
    for (let r = 0; r < rows; r++) {
        const row = [];
        for (let c = 0; c < cols; c++) row.push(buf[r * cols + c]);
        out.push(row);
    }
    return out;
}
function check(rc) {
    if (rc < 0) throw new Error('mznn core error');
}

// ---- Parameter ----------------------------------------------------------------
class Parameter {
    constructor(model, index, shape) {
        this._model = model; this._index = index; this._shape = shape;
    }
    get shape() { return [...this._shape]; }
    get data() {
        const all = new Float64Array(mznn_model_num_params(this._model._c));
        mznn_model_get_params(this._model._c, all);
        const n = this._shape.reduce((a, b) => a * b, 1);
        return all.slice(this._index, this._index + n);
    }
    set data(v) {
        const all = new Float64Array(mznn_model_num_params(this._model._c));
        mznn_model_get_params(this._model._c, all);
        for (let i = 0; i < v.length; i++) all[this._index + i] = v[i];
        mznn_model_set_params(this._model._c, all);
    }
}

// ---- Layers -------------------------------------------------------------------
class Module {
    train() { this.training = true; return this; }
    eval() { this.training = false; return this; }
}
class Linear extends Module {
    constructor(inFeatures, outFeatures, bias = true) {
        super();
        this.inFeatures = inFeatures; this.outFeatures = outFeatures; this.hasBias = bias;
    }
}
class Activation extends Module {
    constructor(name) { super(); this.name = name; }
}
const ENGINE_ACT_NAME = {
    ReLU: 'relu', LeakyReLU: 'leaky_relu', Tanh: 'tanh', Sigmoid: 'sigmoid',
    ELU: 'elu', GELU: 'gelu', SiLU: 'silu', Swish: 'silu', Softmax: 'softmax',
};
['ReLU', 'LeakyReLU', 'Tanh', 'Sigmoid', 'ELU', 'GELU', 'SiLU', 'Swish', 'Softmax']
    .forEach(n => { module.exports[n] = class extends Activation { constructor() { super(ENGINE_ACT_NAME[n]); } }; });
class Dropout extends Module {
    constructor(p = 0.5) { super(); this.p = p; }
}

// ---- Sequential ----------------------------------------------------------------
class Sequential extends Module {
    constructor(...layers) {
        super();
        this._layers = layers;
        this._c = null;
    }
    _build() {
        const c = mznn_model_new();
        for (const l of this._layers) {
            if (l instanceof Linear) mznn_model_add_linear(c, l.inFeatures, l.outFeatures);
            else if (l instanceof Activation) mznn_model_add_act(c, l.name);
            else if (l instanceof Dropout) mznn_model_add_drop(c, l.p);
            else throw new Error('mznn: unsupported layer');
        }
        mznn_model_train(c);
        this._c = c;
    }
    _ensure() {
        if (!this._c) this._build();
        return this._c;
    }
    train() { this.training = true; if (this._c) mznn_model_train(this._c); return this; }
    eval() { this.training = false; if (this._c) mznn_model_eval(this._c); return this; }

    forward(x) {
        const c = this._ensure();
        const rows = x.length, cols = x[0].length;
        const outCols = mznn_model_output_size(c);
        const inb = flat2d(x, rows, cols);
        const outb = new Float64Array(rows * outCols);
        check(mznn_model_forward(c, inb, rows, cols, outb));
        const t = { data: reshape2d(outb, rows, outCols), _model: this };
        return t;
    }
    _backward(grad) {
        const c = this._ensure();
        const rows = grad.length, cols = grad[0].length;
        const g = flat2d(grad, rows, cols);
        check(mznn_model_backward(c, g, rows, cols));
    }

    parameters() {
        const c = this._ensure();
        const shapes = [];
        for (const l of this._layers) {
            if (l instanceof Linear) {
                shapes.push([l.outFeatures, l.inFeatures]);
                if (l.hasBias) shapes.push([l.outFeatures, 1]);
            }
        }
        const params = [];
        let idx = 0;
        for (const s of shapes) { params.push(new Parameter(this, idx, s)); idx += s[0] * s[1]; }
        return params;
    }
    zeroGrad() { if (this._c) mznn_model_zero_grad(this._c); }
    toJSON() { return mznn_model_to_json(this._ensure()); }
    save(p) { require('fs').writeFileSync(p, this.toJSON()); }
    fromJSON(s) {
        if (this._c) mznn_model_free(this._c);
        this._c = mznn_model_new();
        check(mznn_model_from_json(this._c, s));
        return this;
    }
    load(p) { return this.fromJSON(require('fs').readFileSync(p, 'utf8')); }
}
module.exports.Sequential = Sequential;
module.exports.Linear = Linear;
module.exports.Activation = Activation;
module.exports.Dropout = Dropout;

// ---- Loss ----------------------------------------------------------------------
class Loss {
    constructor(value, grad, model) { this._value = value; this._grad = grad; this._model = model; }
    item() { return this._value; }
    backward() { if (this._model) this._model._backward(this._grad); }
}
class _Criterion {
    constructor(kind) { this._kind = kind; }
    __call__(output, target) {
        const out = output.data, tgt = target.data;
        const rows = out.length, cols = out[0].length;
        const ob = flat2d(out, rows, cols);
        const tb = flat2d(tgt, tgt.length, tgt[0].length);
        const val = new Float64Array(1);
        const grad = new Float64Array(rows * cols);
        check(mznn_loss_fn(this._kind, ob, rows, cols, tb, tgt.length, tgt[0].length, val, grad));
        return new Loss(val[0], reshape2d(grad, rows, cols), output._model || null);
    }
}
// Loss factories return a *callable* criterion function: criterion(pred, target)
function asData(x) { return (x && Array.isArray(x.data)) ? x.data : x; }
function computeLoss(kind, output, target) {
    const out = asData(output), tgt = asData(target);
    const rows = out.length, cols = out[0].length;
    const ob = flat2d(out, rows, cols);
    const tb = flat2d(tgt, tgt.length, tgt[0].length);
    const val = new Float64Array(1);
    const grad = new Float64Array(rows * cols);
    check(mznn_loss_fn(kind, ob, rows, cols, tb, tgt.length, tgt[0].length, val, grad));
    return new Loss(val[0], reshape2d(grad, rows, cols), output._model || null);
}
function criterionClass(kind) {
    return function() {
        const f = (output, target) => computeLoss(kind, output, target);
        return f;
    };
}
module.exports.MSELoss = criterionClass('mse');
module.exports.CrossEntropyLoss = criterionClass('cross_entropy');
module.exports.BCELoss = criterionClass('binary_cross_entropy');

// ---- Optimizers ------------------------------------------------------------------
class Optimizer {
    constructor(params, lr, engineName, extra = {}) {
        this.paramGroups = [{ params, lr }];
        const model = params.length ? params[0]._model : null;
        this._c = null;
        if (model) {
            this._c = mznn_optim_new(
                model._ensure(), engineName, lr,
                extra.momentum || 0, extra.beta1 || 0.9, extra.beta2 || 0.999,
                extra.eps || 1e-8, extra.weightDecay || 0);
        }
    }
    step() { if (this._c) mznn_optim_step(this._c); }
    zeroGrad() { if (this._c) mznn_optim_zero_grad(this._c); }
}
module.exports.SGD = class extends Optimizer {
    constructor(params, opts = {}) {
        const lr = opts.lr != null ? opts.lr : 0.01;
        const name = (opts.momentum && opts.momentum > 0) ? 'sgd_momentum' : 'sgd';
        super(params, lr, name, { momentum: opts.momentum || 0, weightDecay: opts.weightDecay || 0 });
    }
};
module.exports.Adam = class extends Optimizer {
    constructor(params, opts = {}) {
        const b = opts.betas || [0.9, 0.999];
        super(params, opts.lr != null ? opts.lr : 0.001, 'adam',
            { beta1: b[0], beta2: b[1], eps: opts.eps || 1e-8, weightDecay: opts.weightDecay || 0 });
    }
};
module.exports.AdamW = class extends Optimizer {
    constructor(params, opts = {}) {
        const b = opts.betas || [0.9, 0.999];
        super(params, opts.lr != null ? opts.lr : 0.001, 'adamw',
            { beta1: b[0], beta2: b[1], eps: opts.eps || 1e-8, weightDecay: opts.weightDecay != null ? opts.weightDecay : 1e-2 });
    }
};

module.exports.version = () => mznn_version();
module.exports.nn = {
    Sequential, Linear, Activation, Dropout,
    ReLU: module.exports.ReLU, LeakyReLU: module.exports.LeakyReLU,
    Tanh: module.exports.Tanh, Sigmoid: module.exports.Sigmoid,
    ELU: module.exports.ELU, GELU: module.exports.GELU, SiLU: module.exports.SiLU,
    Swish: module.exports.Swish, Softmax: module.exports.Softmax,
    MSELoss: module.exports.MSELoss, CrossEntropyLoss: module.exports.CrossEntropyLoss,
    BCELoss: module.exports.BCELoss,
};
module.exports.optim = { SGD: module.exports.SGD, Adam: module.exports.Adam, AdamW: module.exports.AdamW };
