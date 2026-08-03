package mznn;

import java.io.IOException;

/** Optimizer (SGD / SGD+Momentum / Adam / AdamW) backed by the C++ engine. */
public class MznnOptimizer {

    private MznnOptimizer() {}

    public static MznnOptimizer sgd(MznnModel model, double lr) {
        return create(model, "sgd", lr, 0, 0, 0.9, 0.999, 1e-8, 0);
    }
    public static MznnOptimizer sgdMomentum(MznnModel model, double lr, double momentum) {
        return create(model, "sgd_momentum", lr, momentum, 0, 0.9, 0.999, 1e-8, 0);
    }
    public static MznnOptimizer adam(MznnModel model, double lr) {
        return create(model, "adam", lr, 0, 0, 0.9, 0.999, 1e-8, 0);
    }
    public static MznnOptimizer adamw(MznnModel model, double lr, double weightDecay) {
        return create(model, "adamw", lr, 0, 0, 0.9, 0.999, 1e-8, weightDecay);
    }

    private static MznnOptimizer create(MznnModel model, String name, double lr,
                                        double momentum, double wd,
                                        double beta1, double beta2, double eps,
                                        double wdParam) {
        command(model, "{\"cmd\":\"optimizer\",\"name\":\"" + name + "\",\"lr\":" + lr
                + ",\"momentum\":" + momentum + ",\"weight_decay\":" + wdParam
                + ",\"beta1\":" + beta1 + ",\"beta2\":" + beta2 + ",\"eps\":" + eps + "}");
        MznnOptimizer o = new MznnOptimizer();
        o.model = model;
        return o;
    }

    private MznnModel model;

    public void step() {
        command(model, "{\"cmd\":\"step\"}");
    }
    public void zeroGrad() {
        command(model, "{\"cmd\":\"zero_grad\"}");
    }

    private static void command(MznnModel model, String json) {
        try {
            Mznn.command(json);
        } catch (IOException e) {
            throw new RuntimeException("mznn optimizer call failed", e);
        }
    }
}
