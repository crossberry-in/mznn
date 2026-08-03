package mznn;

/** Loss helpers (MSE / CrossEntropy / BCE) backed by the C++ engine. */
public final class MznnLoss {

    private MznnLoss() {}

    public static Mznn.Loss mse(double[][] out, double[][] target) {
        return compute("mse", out, target);
    }

    public static Mznn.Loss crossEntropy(double[][] out, double[][] target) {
        return compute("cross_entropy", out, target);
    }

    public static Mznn.Loss binaryCrossEntropy(double[][] out, double[][] target) {
        return compute("binary_cross_entropy", out, target);
    }

    private static Mznn.Loss compute(String kind, double[][] out, double[][] target) {
        String json = "{\"cmd\":\"loss\",\"kind\":\"" + kind + "\","
                + "\"output\":" + Mznn.matrixToJson(out)
                + ",\"target\":" + Mznn.matrixToJson(target)
                + ",\"batch\":" + out.length + ",\"cols\":" + out[0].length + "}";
        String r;
        try {
            r = Mznn.command(json);
        } catch (Exception e) {
            throw new RuntimeException("mznn loss failed", e);
        }
        double value = Double.parseDouble(r.substring(r.indexOf("loss\":") + 6, r.indexOf(",", r.indexOf("loss\":"))));
        double[][] grad = Mznn.parseMatrix(r.substring(r.indexOf("grad\":") + 6, r.lastIndexOf('}')));
        return new Mznn.Loss(value, grad);
    }
}
