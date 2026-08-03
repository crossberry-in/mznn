import mznn.Mznn;
import mznn.MznnLoss;
import mznn.MznnModel;
import mznn.MznnOptimizer;

/** Train XOR with mznn's Java binding (PyTorch-like, driven by the C++ engine). */
public class Xor {
    public static void main(String[] args) throws Exception {
        Mznn.init();

        double[][] X = {{0,0},{0,1},{1,0},{1,1}};
        double[][] y = {{0},{1},{1},{0}};

        MznnModel model = new MznnModel()
                .addLinear(2, 8)
                .addActivation("tanh")
                .addLinear(8, 1);
        MznnOptimizer opt = MznnOptimizer.adam(model, 0.02);
        model.train();

        for (int epoch = 0; epoch < 3000; epoch++) {
            Mznn.Loss loss = MznnLoss.mse(model.forward(X), y);
            opt.zeroGrad();
            model.backward(loss.grad);
            opt.step();
            if ((epoch + 1) % 1000 == 0)
                System.out.printf("epoch %d  loss = %.6f%n", epoch + 1, loss.value);
        }

        model.eval();
        double[][] pred = model.forward(X);
        int correct = 0;
        for (int i = 0; i < 4; i++) {
            boolean p = pred[i][0] > 0.5;
            boolean t = y[i][0] > 0.5;
            if (p == t) correct++;
            System.out.printf("XOR(%d,%d) -> %.3f (expected %d)%n",
                    (int) X[i][0], (int) X[i][1], pred[i][0], (int) y[i][0]);
        }
        System.out.println("accuracy: " + correct + "/4");
        Mznn.shutdown();
    }
}
