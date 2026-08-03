package mznn;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * mznn - Java binding (PyTorch-like) for the single C++ engine.
 *
 * This is a thin binding that drives the shared engine (core/build/mznn) over
 * its line-delimited JSON {@code --serve} protocol via ProcessBuilder. No
 * neural-network logic is reimplemented here - all computation happens in the
 * C++ core, exactly as with the Python/JS/Julia/Mozhi bindings.
 *
 * <pre>
 *   MznnModel model = new MznnModel();
 *   model.addLinear(2, 8); model.addActivation("tanh"); model.addLinear(8, 1);
 *   MznnOptimizer opt = MznnOptimizer.adam(model, 0.02);
 *   for (int e = 0; e &lt; 2000; e++) {
 *       Mznn.Loss loss = Mznn.mseLoss(model.forward(X), Y);
 *       opt.zeroGrad(); model.backward(loss.grad); opt.step();
 *   }
 * </pre>
 */
public final class Mznn {

    private Mznn() {}

    private static String enginePath;
    private static Process engineProcess;
    private static BufferedReader engineIn;
    private static Writer engineOut;

    /** Locate and start the engine binary. Call before any other method. */
    public static synchronized void init() throws IOException {
        init(findEngine());
    }

    static synchronized void init(String binary) throws IOException {
        if (engineProcess != null && engineProcess.isAlive()) return;
        enginePath = binary;
        engineProcess = new ProcessBuilder(binary, "--serve")
                .redirectErrorStream(true)
                .start();
        engineIn = new BufferedReader(new InputStreamReader(
                engineProcess.getInputStream(), StandardCharsets.UTF_8));
        engineOut = new OutputStreamWriter(
                engineProcess.getOutputStream(), StandardCharsets.UTF_8);
    }

    private static String findEngine() throws IOException {
        String env = System.getenv("MZNN_BIN");
        if (env != null && Files.exists(Path.of(env))) return env;
        Path[] candidates = {
                Path.of("core/build/mznn"),
                Path.of("../core/build/mznn"),
                Path.of("..", "core", "build", "mznn"),
        };
        for (Path p : candidates) {
            if (Files.exists(p)) return p.toAbsolutePath().toString();
        }
        throw new IOException("mznn engine binary not found; run `cd core && make`");
    }

    /** Send one JSON command line and return the parsed JSON response. */
    public static synchronized String command(String json) throws IOException {
        if (engineProcess == null) init();
        if (!engineProcess.isAlive()) {
            throw new IOException("mznn engine process exited");
        }
        engineOut.write(json + "\n");
        engineOut.flush();
        String line = engineIn.readLine();
        if (line == null) throw new IOException("mznn engine closed connection");
        return line;
    }

    public static synchronized void shutdown() {
        try {
            if (engineProcess != null) {
                command("{\"cmd\":\"exit\"}");
                engineProcess.destroy();
                engineProcess = null;
            }
        } catch (IOException ignored) {
        }
    }

    // ---- tiny JSON builder / parser (sufficient for our protocol) ----------
    static String quote(String s) {
        StringBuilder b = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '"' || c == '\\') { b.append('\\'); b.append(c); }
            else if (c == '\n') b.append("\\n");
            else b.append(c);
        }
        return b.append('"').toString();
    }

    /** Parse a JSON array of arrays like [[1,2],[3,4]] into double[][]. */
    static double[][] parseMatrix(String s) {
        s = s.trim();
        if (s.startsWith("\"") && s.endsWith("\"")) {
            s = s.substring(1, s.length() - 1)
                 .replace("\\\"", "\"").replace("\\\\", "\\").trim();
        }
        List<double[]> rows = new ArrayList<>();
        // body = everything between the outer [ and ]
        String body = s.substring(s.indexOf('[') + 1, s.lastIndexOf(']'));
        // split rows on commas at nesting depth 0
        int depth = 0, start = 0;
        for (int i = 0; i < body.length(); i++) {
            char c = body.charAt(i);
            if (c == '[') depth++;
            else if (c == ']') depth--;
            else if (c == ',' && depth == 0) {
                rows.add(parseRow(body.substring(start, i)));
                start = i + 1;
            }
        }
        if (start < body.length()) rows.add(parseRow(body.substring(start)));
        return rows.toArray(new double[0][]);
    }

    private static double[] parseRow(String row) {
        row = row.trim();
        if (row.isEmpty()) return new double[0];
        String body = row.substring(row.indexOf('[') + 1, row.lastIndexOf(']'));
        if (body.trim().isEmpty()) return new double[0];
        String[] parts = body.split(",");
        double[] out = new double[parts.length];
        for (int i = 0; i < parts.length; i++) out[i] = Double.parseDouble(parts[i].trim());
        return out;
    }

    static String matrixToJson(double[][] m) {
        StringBuilder b = new StringBuilder("[");
        for (int r = 0; r < m.length; r++) {
            if (r > 0) b.append(',');
            b.append('[');
            for (int c = 0; c < m[r].length; c++) {
                if (c > 0) b.append(',');
                b.append(formatDouble(m[r][c]));
            }
            b.append(']');
        }
        return b.append(']').toString();
    }

    static String formatDouble(double v) {
        if (v == Math.rint(v) && Math.abs(v) < 1e15) return String.valueOf((long) v);
        return Double.toString(v);
    }

    // ---- domain types -------------------------------------------------------
    public static final class Loss {
        public final double value;
        public final double[][] grad;
        Loss(double value, double[][] grad) { this.value = value; this.grad = grad; }
    }
}
