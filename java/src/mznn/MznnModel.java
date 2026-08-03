package mznn;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.Deque;

/** A neural network model (PyTorch-like Sequential) backed by the C++ engine. */
public class MznnModel {

    private boolean built = false;

    public MznnModel() {
        try {
            Mznn.command("{\"cmd\":\"create\"}");
        } catch (IOException e) {
            throw new RuntimeException("mznn: failed to create model", e);
        }
    }

    public MznnModel addLinear(int in, int out) {
        command("{\"cmd\":\"add_linear\",\"in\":" + in + ",\"out\":" + out + "}");
        return this;
    }

    public MznnModel addActivation(String kind) {
        command("{\"cmd\":\"add_activation\",\"kind\":" + Mznn.quote(kind) + "}");
        return this;
    }

    public MznnModel addDropout(double p) {
        command("{\"cmd\":\"add_dropout\",\"p\":" + p + "}");
        return this;
    }

    public MznnModel train() { command("{\"cmd\":\"train\"}"); return this; }
    public MznnModel eval() { command("{\"cmd\":\"eval\"}"); return this; }

    /** Forward pass. input is [batch x features]. */
    public double[][] forward(double[][] input) {
        String r = command("{\"cmd\":\"forward\",\"input\":" + Mznn.matrixToJson(input)
                + ",\"batch\":" + input.length + ",\"cols\":" + input[0].length + "}");
        return Mznn.parseMatrix(extract(r, "out"));
    }

    /** Backpropagate the loss gradient. */
    public void backward(double[][] grad) {
        command("{\"cmd\":\"backward\",\"grad\":" + Mznn.matrixToJson(grad)
                + ",\"batch\":" + grad.length + ",\"cols\":" + grad[0].length + "}");
    }

    public String toJson() {
        String r = command("{\"cmd\":\"to_json\"}");
        return extract(r, "json").replace("\\\"", "\"");
    }

    public void fromJson(String json) {
        command("{\"cmd\":\"from_json\",\"json\":" + Mznn.quote(json) + "}");
    }

    public void save(String path) throws IOException {
        Files.writeString(Path.of(path), toJson());
    }

    public void load(String path) throws IOException {
        fromJson(Files.readString(Path.of(path)));
    }

    private String command(String json) {
        try {
            return Mznn.command(json);
        } catch (IOException e) {
            throw new RuntimeException("mznn engine call failed", e);
        }
    }

    private static String extract(String response, String key) {
        int i = response.indexOf("\"" + key + "\":");
        if (i < 0) throw new RuntimeException("bad engine response: " + response);
        int j = response.indexOf(':', i) + 1;
        // skip whitespace and optional surrounding quotes
        while (j < response.length() && response.charAt(j) == ' ') j++;
        if (response.charAt(j) == '"') {
            // string value: capture until closing quote
            StringBuilder sb = new StringBuilder();
            j++;
            boolean esc = false;
            while (j < response.length()) {
                char c = response.charAt(j);
                if (c == '\\' && !esc) { esc = true; }
                else if (esc) { sb.append('\\').append(c); esc = false; }
                else if (c == '"') break;
                else sb.append(c);
                j++;
            }
            return sb.toString();
        }
        // array value: capture until matching closing bracket
        Deque<Character> st = new ArrayDeque<>();
        StringBuilder sb = new StringBuilder();
        for (; j < response.length(); j++) {
            char c = response.charAt(j);
            if (c == '[' || c == '{') st.push(c);
            sb.append(c);
            if (c == ']' || c == '}') {
                st.pop();
                if (st.isEmpty()) break;
            }
        }
        return sb.toString();
    }
}
