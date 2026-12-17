// Runs under Deno (native WebGPU): deno test --allow-read --allow-env test/gpu/
// Compares WebGPU option logits with the PyTorch reference on the same (dequantized) weights.
import { NemotronDecision, type DecisionAttentionLayout, type DecisionRequest, type ModelSource } from "../../src/index.ts";

declare const Deno: any;

function fileSource(dir: string): ModelSource {
  return {
    readText: (name) => Deno.readTextFile(`${dir}/${name}`),
    readBinary: async (name) => (await Deno.readFile(`${dir}/${name}`)).buffer,
  };
}

const variants = (Deno.env.get("NEMOTRON_GPU_VARIANTS") ?? "tiny-q3,tiny-q4,tiny-q8").split(",");
const requests: DecisionRequest[] = JSON.parse(await Deno.readTextFile("test/requests.json"));

for (const variant of variants) {
  const dir = Deno.env.get("NEMOTRON_EXPORT") ?? `models/${variant}`;
  const goldenPath = Deno.env.get("NEMOTRON_GOLDEN") ?? `test/fixtures/generated/${variant}.golden.json`;
  const tolerance = Number(Deno.env.get("NEMOTRON_TOLERANCE") ?? "2e-3");
  let exists = true;
  try { await Deno.stat(goldenPath); await Deno.stat(`${dir}/manifest.json`); } catch { exists = false; }

  Deno.test({ name: `${variant}: WebGPU logits match the PyTorch reference`, ignore: !exists, sanitizeResources: false, sanitizeOps: false, fn: async () => {
    const golden = JSON.parse(await Deno.readTextFile(goldenPath));
    const model = await NemotronDecision.load(fileSource(dir));
    try {
      let worst = 0;
      for (const c of golden.cases) {
        const request = requests[c.request_index];
        const reads = model.prepare(request, c.layout as DecisionAttentionLayout);
        // Score each read alone, and all reads in one packed batch: both must match.
        for (const batchTokens of [1, 1 << 20]) {
          const scores = await model.score(reads, batchTokens);
          scores.forEach((read, r) => read.forEach((got, q) => {
            const want: number[] = c.reads[r].scores[q];
            want.forEach((w, i) => {
              const err = Math.abs(got[i] - w) / Math.max(1, Math.abs(w));
              worst = Math.max(worst, err);
              if (err > tolerance) {
                throw new Error(`request ${c.request_index} ${c.layout} read ${r} q ${q} option ${i}: got ${got[i]} want ${w}`);
              }
            });
          }));
        }
        const result = await model.decide(request, { layout: c.layout });
        for (const [name, want] of Object.entries<any>(c.answers)) {
          const got: any = result.answers[name];
          if (want.type === "choice" && got.choice !== want.choice) {
            const margin = Math.abs(Object.values<number>(want.probabilities).sort((a, b) => b - a).slice(0, 2).reduce((a, b) => a - b));
            if (margin > 1e-3) throw new Error(`${name}: choice ${got.choice} != ${want.choice}`);
          }
          const key = want.type === "noul" ? "noul" : want.type === "score" ? "score" : "confidence";
          if (Math.abs(got[key] - want[key]) > 1e-2) throw new Error(`${name}.${key}: ${got[key]} != ${want[key]}`);
        }
      }
      console.log(`${variant}: worst relative logit error ${worst.toExponential(2)}`);
    } finally {
      model.dispose();
    }
  }});
}
