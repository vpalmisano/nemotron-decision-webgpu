// deno run --allow-read --allow-env bench/run.ts [exportDir] [requests.json]
import { NemotronDecision, type DecisionAttentionLayout } from "../src/index.ts";
declare const Deno: any;

const dir = Deno.args[0] ?? "models/nemotron-8b-q4";
const requests = JSON.parse(await Deno.readTextFile(Deno.args[1] ?? "test/requests.json"));
let t = performance.now();
const model = await NemotronDecision.load({
  readText: (n: string) => Deno.readTextFile(`${dir}/${n}`),
  readBinary: async (n: string) => (await Deno.readFile(`${dir}/${n}`)).buffer,
});
console.log(`loaded in ${((performance.now() - t) / 1000).toFixed(1)} s`);
const layouts: DecisionAttentionLayout[] = ["state_sees_own_question", "state_sees_no_questions"];
const results: unknown[] = [];
for (const [i, request] of requests.entries()) {
  for (const layout of layouts) {
    await model.decide(request, { layout }); // warm-up (pipeline compilation, buffer growth)
    t = performance.now();
    const result = await model.decide(request, { layout });
    const ms = performance.now() - t;
    results.push({ request: i, layout, ...result });
    console.log(`request ${i} ${layout}: ${result.usage.input_tokens} tokens, ${ms.toFixed(0)} ms`);
    console.log("  " + JSON.stringify(result.answers, (k, v) => (typeof v === "number" ? Number(v.toFixed(4)) : v)));
  }
}
if (Deno.env.get("BENCH_OUT")) await Deno.writeTextFile(Deno.env.get("BENCH_OUT"), JSON.stringify(results));
model.dispose();
