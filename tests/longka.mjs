// longka.mjs PORT PROMPTFILE REPEAT: one long streamed request through the OpenAI SDK (about 5.5K tokens x REPEAT);
// keep-alive comments must arrive during the prefill (no silence over 25 s) and a reply must come. G9_TEST_OPENAI: SDK path.
import fs from "node:fs";
const { default: OpenAI } = await import(process.env.G9_TEST_OPENAI);
const base = fs.readFileSync(process.argv[3], "utf8");
let long = ""; for (let i = 0; i < +process.argv[4]; i++) long += "\n\n[part " + i + "]\n" + base;
let pings = 0, gap = 0, last = 0, first = null;
const t0 = Date.now();
const tee = async (u, o) => {
  const r = await fetch(u, o); last = Date.now();
  const body = r.body.pipeThrough(new TransformStream({ transform(c, ctl) {
    const now = Date.now(); gap = Math.max(gap, now - last); last = now;
    pings += (Buffer.from(c).toString().match(/^:$/gm) || []).length; ctl.enqueue(c); } }));
  return new Response(body, { status: r.status, headers: r.headers });
};
const client = new OpenAI({ baseURL: `http://127.0.0.1:${process.argv[2]}/v1`, apiKey: "x", fetch: tee, timeout: 1800000, maxRetries: 0 });
let text = "", usage = null, err = null;
try {
  const s = await client.chat.completions.create({ model: "m", stream: true, temperature: 0, max_tokens: 64, stream_options: { include_usage: true },
    chat_template_kwargs: { enable_thinking: false }, messages: [{ role: "user", content: long + "\n\nReply with the single word DONE." }] });
  for await (const c of s) { const d = c.choices?.[0]?.delta?.content; if (d) { first ??= Date.now(); text += d; } if (c.usage) usage = c.usage; }
} catch (e) { err = String(e.message ?? e); }
const ok = !err && pings >= 2 && gap < 25000 && text.length > 0;
console.log(`${ok ? "PASS" : "FAIL"} I.long-keepalive prompt ${usage?.prompt_tokens} tokens, first text after ${first ? ((first - t0) / 1000).toFixed(0) : "-"} s, ${pings} keep-alives, longest silence ${(gap / 1000).toFixed(1)} s, reply ${JSON.stringify(text.slice(0, 30))}${err ? " error " + err.slice(0, 100) : ""}`);
