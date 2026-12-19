// Build shareable examples without reading the browser's credentials.
function clientExample(kind, base, model) {
  const url = kind === 'anthropic' ? base : base + '/v1';
  const id = JSON.stringify(model);
  const messages = [{ role: 'user', content: 'Explain speculative decoding briefly.' }];
  const body = JSON.stringify({ model, messages, max_tokens: 128 }, null, 2);
  const examples = {
    curl: `curl ${url}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer \${LOOPY_API_KEY:-not-needed}" \\
  -d '${body.replaceAll("'", "'\\''")}'`,
    python: `import os
from openai import OpenAI

client = OpenAI(base_url="${url}", api_key=os.getenv("LOOPY_API_KEY") or "not-needed")
reply = client.chat.completions.create(
    model=${id},
    messages=${JSON.stringify(messages)},
    max_tokens=128,
)
print(reply.choices[0].message.content)`,
    typescript: `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "${url}",
  apiKey: process.env.LOOPY_API_KEY || "not-needed",
});
const reply = await client.chat.completions.create(${body});
console.log(reply.choices[0].message.content);`,
    anthropic: `import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({
  baseURL: "${url}",
  apiKey: process.env.LOOPY_API_KEY || "not-needed",
});
const reply = await client.messages.create(${body});
console.log(reply.content);`,
    cursor: JSON.stringify({ baseURL: url, apiKey: 'not-needed', model }, null, 2),
  };
  return { url, code: examples[kind] };
}

if (typeof module !== 'undefined') module.exports = { clientExample };
