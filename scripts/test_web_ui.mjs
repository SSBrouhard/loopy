import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const md = require('../crates/loopy-cli/web/markdown.js');

test('escapeHtml neutralizes XSS vectors', () => {
  const escaped = md.escapeHtml(`<script>alert("x&'y")</script>`);
  assert.equal(
    escaped,
    '&lt;script&gt;alert(&quot;x&amp;&#39;y&quot;)&lt;/script&gt;'
  );
});

test('renderInline blocks unsafe javascript: links and allows https/relative links', () => {
  const bad = md.renderInline('[click](javascript:alert(1))');
  assert.ok(!bad.includes('href='), `expected href blocked, got: ${bad}`);

  const good = md.renderInline('[docs](https://example.com/loopy) and **bold** `x<1`');
  assert.ok(good.includes('href="https://example.com/loopy"'));
  assert.ok(good.includes('<strong>bold</strong>'));
  assert.ok(good.includes('<code>x&lt;1</code>'));
});

test('renderMarkdown handles headings, code fences, tables, lists, and blockquotes', () => {
  const src = [
    '# Title',
    '',
    '> quoted line',
    '',
    '- item a',
    '- item b',
    '',
    '1. first',
    '2. second',
    '',
    '| Mode | Speed |',
    '| --- | --- |',
    '| MTP | 504.6 |',
    '',
    '```rust',
    'fn add(a: i32, b: i32) -> i32 { a + b }',
    '```',
  ].join('\n');

  const html = md.renderMarkdown(src);
  assert.ok(html.includes('<h1>Title</h1>'), html);
  assert.ok(html.includes('<blockquote><p>quoted line</p></blockquote>'), html);
  assert.ok(html.includes('<ul><li>item a</li><li>item b</li></ul>'), html);
  assert.ok(html.includes('<ol><li>first</li><li>second</li></ol>'), html);
  assert.ok(html.includes('<table><thead><tr><th>Mode</th><th>Speed</th></tr></thead>'), html);
  assert.ok(html.includes('<td>504.6</td>'), html);
  assert.ok(html.includes('class="code-block"'), html);
  assert.ok(html.includes('copy-code-btn'), html);
  assert.ok(html.includes('fn add(a: i32, b: i32) -&gt; i32'), html);
});

test('parseSseFrames handles CRLF, split chunks, custom events, and [DONE]', () => {
  const chunk1 =
    'event: message_start\r\ndata: {"type":"message_start"}\r\n\r\n' +
    'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n' +
    'data: {"partial":';
  const res1 = md.parseSseFrames(chunk1);
  assert.equal(res1.events.length, 2);
  assert.equal(res1.events[0].event, 'message_start');
  assert.equal(res1.events[0].data, '{"type":"message_start"}');
  assert.equal(res1.events[1].event, 'message');
  assert.equal(res1.rest, 'data: {"partial":');

  const chunk2 = res1.rest + 'true}\n\ndata: [DONE]\n\n';
  const res2 = md.parseSseFrames(chunk2);
  assert.equal(res2.events.length, 2);
  assert.equal(res2.events[0].data, '{"partial":true}');
  assert.equal(res2.events[1].data, '[DONE]');
  assert.equal(res2.rest, '');
});

const { clientExample } = require('../crates/loopy-cli/web/examples.js');

test('client examples use the correct base URL and leave secrets out of copied code', () => {
  const base = 'http://127.0.0.1:8080';
  const model = 'custom "model"';
  for (const kind of ['curl', 'python', 'typescript', 'anthropic', 'cursor']) {
    const { url, code } = clientExample(kind, base, model);
    assert.equal(url, kind === 'anthropic' ? base : base + '/v1');
    assert.ok(code.includes(url));
    assert.ok(code.includes(JSON.stringify(model)));
    if (kind === 'cursor') assert.equal(JSON.parse(code).apiKey, 'not-needed');
    else assert.ok(code.includes('LOOPY_API_KEY'));
  }
  const { code } = clientExample('curl', base, "user's model");
  assert.ok(code.includes("user'\\''s model"));
});
