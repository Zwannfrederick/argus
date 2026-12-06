// Run with: node --test tests/webui_stream_navigation.test.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");
const source = () => fs.readFileSync(
  path.join(__dirname, "../rust/crates/argusd/assets/app.js"), "utf8",
);

class Element {
  constructor() {
    this.children = [];
    this.events = {};
    this.style = {};
    this.className = "";
    this.value = "";
    this.scrollTop = 0;
    this.scrollHeight = 100;
    this.clientHeight = 100;
    this.classList = {
      contains: (s) => this.className.split(" ").includes(s),
      add: (s) => { if (!this.classList.contains(s)) this.className += " " + s; },
      remove: (s) => { this.className = this.className.split(" ").filter((c) => c !== s).join(" "); },
      toggle: (s, on = !this.classList.contains(s)) =>
        on ? this.classList.add(s) : this.classList.remove(s),
    };
  }
  appendChild(child) {
    child.remove();
    child.parentElement = this;
    this.children.push(child);
    return child;
  }
  insertBefore(child, before) {
    child.remove();
    child.parentElement = this;
    this.children.splice(this.children.indexOf(before), 0, child);
  }
  remove() {
    if (!this.parentElement) return;
    const children = this.parentElement.children;
    children.splice(children.indexOf(this), 1);
    this.parentElement = null;
  }
  set innerHTML(html) {
    for (const e of [...this.children]) e.remove();
    this.html = html;
    if (html.includes('class="think-body"')) {
      const child = new Element();
      child.className = "think-body";
      this.appendChild(child);
    }
  }
  get innerHTML() { return this.html || ""; }
  set textContent(text) { this.innerHTML = ""; this.text = text; }
  get textContent() { return (this.text || "") + this.children.map((x) => x.textContent).join(""); }
  get lastElementChild() { return this.children.at(-1); }
  querySelectorAll(sel) {
    return this.children.flatMap((x) => [
      ...(x.classList.contains(sel.slice(1)) ? [x] : []), ...x.querySelectorAll(sel),
    ]);
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  setAttribute() {}
  addEventListener(event, listener) { this.events[event] = listener; }
  click() { return this.events.click?.({ target: this }); }
}

const tick = () => new Promise((r) => setImmediate(r));

test("stream stays in the owning chat, catches up on return, and formats only on completion", async () => {
  const controls = new Map();
  const get = (id) => {
    if (!controls.has(id)) controls.set(id, new Element());
    return controls.get(id);
  };
  const storage = new Map([["argus_bare_chats_v2", JSON.stringify([
    { id: "a", title: "A", messages: [] }, { id: "b", title: "B", messages: [] },
  ])]]);
  const stream = new TransformStream();
  const writer = stream.writable.getWriter();
  const encode = new TextEncoder();
  const markdownCalls = [];
  const unavailable = () => ({ ok: false });
  let stopFails = false;
  vm.runInNewContext(source(), {
    window: {
      innerWidth: 1000,
      ArgusMarkdown: {
        escapeHtml: (text) => text,
        renderMarkdown: (text) => { markdownCalls.push(text); return "formatted:" + text; },
      },
    },
    document: {
      getElementById: get,
      createElement: () => new Element(),
      createTextNode: (text) => {
        const e = new Element();
        e.text = text;
        e.appendData = (more) => { e.text += more; };
        return e;
      },
      addEventListener() {},
    },
    localStorage: { getItem: (k) => storage.get(k), setItem: (k, v) => storage.set(k, v) },
    fetch: async (url) => {
      if (url === "/api/chat") return { ok: true, body: stream.readable };
      if (url === "/api/chat/stop" && stopFails) return { ok: false, status: 503 };
      return unavailable();
    },
    TextDecoder, performance, setTimeout, clearTimeout, setInterval() {},
    requestAnimationFrame: (cb) => setImmediate(cb), cancelAnimationFrame: clearImmediate,
  });
  const messages = get("messages");
  const switchTo = (index) => get("chat-list").children[index].click();
  const send = async (event, data) => {
    await writer.write(encode.encode("event: " + event + "\ndata: " + JSON.stringify(data) + "\n\n"));
    await tick();
  };

  get("prompt").value = "Örnek";
  get("composer").events.submit({ preventDefault() {} });
  await send("token", { text: "Merhaba" });
  const originalTurn = messages.querySelector(".turn-assistant");
  assert.equal(originalTurn.querySelector(".body").textContent, "Merhaba");

  switchTo(1);
  assert.equal(messages.querySelector(".turn-assistant"), null);
  await send("thinking", { text: "bir düşünce" });
  await send("token", { text: " dünya 🌍" });
  assert.equal(messages.querySelector(".turn-assistant"), null);
  switchTo(0);
  assert.equal(messages.querySelector(".turn-assistant"), originalTurn);
  assert.equal(originalTurn.querySelector(".body").textContent, "Merhaba dünya 🌍");
  assert.equal(originalTurn.querySelector(".think-body").textContent, "bir düşünce");
  assert.deepEqual(markdownCalls.filter(Boolean), []);

  stopFails = true;
  get("composer").events.submit({ preventDefault() {} });
  await tick();
  assert.match(get("error-banner-text").textContent, /HTTP 503/);
  await send("done", { tokens: 2 });
  await writer.close();
  await tick();
  assert.equal(originalTurn.querySelector(".body").innerHTML, "formatted:Merhaba dünya 🌍");
  assert.ok(originalTurn.querySelector(".regen-btn"));
  assert.deepEqual(markdownCalls.filter(Boolean), ["Merhaba dünya 🌍"]);
  const [a, b] = JSON.parse(storage.get("argus_bare_chats_v2"));
  assert.equal(a.messages.at(-1).text, "Merhaba dünya 🌍");
  assert.equal(b.messages.length, 0);
});
