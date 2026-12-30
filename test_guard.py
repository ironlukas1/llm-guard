"""Integration tests with real loopback sockets. No running inference server needed."""

import asyncio
import json
import random
import socket
import string
import unittest
from contextlib import suppress

import guard


CHAT = "/v1/chat/completions"
PLAIN = "example"
BRACKET = "example-bracket"
CHANNEL = "example-channel"
OTHER = "example-other"
PROFILES = {PLAIN: "think", OTHER: "think", BRACKET: "bracket", CHANNEL: "channel"}
TOOLS = [{"type": "function", "function": {"name": "find", "parameters": {"type": "object"}}}]
CALL = {"id": "call_1", "type": "function", "function": {"name": "find", "arguments": '{"n":1}'}}
USAGE = {"prompt_tokens": 19, "completion_tokens": 3, "total_tokens": 22}
DONE = b"data: [DONE]\n\n"


def noise(size):
    return "".join(random.Random(27).choices(string.ascii_lowercase, k=size))


def chat(model=PLAIN, stream=True, prompt="Hello", **options):
    return dict(model=model, messages=[dict(role="user", content=prompt)], stream=stream, **options)


def answer(content=None, finish="stop", **extra):
    msg = dict(role="assistant", content=content, **extra)
    return guard.encode(dict(id="a", choices=[dict(index=0, message=msg, finish_reason=finish)], usage=USAGE))


def event(finish=None, **delta):
    obj = dict(id="a", choices=[dict(index=0, delta=delta, finish_reason=finish)])
    return b"data: " + guard.encode(obj) + b"\n\n"


def stream(*items, finish="stop"):
    usage = b"data: " + guard.encode(dict(choices=[], usage=USAGE)) + b"\n\n"
    return event(role="assistant") + b"".join(items) + event(finish) + usage + DONE


def response(payload, sse=False, *, status=b"200 OK", headers=b"", chunk=0, hold=False):
    mime = b"text/event-stream; charset=utf-8" if sse else b"application/json"
    head = b"HTTP/1.1 " + status + b"\r\nContent-Type: " + mime + b"\r\n" + headers
    if chunk:
        head += b"Transfer-Encoding: chunked\r\n"
        parts = [payload[n:n+chunk] for n in range(0, len(payload), chunk)]
        payload = b"".join(b"%x;foo=1\r\n" % len(p) + p + b"\r\n" for p in parts)
        if not hold:
            payload += b"0\r\nX-End: yes\r\n\r\n"
    elif not hold:
        head += b"Content-Length: %d\r\n" % len(payload)
    return head + b"\r\n" + payload


async def listen(handler):
    server = await asyncio.start_server(handler, "localhost", 0, family=socket.AF_INET)
    return server, server.sockets[0].getsockname()[1]


async def connect(port, req=None, path=CHAT, method=None, raw=b"", headers=b""):
    reader, writer = await asyncio.open_connection("localhost", port, family=socket.AF_INET)
    method = method or ("POST" if req is not None else "GET")
    if req is not None:
        raw = guard.encode(req)
        headers += b"Content-Type: application/json\r\n"
    writer.write(f"{method} {path} HTTP/1.1\r\nHost: local\r\n".encode() + headers
                 + b"Content-Length: %d\r\n\r\n" % len(raw) + raw)
    await writer.drain()
    return reader, writer


async def fetch(port, *args, **kwargs):
    reader, writer = await connect(port, *args, **kwargs)
    try:
        async with asyncio.timeout(3):
            head, payload = (await reader.read()).split(b"\r\n\r\n", 1)
        return int(head.split()[1]), head, payload
    finally:
        writer.close()
        await writer.wait_closed()


class Watchdog(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.queue = []
        self.requests = []
        self.handlers = set()
        backend, port = await listen(self.mock)
        origin = f"http://localhost:{port}"
        self.guard = guard.Guard({"*": origin, BRACKET: origin}, PROFILES)
        proxy, self.port = await listen(self.guard.handle)
        self.servers = (proxy, backend)

    async def asyncTearDown(self):
        for server in self.servers:
            server.close()
        for task in self.handlers:
            task.cancel()
        await asyncio.gather(*self.handlers, return_exceptions=True)
        for server in self.servers:
            await server.wait_closed()
        self.assertFalse(self.queue, "unused mock responses")

    def reply(self, payload, sse=False, **kwargs):
        self.queue.append(response(payload, sse, **kwargs))

    def stall(self, payload=None):
        started, closed = asyncio.Event(), asyncio.Event()

        async def hold(reader, writer):
            if payload is not None:
                writer.write(response(payload, True, chunk=19, hold=True))
                await writer.drain()
            started.set()
            await reader.read()
            closed.set()

        self.queue.append(hold)
        return started, closed

    async def mock(self, reader, writer):
        self.handlers.add(asyncio.current_task())
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next((int(line.split(b":")[1]) for line in head.lower().splitlines()
                           if line.startswith(b"content-length:")), 0)
            raw = await reader.readexactly(length)
            self.requests.append((head, raw))
            reply = self.queue.pop(0)
            if callable(reply):
                await reply(reader, writer)
            else:
                writer.write(reply)
                await writer.drain()
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()
            self.handlers.discard(asyncio.current_task())

    def received(self, index=-1):
        return json.loads(self.requests[index][1])

    async def check(self, req, expected, **kwargs):
        status, _, data = await fetch(self.port, req, **kwargs)
        self.assertEqual(status, 200)
        self.assertEqual(data, expected)

    async def stats(self):
        status, _, data = await fetch(self.port, path="/guard/stats")
        self.assertEqual(status, 200)
        return json.loads(data)

    def test_invalid_configuration(self):
        for routes in ([], {}, {"*": 1}, {"*": "http://localhost/v1"}, {"*": "http://localhost:bad"}):
            with self.subTest(routes=routes), self.assertRaises(ValueError):
                guard.Guard(routes)
        for profiles in ([], {"example": "unknown"}, {"*": []}):
            with self.subTest(profiles=profiles), self.assertRaises(ValueError):
                guard.Guard({"*": "http://localhost"}, profiles)

    async def test_route_selects_profile_without_changing_model(self):
        req = chat(PLAIN, False)
        self.reply(answer("[THINK]draft[/THINK]"))
        self.reply(answer("done"))
        await self.check(req, answer("done"), path=f"/guard/{BRACKET}{CHAT}")
        self.assertEqual(self.received(0), req)
        self.assertEqual(self.received()["model"], PLAIN)
        self.assertEqual(self.received()["reasoning_effort"], "low")
        self.assertEqual(set(await self.stats()), {BRACKET})

    async def test_default_and_wildcard_profiles(self):
        unknown = chat("new-model", False)
        for text in ("<think>draft</think>", "[THINK]draft[/THINK]", "to=self draft<|eom|>"):
            self.reply(answer(text))
            self.reply(answer("done"))
            await self.check(unknown, answer("done"))
            self.assertEqual(self.received()["reasoning_effort"], "none")
        self.guard.profiles = {"*": "think"}
        literal = answer("[THINK]literal[/THINK]")
        self.reply(literal)
        await self.check(unknown, literal)

    async def test_native_json(self):
        payload = answer("Čau!", reasoning_content="a plan")
        self.reply(payload, headers=b"X-Id: abc\r\n")
        req = chat(stream=False)
        status, headers, data = await fetch(self.port, req, headers=b"X-Custom: yes\r\n")
        self.assertEqual((status, data), (200, payload))
        self.assertIn(b"X-Id: abc", headers)
        self.assertIn(b"X-Custom: yes", self.requests[0][0])
        self.assertEqual(self.received(), req)

    async def test_sse_chunked_crlf_utf8_usage(self):
        payload = b": keepalive\n\n" + stream(event(reasoning="plán"), event(content="Hi 👋"))
        payload = payload.replace(b"\n", b"\r\n")
        self.reply(payload, True, chunk=7)
        await self.check(chat(), payload)

    async def test_inline_split_tags(self):
        for model, start, end in [(PLAIN, "<think>", "</think>"), (BRACKET, "[THINK]", "[/THINK]"),
                                  (CHANNEL, "<|start|>assistant to=self<|message|>", "<|eom|>")]:
            payload = stream(*(event(content=c) for c in " " + start + "secret" + end + "Yes"))
            self.reply(payload, True, chunk=53)
            await self.check(chat(model), payload)

    async def test_release_before_finish(self):
        prefix = event(reasoning_content="draft")
        rest = event(content="hello")
        ready, send, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def paused(reader, writer):
            writer.write(response(prefix, True, hold=True))
            ready.set()
            await send.wait()
            writer.write(rest)
            await finish.wait()
            writer.write(DONE)

        self.queue.append(paused)
        reader, writer = await connect(self.port, chat())
        async with asyncio.timeout(2):
            await ready.wait()
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(reader.read(1), 0.02)
            send.set()
            await reader.readuntil(b"\r\n\r\n")
            self.assertEqual(await reader.readexactly(len(prefix + rest)), prefix + rest)
            finish.set()
            self.assertEqual(await reader.read(), DONE)
        writer.close()
        await writer.wait_closed()
        self.assertEqual(len(self.requests), 1)

    async def test_tool_call_json(self):
        payload = answer(None, "tool_calls", tool_calls=[CALL])
        self.reply(payload)
        await self.check(chat(stream=False, tools=TOOLS), payload)
        self.assertEqual(len(self.requests), 1)

    async def test_fragmented_tool_call_and_late_loop(self):
        items = [event(tool_calls=[dict(index=0, id="call_1", type="function")])]
        for part in [dict(name="find", arguments="{"), dict(arguments='"n":1}')]:
            items.append(event(tool_calls=[dict(index=0, function=part)]))
        payload = stream(*items, event(reasoning_content="Wait! " * 900), finish="tool_calls")
        self.reply(payload, True, chunk=29)
        await self.check(chat(tools=TOOLS), payload)
        self.assertEqual(len(self.requests), 1)

    async def test_invalid_tool_stub_recovers(self):
        self.reply(stream(event(tool_calls=[{"index": 0, "function": {}}])), True)
        payload = stream(event(tool_calls=[CALL]), finish="tool_calls")
        self.reply(payload, True)
        await self.check(chat(tools=TOOLS), payload)
        self.assertEqual(len(self.requests), 2)

    async def test_cutoff_json_and_stream(self):
        for sse in (False, True):
            req = chat(stream=sse, max_tokens=79, tools=TOOLS, response_format={"type": "json_object"},
                       chat_template_kwargs={"terse": True, "enable_thinking": True})
            draft = noise(1600)
            bad = stream(event(reasoning_content=draft), finish="length") if sse else answer("", "length", reasoning=draft)
            good = stream(event(content="{}")) if sse else answer("{}")
            self.reply(bad, sse)
            self.reply(good, sse)
            await self.check(req, good)
            retry = self.received()
            for key in ("tools", "max_tokens", "stream", "response_format", "model"):
                self.assertEqual(retry[key], req[key])
            self.assertEqual(retry["reasoning_effort"], "none")
            self.assertFalse(retry["chat_template_kwargs"]["enable_thinking"])
            self.assertTrue(retry["chat_template_kwargs"]["terse"])
            self.assertIn(draft[-100:], retry["messages"][-2]["content"])
            self.assertNotIn(draft[:100], str(retry))
        self.assertEqual(len(self.requests), 4)

    async def test_inline_empty_native_and_closed_prefill(self):
        for model, text in [(BRACKET, "[THINK]plan[/THINK] "), (CHANNEL, " to=self<|message|>plan<|eom|>")]:
            self.reply(answer(text))
            self.reply(answer("result"))
            await self.check(chat(model, False), answer("result"))
            retry = self.received()
            self.assertNotIn("reasoning_budget_tokens", retry)
            self.assertEqual(retry["continue_final_message"], "content")
            self.assertIn("plan", retry["messages"][-1]["reasoning_content"])

    async def test_channel_tool_recovery(self):
        self.reply(answer(" to=self unfinished", "length"))
        payload = answer(None, "tool_calls", tool_calls=[CALL])
        self.reply(payload)
        await self.check(chat(CHANNEL, False, tools=TOOLS), payload)
        self.assertNotIn("continue_final_message", self.received())

    async def test_rumination_stops_live(self):
        restarts = ["Wait", "Actually", "Let me", "Hold on", "Hmm"] * 2
        text = noise(4000) + "".join(f" {word}, {i}. " for i, word in enumerate(restarts))
        for model, field, prefix in [(PLAIN, "reasoning_content", ""), (OTHER, "reasoning", ""),
                                     (BRACKET, "content", "[THINK]"), (CHANNEL, "content", "to=self")]:
            payload = b"".join(event(content=c) for c in prefix)
            payload += b"".join(event(**{field: text[i:i+127]}) for i in range(0, len(text), 127))
            _, closed = self.stall(payload)
            good = stream(event(content="recovered"))
            self.reply(good, True)
            await self.check(chat(model), good)
            await asyncio.wait_for(closed.wait(), 1)
            self.assertEqual((await self.stats())[model]["loops_caught"], 1)

    async def test_exact_loop_split_nonadjacent(self):
        block = noise(113)
        text = block + "1" + block + "2" + block
        _, closed = self.stall(b"".join(event(reasoning=text[i:i+11]) for i in range(0, len(text), 11)))
        good = stream(event(content="ok"))
        self.reply(good, True)
        await self.check(chat(), good)
        await asyncio.wait_for(closed.wait(), 1)
        self.assertEqual((await self.stats())[PLAIN]["loops_caught"], 1)

    async def test_visible_repetition_untouched(self):
        for text in ['{"rows":[' + '{"text":"Wait <think>"},' * 500 + 'null]}',
                     "| Actually | Hmm |\n" * 400, "```py\n" + "print('Wait')\n" * 500 + "```"]:
            payload = stream(event(content="<think>short</think>" + text))
            self.reply(payload, True)
            await self.check(chat(), payload)
        self.assertEqual((await self.stats())[PLAIN]["loops_caught"], 0)

    async def test_adaptive_caps_on_wire(self):
        for tokens, plain, tools in [(500, 6144, 6144), (4000, 3072, 4096),
                                     (20000, 1536, 2560), (60000, 1024, 2048)]:
            for with_tools, cap in [(False, plain), (True, tools)]:
                req = chat(BRACKET, prompt="x" * (tokens * 4), **({"tools": TOOLS} if with_tools else {}))
                self.assertEqual(guard.budget(req), cap)
                draft = noise(cap * 4)
                good = stream(event(reasoning_content=draft), event(content="ok"))
                self.reply(good, True)
                await self.check(req, good)
                _, closed = self.stall(event(reasoning_content=draft) + event(reasoning_content="x"))
                self.reply(stream(event(content="retry")), True)
                await self.check(req, stream(event(content="retry")))
                await asyncio.wait_for(closed.wait(), 1)
                self.assertEqual(self.received(-2), req)
                self.assertNotIn("reasoning_budget_tokens", self.received())
        stats = (await self.stats())[BRACKET]
        self.assertEqual((stats["budget_aborts"], stats["loops_caught"]), (8, 0))

    async def test_explicit_controls_untouched(self):
        for options in [dict(reasoning_budget_tokens=4096), dict(reasoning_effort="high"),
                        dict(reasoning={"effort": "low"}), dict(thinking={"budget_tokens": 2048}),
                        dict(chat_template_kwargs={"reasoning_effort": "medium"}), dict(reasoning_budget=0)]:
            req = chat(prompt="P" * 240000, **options)
            payload = stream(event(reasoning_content=noise(5500)), event(content="done"))
            self.reply(payload, True)
            await self.check(req, payload)
            self.assertEqual(self.received(), req)
        self.assertEqual((await self.stats())[PLAIN]["budget_aborts"], 0)

    async def test_empty_twice_is_502_and_private_stats(self):
        for sse in [True, False]:
            for _ in range(2):
                self.reply(stream(event(content="   ")) if sse else answer(None), sse)
            code, headers, data = await fetch(self.port, chat(stream=sse, prompt="sensitive"))
            self.assertEqual(code, 502)
            self.assertIn(b"application/json", headers)
            self.assertEqual(json.loads(data)["error"]["type"], "empty_response_recovery_failed")
        self.assertEqual(len(self.requests), 4)
        self.assertEqual(await self.stats(), {PLAIN: dict(requests=2, loops_caught=0, budget_aborts=0,
                                                       empty_recoveries=2, recovery_failures=2)})

    async def test_disconnect_pending_and_committed(self):
        for payload in (None, event(reasoning_content="draft"), event(content="first")):
            started, closed = self.stall(payload)
            reader, writer = await connect(self.port, chat())
            await asyncio.wait_for(started.wait(), 1)
            if payload == event(content="first"):
                await asyncio.wait_for(reader.readuntil(payload), 1)
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(closed.wait(), 0.5)
        self.assertEqual(len(self.requests), 3)

    async def test_chunked_request_multiline_sse(self):
        payload = stream(event(content="yes")).replace(b',"choices":', b',\ndata: "choices":')
        self.reply(payload, True, chunk=3)
        req = chat()
        raw = guard.encode(req)
        reader, writer = await asyncio.open_connection("localhost", self.port, family=socket.AF_INET)
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\n"
                     b"Transfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n")
        async with asyncio.timeout(2):
            self.assertEqual(await reader.readuntil(b"\r\n\r\n"), b"HTTP/1.1 100 Continue\r\n\r\n")
            for part in (raw[:13], raw[13:]):
                writer.write(b"%x\r\n" % len(part) + part + b"\r\n")
            writer.write(b"0\r\n\r\n")
            self.assertEqual((await reader.read()).split(b"\r\n\r\n")[1], payload)
        writer.close()
        await writer.wait_closed()
        self.assertEqual(self.received(), req)
        self.assertNotIn(b"Transfer-Encoding", self.requests[0][0])

    async def test_rumination_threshold_and_window(self):
        restarts = "".join(f" Wait, {i}. " for i in range(10))
        for draft in (noise(3000) + restarts, noise(4000) + restarts[10:], restarts + noise(4000)):
            payload = stream(event(reasoning_content=draft), event(content="ok"))
            self.reply(payload, True)
            await self.check(chat(), payload)
        self.assertEqual((await self.stats())[PLAIN]["empty_recoveries"], 0)

    async def test_explicit_effort_still_stops_loop(self):
        _, closed = self.stall(event(reasoning_content=noise(100) * 3))
        self.reply(stream(event(content="done")), True)
        await self.check(chat(reasoning_effort="high"), stream(event(content="done")))
        await asyncio.wait_for(closed.wait(), 1)
        self.assertEqual(self.received(0)["reasoning_effort"], "high")
        self.assertEqual(self.received(1)["reasoning_effort"], "none")

    async def test_two_aborts_do_not_start_a_third_call(self):
        for _ in range(2):
            self.reply(stream(event(content="<think>" + noise(99) * 3)), True)
        status, _, data = await fetch(self.port, chat(model="other"))
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(data)["error"]["type"], "empty_response_recovery_failed")
        self.assertEqual((await self.stats())["other"]["loops_caught"], 2)
        self.assertEqual(len(self.requests), 2)

    async def test_empty_wire_body_and_orphan_markers(self):
        for empty in (b"", answer("</think>"), answer("to=self<|message|>plan<|eom|>to=user<|message|><|eot|>")):
            self.reply(empty)
            self.reply(answer("ready"))
            await self.check(chat(CHANNEL, False), answer("ready"))
        self.assertEqual((await self.stats())[CHANNEL]["empty_recoveries"], 3)

    async def test_concurrent_requests_stay_isolated(self):
        started, closed = self.stall(event(reasoning="pending"))
        reader, writer = await connect(self.port, chat(PLAIN))
        await asyncio.wait_for(started.wait(), 1)
        self.reply(answer("other"))
        await self.check(chat(OTHER, False), answer("other"))
        self.assertFalse(closed.is_set())
        writer.close()
        await writer.wait_closed()
        await asyncio.wait_for(closed.wait(), 1)
        self.assertEqual(set(await self.stats()), {PLAIN, OTHER})

    async def test_bad_upstream_before_and_after_visible(self):
        self.reply(b"data: malformed\n\n", True)
        code, _, data = await fetch(self.port, chat())
        self.assertEqual(code, 502)
        self.assertEqual(json.loads(data)["error"]["type"], "upstream_error")
        prefix = event(content="ok")
        self.queue.append(response(prefix, True, chunk=7, hold=True))
        await self.check(chat(), prefix)
        self.assertEqual(len(self.requests), 2)

    async def test_nonchat_passthrough(self):
        for path in ["/health", "/v1/models", "/v1/embeddings", "/metrics", "/other?hi=1"]:
            raw = b"\x00\xffopaque"
            self.reply(raw, status=b"207 Multi-Status", headers=b"X-Tag: a\r\nX-Tag: b\r\n", chunk=2)
            status, headers, data = await fetch(self.port, path=path, method="POST", raw=raw)
            self.assertEqual((status, data), (207, raw))
            self.assertIn(b"X-Tag: a\r\nX-Tag: b", headers)
            self.assertIn(path.encode(), self.requests[-1][0])
            self.assertEqual(self.requests[-1][1], raw)
        self.assertEqual(await self.stats(), {})

    async def test_route_prefix_and_backend_error(self):
        self.reply(b"loading", status=b"503 Unavailable")
        result = await fetch(self.port, path=f"/guard/{BRACKET}/health?probe=1")
        self.assertEqual((result[0], result[2]), (503, b"loading"))
        self.assertIn(b"GET /health?probe=1 ", self.requests[0][0])
        self.reply(b'{"error":"slow down"}', status=b"429 Too Many Requests")
        result = await fetch(self.port, chat())
        self.assertEqual((result[0], result[2]), (429, b'{"error":"slow down"}'))
        self.assertEqual(len(self.requests), 2)


if __name__ == "__main__":
    unittest.main()
