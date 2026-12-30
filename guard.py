#!/usr/bin/env python3
"""Watch OpenAI-compatible chat completions for runaway reasoning and empty replies."""

import argparse
import asyncio
import json
import re
from contextlib import asynccontextmanager, closing, suppress
from urllib.parse import urlsplit


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


BUDGET_KEYS = {"reasoning_effort", "reasoning_budget", "reasoning_budget_tokens",
               "thinking_budget", "thinking_budget_tokens", "max_reasoning_tokens"}


def budget(request):
    """Estimate a reasoning cap, or defer to an explicit client budget or effort."""
    for field in (None, "chat_template_kwargs", "extra_body", "reasoning", "thinking", "output_config"):
        options = request if field is None else request.get(field)
        if isinstance(options, dict):
            if BUDGET_KEYS.intersection(options):
                return None
            if field in ("reasoning", "thinking", "output_config") and {"effort", "max_tokens", "budget_tokens"} & options.keys():
                return None

    # No tokenizer dependency or extra inference round trip. Include tool definitions.
    tools = request.get("tools")
    tokens = len(encode([request.get("messages"), tools])) // 4
    if tokens < 4000:
        return 6144
    if tokens < 16000:
        return 4096 if tools else 3072
    if tokens < 49000:
        return 2560 if tools else 1536
    return 2048 if tools else 1024


def recovery(request, profile, notes):
    """Build the single retry, retaining only the tail of the unfinished draft."""
    # Never install a reasoning sampler. A closed assistant turn keeps model output
    # out of system/user instructions, including when the draft quotes a prompt.
    remove = BUDGET_KEYS | {"reasoning", "thinking", "continue_final_message", "add_generation_prompt"}
    retry = {k: v for k, v in request.items() if k not in remove}
    kwargs = {k: v for k, v in (request.get("chat_template_kwargs") or {}).items() if k not in BUDGET_KEYS}
    kwargs.update(enable_thinking=False, thinking=False)
    retry.update(enable_thinking=False, chat_template_kwargs=kwargs)
    messages = retry["messages"] = list(request.get("messages", []))
    draft = notes[-1024:].strip().removeprefix("<|message|>").strip() or "Ready to answer."
    if profile in ("bracket", "channel"):
        # Some templates reject 'none'. Continuing into content closes the
        # reasoning channel in llama.cpp, but a to=user prefix excludes tools.
        retry["reasoning_effort"] = "low"
        if (profile == "bracket" or not request.get("tools")) and (
                not messages or messages[-1].get("role") != "assistant"):
            messages.append(dict(role="assistant", reasoning_content=draft, content=""))
            retry.update(continue_final_message="content", add_generation_prompt=False)
            return retry
    else:
        retry["reasoning_effort"] = "none"
    messages.append(dict(role="assistant", content="Unfinished draft: " + draft))
    messages.append(dict(role="user", content="Give the final answer or tool call directly. Skip further thinking."))
    return retry


RESTART = re.compile(r"\b(?:wait|actually|let me|hold on|hmm)\b", re.I)
THINK = {"<think>": "</think>", "</think>": ""}
BRACKET = {"[THINK]": "[/THINK]", "[/THINK]": ""}
CHANNEL = {
    "to=self": "<|eom|>",
    "<|start|>assistant to=self": "<|eom|>",
    "<|start|>assistant to=user<|message|>": "",
    "to=user<|message|>": "",
    "<|eom|>": "",
    "<|eot|>": "",
}
PROFILES = {
    "auto": THINK | BRACKET | CHANNEL,
    "think": THINK,
    "bracket": THINK | BRACKET,
    "channel": THINK | CHANNEL,
}


def repeated(text, start):
    # Three disjoint occurrences of any 60+ character block must share
    # their first 60 characters. Only look at newly completed substrings.
    for end in range(max(start + 1, 180), len(text) + 1):
        block = text[end-60:end]
        first = text.find(block, max(0, end-3500), end-60)
        if first >= 0 and text.find(block, first+60, end-60) >= 0:
            return True
    return False


class Abort(Exception):
    """Stop generation before releasing any bytes to the caller."""


class Monitor:
    """Track one choice until it produces visible content or a named tool call."""

    def __init__(self, profile, cap):
        self.markers = PROFILES[profile]
        self.cap = cap
        self.chars = self.deltas = 0
        self.notes = self.pending = self.close = ""

    def reason(self, text):
        if not text:
            return
        self.deltas += 1
        self.chars += len(text)
        window = self.notes + text
        self.notes = window[-3500:]
        if repeated(window, len(window) - len(text)):
            raise Abort("loops_caught")
        if self.chars >= 4000 and (self.chars - len(text) < 4000 or RESTART.search(window[-len(text)-10:])):
            if len(RESTART.findall(self.notes)) >= 10:
                raise Abort("loops_caught")
        if self.cap and max(self.deltas, (self.chars + 3) // 4) > self.cap:
            raise Abort("budget_aborts")

    def content(self, text, final):
        # Only the leading region can be reasoning. Keep possible partial markers
        # across deltas, including a split closing marker.
        text = self.pending + text
        self.pending = ""
        while text:
            if self.close:
                before, end, text = text.partition(self.close)
                if not end:
                    for n in range(min(len(before), len(self.close)-1), 0, -1):
                        if before.endswith(self.close[:n]):
                            self.pending, before = before[-n:], before[:-n]
                            break
                self.reason(before)
                if end:
                    self.close = ""
                continue
            text = text.lstrip()
            for marker, close in self.markers.items():
                if text.startswith(marker):
                    self.close = close
                    text = text[len(marker):]
                    break
                if marker.startswith(text) and not final:
                    self.pending = text
                    return False
            else:
                return bool(text)
        return False

    def inspect(self, choice):
        delta = choice.get("delta") or choice.get("message") or {}
        for call in delta.get("tool_calls") or []:
            if ((call.get("function") or {}).get("name") or "").strip():
                return True
        content = delta.get("content") or ""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if self.content(content, "message" in choice or bool(choice.get("finish_reason"))):
            return True
        self.reason(delta.get("reasoning_content") or delta.get("reasoning") or "")
        return False


# One request per connection. Dechunk both directions, keep end-to-end headers
# (including duplicates), and use connection close for unknown response lengths.
HOP = {b"connection", b"keep-alive", b"proxy-connection", b"transfer-encoding",
       b"te", b"trailer", b"upgrade", b"proxy-authenticate", b"proxy-authorization"}


async def read_head(reader):
    block = await reader.readuntil(b"\r\n\r\n")
    first, *lines = block[:-4].split(b"\r\n")
    headers = []
    for line in lines:
        key, value = line.split(b":", 1)
        if not key or key.strip() != key:
            raise ValueError
        headers.append((key, value.strip()))
    return first, headers


def value(headers, key):
    return b", ".join(v for k, v in headers if k.lower() == key)


def head(first, headers, drop=(), extra=()):
    skip = HOP.union(drop, (s.strip().lower() for s in value(headers, b"connection").split(b",")))
    lines = [k + b": " + v for k, v in headers if k.lower() not in skip]
    lines.extend(k + b": " + v for k, v in extra)
    return b"\r\n".join([first, *lines, b"Connection: close\r\n\r\n"])


async def body(reader, headers, response=False):
    coding = value(headers, b"transfer-encoding").lower()
    length = value(headers, b"content-length")
    if coding:
        if coding != b"chunked" or length:
            raise ValueError
        while True:
            size = int((await reader.readuntil(b"\r\n")).split(b";", 1)[0], 16)
            if size < 0:
                raise ValueError
            if size == 0:
                while await reader.readuntil(b"\r\n") != b"\r\n":
                    pass
                return
            while size:
                data = await reader.read(min(size, 65536))
                if not data:
                    raise EOFError
                size -= len(data)
                yield data
            if await reader.readexactly(2) != b"\r\n":
                raise ValueError
    elif length:
        if not length.isdigit():
            raise ValueError
        left = int(length)
        while left:
            data = await reader.read(min(left, 65536))
            if not data:
                raise EOFError
            left -= len(data)
            yield data
    elif response:
        while data := await reader.read(65536):
            yield data


async def collect(chunks):
    return b"".join([data async for data in chunks])


BOUNDARY = re.compile(rb"\r?\n\r?\n")


def send_json(writer, status, obj):
    data = encode(obj)
    writer.write(head(b"HTTP/1.1 " + status, [(b"Content-Type", b"application/json"),
                                             (b"Content-Length", str(len(data)).encode())]) + data)


def error(writer, status, kind, message):
    send_json(writer, status, {"error": {"message": message, "type": kind}})


@asynccontextmanager
async def backend(url, method, target, headers, raw, chat):
    extra = [(b"Host", url.netloc.encode())]
    drop = {b"host", b"content-length", b"expect"}
    if raw or method in (b"POST", b"PUT", b"PATCH") or value(headers, b"content-length"):
        extra.append((b"Content-Length", str(len(raw)).encode()))
    if chat:
        drop.add(b"accept-encoding")
        extra.append((b"Accept-Encoding", b"identity"))
    first = method + b" " + target + b" HTTP/1.1"
    reader, upstream = await asyncio.open_connection(url.hostname, url.port or 80)
    with closing(upstream):
        upstream.write(head(first, headers, drop, extra) + raw)
        await upstream.drain()
        while True:
            status, fields = await read_head(reader)
            proto, number, *_ = status.split()
            if not proto.startswith(b"HTTP/"):
                raise ValueError
            code = int(number)
            if code >= 200:
                break
        yield code, head(status, fields), fields, body(reader, fields, response=True)


class Response:
    """Hold back an upstream 200 until at least one choice is usable."""

    def __init__(self, profile, cap):
        self.profile, self.cap = profile, cap
        self.monitors = {}

    def visible(self, obj):
        for choice in obj.get("choices", []):
            index = choice.get("index", 0)
            if index not in self.monitors:
                self.monitors[index] = Monitor(self.profile, self.cap)
            if self.monitors[index].inspect(choice):
                return True
        return False

    async def checked(self, fields, chunks):
        if b"text/event-stream" not in value(fields, b"content-type").lower():
            data = await collect(chunks)
            if data.strip() and self.visible(json.loads(data)):
                yield data
            return

        # Parse only through the first visible frame. Then relay bytes directly,
        # including any unparsed frames already read in the same network chunk.
        pending = bytearray()
        start = 0
        async for part in chunks:
            pending.extend(part)
            while boundary := BOUNDARY.search(pending, start):
                frame = pending[start:boundary.start()]
                start = boundary.end()
                data = b"\n".join(line[5:].lstrip() for line in frame.splitlines()
                                   if line.startswith(b"data:")).strip()
                if data == b"[DONE]":
                    return
                if data and self.visible(json.loads(data)):
                    yield pending
                    pending = None
                    async for part in chunks:
                        yield part
                    return


class Guard:
    """Route HTTP requests and supervise chat completions before committing headers."""

    def __init__(self, routes, profiles=None):
        if not isinstance(routes, dict) or not routes or not all(isinstance(v, str) for v in routes.values()):
            raise ValueError("--routes must be a nonempty JSON object of HTTP origins")
        self.routes = {key: urlsplit(url) for key, url in routes.items()}
        for url in self.routes.values():
            if (url.scheme != "http" or not url.hostname or url.username is not None
                    or url.path.strip("/") or url.query or url.fragment or url.port == 0):
                raise ValueError("Routes must be plain HTTP origins")
        self.default = self.routes.get("*")
        if len(routes) == 1:
            self.default = next(iter(self.routes.values()))
        self.profiles = {} if profiles is None else profiles
        if not isinstance(self.profiles, dict) or not all(
            isinstance(p, str) and p in PROFILES for p in self.profiles.values()
        ):
            raise ValueError("--profiles must map names to " + ", ".join(PROFILES))
        self.stats = {}

    async def handle(self, reader, writer):
        try:
            first, headers = await read_head(reader)
            method, target, _ = first.split()
            if value(headers, b"expect").lower() == b"100-continue":
                writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            raw = await collect(body(reader, headers))
            path = target.split(b"?", 1)[0]
            if path == b"/guard/stats":
                send_json(writer, b"200 OK", self.stats)
                return
            route = None
            if path.startswith(b"/guard/") and path.count(b"/") >= 3:
                _, _, key, tail = target.split(b"/", 3)
                route = key.decode()
                target = b"/" + tail
                path = target.split(b"?", 1)[0]
            chat = method == b"POST" and path == b"/v1/chat/completions"
            request = json.loads(raw) if chat else {}
            if not isinstance(request, dict) or not isinstance(request.get("messages", []), list):
                raise ValueError
            model = route or request.get("model") or "default"
            if not isinstance(model, str) or not all(isinstance(m, dict) for m in request.get("messages", [])):
                raise ValueError
            url = self.routes.get(model) or self.default
            if not url:
                error(writer, b"404 Not Found", "unknown_route", "No backend for this route")
                return

            # Watch for EOF even before the first upstream header or visible delta.
            job = asyncio.create_task(self.proxy(writer, method, target, headers, raw, url,
                                                 model, request if chat else None))
            eof = asyncio.create_task(reader.read(1))
            try:
                done, _ = await asyncio.wait((job, eof), return_when=asyncio.FIRST_COMPLETED)
                if job in done:
                    await job
            finally:
                job.cancel()
                eof.cancel()
                await asyncio.gather(job, eof, return_exceptions=True)
        except (ValueError, AttributeError, asyncio.LimitOverrunError):
            error(writer, b"400 Bad Request", "invalid_request_error", "Invalid request")
        except (OSError, EOFError):
            pass
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def proxy(self, writer, method, target, headers, raw, url, model, request):
        chat = request is not None
        if chat:
            stats = self.stats.setdefault(model, dict(requests=0, loops_caught=0, budget_aborts=0,
                                                      empty_recoveries=0, recovery_failures=0))
            stats["requests"] += 1
            profile = self.profiles.get(model, self.profiles.get("*", "auto"))
            cap = budget(request)
        sent = False
        for attempt in range(2):
            try:
                async with backend(url, method, target, headers, raw, chat) as result:
                    code, response, fields, chunks = result
                    if chat and code == 200:
                        check = Response(profile, cap)
                        chunks = check.checked(fields, chunks)
                    else:
                        if attempt:
                            stats["recovery_failures"] += 1
                        writer.write(response)
                        sent = True
                        if method == b"HEAD" or code in (204, 304):
                            return
                    async for data in chunks:
                        if not sent:
                            writer.write(response)
                            sent = True
                        writer.write(data)
                        del data
                        await writer.drain()
                    if sent:
                        return
            except Abort as stop:
                stats[str(stop)] += 1
            except (OSError, EOFError, ValueError, TypeError, AttributeError, asyncio.LimitOverrunError):
                if not sent:
                    if attempt:
                        stats["recovery_failures"] += 1
                    error(writer, b"502 Bad Gateway", "upstream_error", "Backend unavailable or invalid response")
                return

            if attempt:
                stats["recovery_failures"] += 1
                error(writer, b"502 Bad Gateway", "empty_response_recovery_failed",
                      "Backend returned no answer or tool call after one recovery")
                return
            stats["empty_recoveries"] += 1
            notes = next((m.notes for m in check.monitors.values() if m.notes), "")
            raw = encode(recovery(request, profile, notes))


async def serve(guard, host, port):
    async with await asyncio.start_server(guard.handle, host, port) as server:
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="""Example: %(prog)s --routes '{"*":"http://localhost:8080"}'""",
    )
    parser.add_argument("--host", default="localhost", help="listen address (default: %(default)s)")
    parser.add_argument("--port", type=int, default=8390, help="listen port (default: %(default)s)")
    parser.add_argument(
        "--routes", metavar="JSON", type=json.loads, required=True,
        help='map model or route names to HTTP origins, with "*" as fallback',
    )
    parser.add_argument(
        "--profiles", metavar="JSON", type=json.loads,
        help='map names or "*" to a reasoning profile (auto, think, bracket, channel)',
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        guard = Guard(args.routes, args.profiles)
        asyncio.run(serve(guard, args.host, args.port))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
