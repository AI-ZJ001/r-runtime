"""Local MCP peer shared by Rust and Python tests. No SDK or credentials."""
import json
import os
import sys
import time

mode = sys.argv[1] if len(sys.argv) > 1 else "stdio"
initialized = False
changed = False
list_count = 0
notification = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}


def tool(name):
    return {
        "name": name,
        "description": "Echo an optional action",
        "inputSchema": {
            "type": "object",
            "properties": {"action": {"type": "string"}},
            "additionalProperties": False,
        },
    }


def record_started():
    if path := os.getenv("STARTED"):
        with open(path, "w") as f:
            f.write(str(os.getpid()))


def handle(frame):
    global initialized, changed, list_count
    assert frame["jsonrpc"] == "2.0"
    method = frame["method"]
    params = frame.get("params", {})
    notifications = []
    if method == "initialize":
        assert "capabilities" in params and params["clientInfo"]["name"] == "r-runtime"
        if mode == "missing":
            capabilities = {}
        elif mode == "nochange":
            capabilities = {"tools": {"listChanged": False}}
        elif mode == "oldversion":
            capabilities = {"tools": {}}
        elif mode == "badcap":
            capabilities = {"tools": {"listChanged": "yes"}}
        else:
            capabilities = {"tools": {"listChanged": True}}
        result = {
            "protocolVersion": {"version": "unknown", "oldversion": "2024-11-05"}.get(mode, "2025-06-18"),
            "capabilities": capabilities,
            "serverInfo": {"name": "fixture", "version": "1"},
        }
    elif method == "notifications/initialized":
        initialized = True
        return []
    elif method == "tools/list":
        assert initialized
        if "cursor" in params:
            assert params["cursor"] == "two"
            result = {"tools": [tool("echo_it" if mode == "collision" else "other")]}
            if mode == "cycle":
                result["nextCursor"] = "two"
        else:
            list_count += 1
            if mode == "toomany":
                result = {"tools": [tool(f"t{i}") for i in range(4097)]}
            else:
                name = {
                    "emptyname": "",
                    "longname": "x" * 129,
                    "controlname": "bad\nname",
                }.get(mode, "echo_it" if mode == "collision" else ("new" if changed else "echo.it"))
                result = {"tools": [tool(name)], "nextCursor": "two"}
    else:
        assert method == "tools/call"
        assert params["name"] == "echo.it"
        action = params["arguments"].get("action", "")
        if action == "change":
            changed = True
            notifications.append(notification)
        if action == "crash":
            record_started()
            print("private-canary", file=sys.stderr)
            os._exit(17)
        if action == "slow":
            record_started()
            time.sleep(20)
        if action == "error":
            return [{"jsonrpc": "2.0", "id": frame["id"],
                     "error": {"code": -32602, "message": "private-canary"}}]
        if action == "badresult":
            result = {"content": "not-an-array"}
        elif action == "pid":
            result = {"content": [{"type": "text", "text": str(os.getpid())}]}
        elif action == "envcheck":
            result = {
                "content": [{"type": "text", "text": json.dumps({
                    "keys": sorted(os.environ), "label": os.getenv("LABEL"),
                    "path": os.getenv("PATH"),
                })}],
            }
        else:
            result = {
                "content": [{"type": "text", "text": os.getenv("LABEL", "ok")}],
                "structuredContent": {"lists": list_count},
                "isError": action == "fail",
                "_meta": {"private": "private-canary"},
            }
    return [*notifications, {"jsonrpc": "2.0", "id": -1 if mode == "badid" else frame["id"],
                             "result": result}]


def serve_http():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Event

    trigger = Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/events":
                self.send_error(405)
                return
            assert self.headers["Mcp-Session-Id"] == "fixture"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if trigger.wait(5):
                self.wfile.write(f"data: {json.dumps(notification)}\n\n".encode())
                self.wfile.flush()
                time.sleep(10)

        def do_POST(self):
            frame = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert "text/event-stream" in self.headers["Accept"]
            init = frame["method"] == "initialize"
            if not init:
                assert self.headers["Mcp-Session-Id"] == "fixture"
                assert self.headers["MCP-Protocol-Version"] == "2025-06-18"
            if frame["method"] == "notifications/cancelled":
                print("cancelled", frame["params"]["requestId"], flush=True)
                frames = []
            else:
                frames = handle(frame)
                if self.path == "/events" and len(frames) == 2:
                    frames = frames[1:]
                    trigger.set()
            self.send_response(200 if frames else 202)
            if init:
                self.send_header("Mcp-Session-Id", "fixture")
            sse = frame["method"] == "tools/call"
            self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
            self.end_headers()
            if sse:
                self.wfile.write(b": comment\r\n\r\n")
                for message in frames:
                    self.wfile.write(f"data: {json.dumps(message)}\r\n\r\n".encode())
            elif frames:
                self.wfile.write(json.dumps(frames[0]).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/mcp", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    if mode == "http":
        serve_http()
    else:
        for line in sys.stdin:
            if mode == "hang":
                time.sleep(20)
            elif mode == "oversize":
                print("x" * (4 * 1024 * 1024 + 1), flush=True)
            elif mode == "broken":
                print("not json", flush=True)
            else:
                for response in handle(json.loads(line)):
                    print(json.dumps(response), flush=True)
