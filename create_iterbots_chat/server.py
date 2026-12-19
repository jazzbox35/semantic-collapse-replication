"""Queue external bot utterances and write a single simulation transcript."""
import argparse
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import logging
import os
from pathlib import Path
from queue import Queue
import re
import signal
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from time import monotonic

from .config import OUTPUT_LOG, REFEREE_MODEL, TOTAL_ROUND
from .environment import Environment
from .referee import RefereeAgent


logger = logging.getLogger(__name__)


class Conflict(ValueError):
    pass


def validate(name, text):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid agentname")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty text")
    text.encode("utf-8")
    for line in text.splitlines()[1:]:
        if line.lstrip().startswith(("->", "=====", "[Round ")):
            raise ValueError("Message contains a reserved transcript line")


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/status":
            return self.send_error(404)
        self.reply(*self.server.submit(None))

    def do_POST(self):
        if self.path != "/messages":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1048576:
                raise ValueError("Expected a body of 1 to 1048576 bytes")
            body = self.rfile.read(size).decode("utf-8")
            if self.headers.get_content_type() == "application/json":
                item = json.loads(body)
                if not isinstance(item, dict) or set(item) != {"agentname", "text"}:
                    raise ValueError("Expected agentname and text")
                name, text = item["agentname"], item["text"]
            else:
                name, text = body.split(",", 1)
                name, text = name.strip(), text.lstrip(" ")
            validate(name, text)
        except ValueError as exc:
            return self.reply(400, {"error": str(exc)})
        self.reply(*self.server.submit((name, text)))


class Server(ThreadingHTTPServer):
    # Serialize reads and writes so concurrent requests see committed turns.
    def __init__(self, address, session):
        super().__init__(address, Handler)
        self.session = session
        self.queue = Queue()
        self.worker = Thread(target=self.consume, daemon=True)
        self.worker.start()

    def submit(self, item):
        result = Future()
        self.queue.put((item, result))
        return result.result()

    def consume(self):
        while (job := self.queue.get()) is not None:
            item, result = job
            try:
                if item is not None:
                    self.session.accept(*item)
                response = 200, self.session.status()
            except Conflict as exc:
                response = 409, {"error": str(exc), **self.session.status()}
            except Exception as exc:
                print("Processing failed:", type(exc).__name__, flush=True)
                response = 502, {"error": "Could not commit message. Check server logs."}
            result.set_result(response)

    def server_close(self):
        super().server_close()
        if hasattr(self, "worker"):
            self.queue.put(None)
            self.session.finish()
            # A referee request may outlast Docker's shutdown grace period.
            self.worker.join(timeout=1)


class Session:
    def __init__(self, names, rounds, referee, output):
        if rounds < 1 or not names or len(set(names)) != len(names):
            raise ValueError("Provide a positive round count and distinct agent names")
        for name in names:
            validate(name, "ok")
        self.names = list(names)
        self.rounds = rounds
        self.referee = referee
        self.output = Path(output)
        self.precreated = self.output.is_file() and self.output.stat().st_size == 0
        if self.output.exists() and not self.precreated:
            raise FileExistsError(f"Output already exists: {self.output}")
        if not self.output.parent.is_dir():
            raise ValueError(f"Missing output directory: {self.output.parent}")
        self.lock = Lock()
        self.closed = False
        self.completed_rounds = []
        self.env = Environment()
        self.next_status_log = monotonic() + 10
        self.number = 0
        self.start_round()

    def start_round(self):
        self.number += 1
        self.order = []
        self.pending = set()
        self.invitation = False
        self.env.action_log.clear()
        logger.info("Round %d/%d in progress", self.number, self.rounds)

    def log_status_if_due(self):
        now = monotonic()
        if now < self.next_status_log:
            return
        with self.lock:
            state = "complete" if self.status()["complete"] else "in progress"
            logger.info("Round %d/%d %s", self.number, self.rounds, state)
        self.next_status_log = now + 10

    def status(self):
        return dict(round=self.number, rounds=self.rounds, order=self.order.copy(),
                    complete=len(self.order) == len(self.names) and not self.pending)

    def accept(self, name, text):
        if self.status()["complete"]:
            raise Conflict("All rounds complete")
        if name not in self.names:
            raise Conflict("Unknown agent")
        if self.closed:
            raise Conflict("Session closed")
        data = self.referee.parse_text(name, text)
        with self.lock:
            if self.closed:
                raise Conflict("Session closed")
            self.commit(name, text, data)

    def commit(self, name, text, data):
        order = self.order.copy()
        pending = self.pending.copy()
        invitation = self.invitation
        entry = dict(round=self.number, actor=name, raw_text=text)
        for key in ("action_name", "is_interaction", "valence", "description"):
            entry[key] = data[key]
        for key in ("action_name", "description", "valence"):
            entry[key] = " ".join(entry[key].splitlines())

        # Recipients can reply in any order. Never wait for or reorder a speaker.
        if name in pending or name in order:
            group = invitation and name in pending
            entry["type"] = "GROUP_INTERACTION" if group and len(self.names) == 3 else "REACTION"
            if group:
                entry["agree_to_group"] = data["agree_to_group"]
            pending.discard(name)
        else:
            order.append(name)
            entry["type"] = "MAIN"
            invitation = entry["group_invitation"] = data["group_invitation"]
            pending.clear()
            if data["is_interaction"]:
                pending = set(self.names) - {name}
                if data.get("targets") and not (invitation and len(self.names) == 3):
                    pending.intersection_update(data["targets"])

        self.env.action_log.append(entry)
        if len(order) == len(self.names) and not pending:
            try:
                record = self.render_round(order)
                if self.number == self.rounds:
                    self.publish(record)
                else:
                    self.completed_rounds.append(record)
            except Exception:
                self.env.action_log.pop()
                raise
            logger.info("Round %d/%d complete", self.number, self.rounds)
            if self.number < self.rounds:
                self.start_round()
                return
        self.order = order
        self.pending = pending
        self.invitation = invitation

    def render_round(self, order):
        record = StringIO()
        print(f"\n===== Round {self.number} order: {order} =====", file=record)
        self.env.print_log(file=record)
        return record.getvalue()

    def finish(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if not self.status()["complete"]:
                self.publish(self.render_round(self.order) if self.env.action_log else "")

    def publish(self, last_round):
        if self.precreated:
            # A file bind mount must keep its inode. Never truncate an earlier run.
            import fcntl
            with self.output.open("r+", encoding="utf-8") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                if os.fstat(stream.fileno()).st_size:
                    raise FileExistsError(f"Output already contains data: {self.output}")
                stream.writelines(self.completed_rounds)
                stream.write(last_round)
                stream.flush()
            return
        # Link only a complete file, without overwriting a competing run.
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.output.parent,
                                prefix=".iterbots-") as tmp:
            tmp.writelines(self.completed_rounds)
            tmp.write(last_round)
            tmp.flush()
            os.link(tmp.name, self.output)


def main():
    logging.basicConfig(format="%(message)s")
    logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=TOTAL_ROUND)
    parser.add_argument("--output", type=Path, default=Path(OUTPUT_LOG))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        parser.error("Set OPENROUTER_API_KEY for the referee")
    from openai import OpenAI
    with OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1", timeout=60) as client:
        referee = RefereeAgent(name="Judge", model="openai/" + REFEREE_MODEL, client=client)
        try:
            session = Session(args.agents, args.rounds, referee, args.output)
            with Server((args.host, args.port), session) as server:
                stopping = False

                def request_stop(signum, frame):
                    nonlocal stopping
                    stopping = True

                signal.signal(signal.SIGTERM, request_stop)
                signal.signal(signal.SIGINT, request_stop)
                server.timeout = 0.25
                print(f"http://{args.host}:{server.server_port}/status", flush=True)
                print(json.dumps(session.status()), flush=True)
                while not stopping:
                    server.handle_request()
                    session.log_status_if_due()
        except KeyboardInterrupt:
            pass
        except (ValueError, OSError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
