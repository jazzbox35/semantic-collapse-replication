import contextlib
from http.client import HTTPConnection
from io import StringIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch

from .environment import Environment
from .referee import RefereeAgent
from .server import Conflict, Server, Session

NAMES = ["ALPHA", "BRAVO", "GAMMA"]


def classification(name, text):
    return dict(action_name="Speak", is_interaction=text != "quiet",
                description="Speaking", valence="neutral",
                group_invitation=text == "invite", agree_to_group=text == "yes",
                targets=["BRAVO"] if text == "direct" else [])


class Tests(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory())) / "transcript.txt"

    @patch(f"{Session.__module__}.monotonic", side_effect=[0, 9, 10, 19, 20])
    def test_periodic_status(self, clock):
        referee = Mock()
        referee.parse_text.side_effect = classification
        session = Session(["ALPHA"], 1, referee, self.output)
        with self.assertLogs(Session.__module__, level="INFO") as logs:
            session.log_status_if_due()
            self.assertFalse(logs.records)
            session.log_status_if_due()
            session.accept("ALPHA", "quiet")
            session.log_status_if_due()
            self.assertEqual(len(logs.records), 2)
            session.log_status_if_due()
        self.assertEqual([record.getMessage() for record in logs.records], [
            "Round 1/1 in progress", "Round 1/1 complete", "Round 1/1 complete",
        ])

    def test_round_logs(self):
        referee = Mock()
        referee.parse_text.side_effect = classification
        with self.assertLogs(Session.__module__, level="INFO") as logs:
            session = Session(NAMES, 2, referee, self.output)
            for number in (1, 2):
                session.accept("ALPHA", "quiet")
                session.accept("BRAVO", "quiet")
                session.accept("GAMMA", "direct")
                self.assertEqual(len(logs.records), 2 * number - 1)
                session.accept("BRAVO", "yes")
        self.assertEqual([record.getMessage() for record in logs.records], [
            "Round 1/2 in progress", "Round 1/2 complete",
            "Round 2/2 in progress", "Round 2/2 complete",
        ])

    def test_matches_simulation(self):
        env = Environment()
        env.referee = Mock()
        env.referee.parse_text.side_effect = classification
        for name in NAMES:
            bot = Mock()
            bot.name = name
            bot.decide_next.side_effect = ["hello", "invite", "quiet", "direct"]
            bot.decide_reaction.return_value = "yes"
            env.agents.append(bot)
        original = StringIO()
        events = []
        with patch.object(random, "shuffle", random.Random(17).shuffle):
            with contextlib.redirect_stdout(original):
                for _ in range(4):
                    env.action_log.clear()
                    env.run_round()
                    env.print_log()
                    events.extend(env.action_log)
        output = self.output
        with patch.object(random, "shuffle", random.Random(17).shuffle):
            session = Session(NAMES, 4, env.referee, output)
            for event in events:
                session.accept(event["actor"], event["raw_text"])
        self.assertEqual(original.getvalue(), output.read_text())
        self.assertTrue(session.status()["complete"])
        with self.assertRaises(Conflict):
            session.accept("ALPHA", "extra")

    def test_arrival_order(self):
        output = self.output
        referee = Mock()
        referee.parse_text.side_effect = classification
        session = Session(NAMES, 2, referee, output)
        for number in (1, 2):
            for name, text in [("GAMMA", "invite"), ("BRAVO", "yes"),
                               ("ALPHA", "yes"), ("GAMMA", "again"),
                               ("BRAVO", "quiet"), ("ALPHA", "quiet")]:
                self.assertFalse(output.exists())
                session.accept(name, text)
        self.assertEqual(list(output.parent.iterdir()), [output])
        for number in (1, 2):
            self.assertIn(f"Round {number} order: ['GAMMA', 'BRAVO', 'ALPHA']", output.read_text())
        speakers = [line.split()[3] for line in output.read_text().splitlines()
                    if line.startswith("[Round")]
        self.assertEqual(speakers, ["GAMMA", "BRAVO", "ALPHA", "GAMMA", "BRAVO", "ALPHA"] * 2)
        self.assertTrue(session.status()["complete"])

    def test_mounted_transcript(self):
        self.output.touch()
        inode = self.output.stat().st_ino
        referee = Mock()
        referee.parse_text.side_effect = classification
        session = Session(NAMES, 2, referee, self.output)
        competing = Session(NAMES, 2, referee, self.output)
        session.accept("BRAVO", "quiet")
        session.finish()
        self.assertEqual(inode, self.output.stat().st_ino)
        self.assertIn("said: 'quiet'", self.output.read_text())
        with self.assertRaises(FileExistsError):
            competing.finish()
        with self.assertRaises(FileExistsError):
            Session(NAMES, 2, referee, self.output)

    def test_stop_early(self):
        referee = Mock()
        referee.parse_text.side_effect = classification
        session = Session(NAMES, 2, referee, self.output)
        for name in NAMES:
            session.accept(name, "quiet")
        session.accept("BRAVO", "invite")
        session.finish()
        session.finish()
        transcript = self.output.read_text()
        self.assertIn("Round 1 order:", transcript)
        self.assertIn("Round 2 order: ['BRAVO']", transcript)
        self.assertEqual(transcript.count("said: 'invite'"), 1)

    def test_stop_between_rounds(self):
        referee = Mock()
        referee.parse_text.side_effect = classification
        session = Session(NAMES, 2, referee, self.output)
        for name in NAMES:
            session.accept(name, "quiet")
        session.finish()
        self.assertNotIn("Round 2", self.output.read_text())

    def test_http_queue(self):
        client = Mock()
        completion = client.chat.completions.create
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.content = json.dumps(classification("", "quiet"))
        completion.side_effect = [RuntimeError("offline"), response, response, response]
        referee = RefereeAgent(model="openai/gpt-4o-mini", client=client)
        output = self.output
        session = Session(NAMES, 1, referee, output)
        with Server(("127.0.0.1", 0), session) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()

            def request(code, body=None, mime="text/plain"):
                conn = HTTPConnection(*server.server_address, timeout=3)
                with contextlib.closing(conn):
                    method, url = ("GET", "/status") if body is None else ("POST", "/messages")
                    conn.request(method, url, body, {"Content-Type": mime})
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, code)
                    return json.loads(resp.read())

            try:
                self.assertEqual(request(200)["order"], [])
                a, b, c = reversed(NAMES)
                request(400, "invalid")
                request(409, "UNKNOWN, hello")
                request(502, a + ", retry")
                self.assertFalse(output.exists())
                request(200, a + ", hello, world")
                request(200, json.dumps(dict(agentname=b, text="two")), "application/json")
                self.assertTrue(request(200, c + ", three")["complete"])
                request(409, a + ", extra")
                self.assertEqual(completion.call_count, 4)
                self.assertIn("said: 'hello, world'", output.read_text())
                self.assertEqual(output.read_text().count("(MAIN)"), 3)
            finally:
                server.shutdown()
                thread.join()
