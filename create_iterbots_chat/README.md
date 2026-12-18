# Iterbots transcript server

Run from the repository root with the OpenAI Python SDK installed in your venv.
Set `OPENROUTER_API_KEY` in your shell. Each accepted utterance is sent to
`openai/gpt-4o-mini` through OpenRouter for classification and may incur charges.

```bash
source .venv/bin/activate
python -m create_iterbots_chat.server --agents ALPHA BRAVO GAMMA --rounds 200 --output transcript.txt
```

The server listens on localhost port 8080 (change with `--port`). Defaults
come from the cloned config. Use a new output path for each run. The server
writes one UTF-8 transcript when the last round and its replies are complete.
On Ctrl+C or SIGTERM (including `docker stop`), it saves all committed messages,
including an unfinished round. Queued messages and messages still awaiting
classification are excluded. An empty session produces an empty file.
For a single-file Docker mount, create an empty host file with
`touch transcript.txt`, mount it at `/data/transcript.txt` and pass
`--output /data/transcript.txt`. The server writes in place and refuses
nonempty files. Archive the file before starting another run. A forced kill (`SIGKILL`) cannot trigger a save.

## Sending messages

Send messages as they occur. Each successful POST returns the updated status.
For concurrent clients, order is determined when complete requests enter the queue.

```bash
curl http://127.0.0.1:8080/status
curl -H 'Content-Type: text/plain' --data-binary 'ALPHA, Hello, everyone!' http://127.0.0.1:8080/messages
```

Alternatively send JSON with exactly two fields.

```json
{"agentname":"ALPHA","text":"Hello, everyone!"}
```

* Any registered bot may submit at any time during a run. The transcript preserves
  FIFO order, including repeated speakers. The current round header is updated
  as MAIN speakers appear. `GET /status` reports this observed order.
* With just name and text, roles are inferred. An outstanding recipient's next
  message counts as a reply, in any order. A repeat MAIN speaker counts as a
  reaction. Otherwise the speaker starts a MAIN turn, replacing any remaining
  reply expectations. The referee determines interaction and group metadata.
* A round ends after all bots have had a MAIN turn and the last turn's expected
  replies have arrived. Missing replies can leave the last round open.
  Unknown agent names return 409.
* Invalid requests return 400. A referee failure returns 502 without advancing.
  When `complete` is true, further submissions return 409. Stop with Ctrl+C.
* Transcript syntax matches the simulation. The metrics scripts still impose
  their own input filename and cohort rules.

Run offline tests with `python -m unittest create_iterbots_chat.test_server`.
The HTTP test uses a temporary loopback port and a mocked model.

## Original simulation entry point (separate from the server)


This directory contains the closed-loop multi-agent simulation scaffold used to generate the interaction trajectories analyzed in the manuscript.

The implementation includes round-based interaction, agent action ordering, referee-mediated message handling, routing, short-term conversational context, retrieval-backed memory, and transcript logging.

For the complete interaction protocol and experimental settings, see the manuscript and Supplementary Information.

## Entry point

From the repository root:

```bash
python -m simulation.standard_simulation_runner
```

The runner delegates to the simulation components in this directory.

## Configuration

Run-level settings are defined in:

```text
simulation/config.py
```

This includes model/backend configuration, decoding settings, run length, memory settings, retrieval budget, and output locations.

Adjust the configuration before starting a new simulation.

## Main components

```text
agents.py
environment.py
llm_clients.py
memory.py
referee.py
retrieval.py
runner.py
token_utils.py
```

These modules implement the corresponding components of the simulation scaffold.

## Credentials

External API credentials are supplied through environment variables and are not stored in the repository.

The required credentials depend on the backends selected in the simulation configuration.

## Outputs

The simulation writes the interaction transcript and associated runtime records to the locations defined in `config.py`.

For the experimental conditions and analysis cohorts used in the manuscript, see the manuscript.
