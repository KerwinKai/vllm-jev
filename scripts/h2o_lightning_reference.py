r"""Run one H20-3e acceptance pass per attention backend.

Example (run on the instrumented server host, with a separate v1.4.2 shim
serving the default profile)::

    python scripts/h2o_lightning_reference.py --url http://localhost:8000 \
        --reference-url http://localhost:8741 --backend FLASH_ATTN \
        --receipt-image /path/to/h2o-lightning-4b/example_receipt.png \
        --worker-evidence worker.json --report flash.json

--serve-config defaults to serve_config.json next to the receipt. Its pinned
digest authenticates the six raw anchors. A live reference can be recorded
with --save-reference-json and replayed with --reference-json. Each recording
binds full /v1/systemone responses to the exact requests by hash. Live capture
checks the shim's /health identity and effective default settings against the
pinned serve_config.json and includes the observed settings in the recording.
For shims that omit the Git SHA, the recording identifies the revision as
inferred from the matching release profile.

The worker must write --worker-evidence before the HTTP pass finishes. Supply
a JSON object with revision, reference_revision, reference_profile ("default"),
device, vllm_version, transformers_version, torch_version, cuda_version,
launch_command, max_model_len, model_runner ("MRv1"), head_dtype ("float32"),
attention_backend, sdpa_backend (FLASH_ATTENTION or EFFICIENT_ATTENTION),
peak_gpu_memory_bytes and worker_steps.
Each instrumented step records unix_time_ns, modes and prompt_lengths (one
entry per real span). Run the harness and worker on synchronized clocks.
expanded_id_hashes maps text, receipt, images2 and images4 to objects with
native and reference SHA-256 digests of the expanded prompt IDs (the same
canonical serialization on both sides, concatenating questions in order).
The pinned revision/profile and observed measurements belong to this run.
Missing independent reference or worker evidence leaves acceptance failed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from threading import Barrier

REVISION = "708e93926a034195d908e033fcb796c55398a6f5"
SERVE_CONFIG_SHA256 = "f4fa2806a0c4d332c7dc271244c292a29ab94bd844bf5e68c3dcf29690e5828e"
# Digests in the v1.4.2 label_rows.lightning metadata (not file digests).
LABEL_ROW_HASHES = dict(
    model_sha256="c1918811fb399707c109392de9bb5a414467156a97b617c34e8c9df75ce1de79",
    lm_head_sha256="c1251ae9a6846d799ba9ecb73f7a7caaf5cbfe8377b483ed739f4c8940e0ad62",
)
PARITY_LIMIT = 0.015
SEPARATION_MIN = 0.05
MODES = ("bidirectional", "causal")
MATH_TOL = 1e-6

# TWO_WAY_PROBES in h2o_lightning_shim.py at REVISION. Kept independent of
# the endpoint's readiness implementation so a change there cannot move the test.
TWO_WAY_PROBES = (
    {
        "state": {
            "ticket": "Checkout returns HTTP 500 for every customer since 09:12.",
            "plan": "enterprise",
        },
        "questions": {
            "outage": {
                "type": "noul",
                "instructions": "Is this a full outage?",
                "criteria": {"true": "yes", "false": "no"},
            },
            "team": {
                "type": "choice",
                "instructions": "Which team should take it?",
                "criteria": {
                    "payments": "Payments",
                    "web": "Web frontend",
                    "support": "Customer support",
                },
            },
        },
    },
    {
        "state": "The parcel left the depot on Monday, was scanned in Lyon on Tuesday "
        "and has not moved since.",
        "questions": {
            "lost": {
                "type": "noul",
                "instructions": "Should the parcel be declared lost?",
                "criteria": {"true": "yes", "false": "no"},
            },
            "next": {
                "type": "choice",
                "instructions": "What should happen next?",
                "criteria": {
                    "wait": "Wait two more days",
                    "trace": "Open a trace with the carrier",
                    "refund": "Refund the customer now",
                },
            },
        },
    },
    {
        "state": {
            "review": "Battery lasts two days, screen is dim outdoors, "
            "support replaced it once without fuss.",
            "stars": 3,
        },
        "questions": {
            "tone": {
                "type": "score",
                "instructions": "How positive is the review?",
                "criteria": ["Negative", "Mixed", "Positive"],
            },
            "issue": {
                "type": "choice",
                "instructions": "What is the main complaint?",
                "criteria": {
                    "battery": "Battery",
                    "screen": "Screen",
                    "support": "Support",
                    "none": "No complaint",
                },
            },
        },
    },
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(obj, expected, where):
    actual = list(obj) if isinstance(obj, dict) else type(obj).__name__
    require(
        isinstance(obj, dict) and obj.keys() == set(expected),
        f"{where}: expected keys {list(expected)}, got {actual}",
    )


def number(value, where):
    require(
        type(value) in (int, float) and math.isfinite(value),
        f"{where}: expected a finite number",
    )
    return value


def close(actual, expected, where):
    require(
        abs(number(actual, where) - expected) <= MATH_TOL,
        f"{where}: {actual} differs from {expected}",
    )


def distribution(values, names, where, tol=MATH_TOL):
    keys(values, names, where)
    for key, value in values.items():
        require(0 <= number(value, key) <= 1, f"{where}.{key}: outside [0,1]")
    require(
        abs(sum(values.values()) - 1) <= tol,
        f"{where}: distribution does not sum to one",
    )
    # Answer ties use the request's option order, independent of JSON object ordering.
    return {k: values[k] for k in names}


def answers(body, request, *, native):
    mode = request["attention_mode"]
    require(body["attention_mode"] == mode, f"expected {mode} response")
    questions = request["questions"]
    keys(body["answers"], questions, "answers")
    if native:
        usage = body["usage"]
        require(
            type(usage["input_tokens"]) is int and usage["input_tokens"] > 0,
            "invalid input token count",
        )
        require(
            type(usage["output_tokens"]) is int and usage["output_tokens"] == 0,
            "expected zero output tokens",
        )
    result = {}
    for qid, question in questions.items():
        ans = body["answers"][qid]
        kind = question["type"]
        require(ans["type"] == kind, f"{qid}: answer type changed")
        if kind == "noul":
            p = number(ans["noul"], qid)
            require(0 <= p <= 1, f"{qid}: invalid noul")
            threshold = question.get("threshold", question.get("noul_threshold"))
            selection = p >= (0.5 if threshold is None else threshold)
            if threshold is not None:
                close(ans["threshold"], threshold, qid)
                require(ans["decision"] is selection, f"{qid}: invalid decision")
            probs = {"true": p, "false": 1 - p}
        else:
            criteria = question["criteria"]
            names = (
                list(criteria)
                if kind == "choice"
                else [str(i) for i in range(len(criteria))]
            )
            probs = distribution(ans["probabilities"], names, qid)
            selection = max(probs, key=probs.get)
            best = probs[selection]
            if kind == "choice":
                require(
                    ans["choice"] == selection,
                    f"{qid}: choice disagrees with probabilities",
                )
                close(
                    ans["confidence"],
                    (
                        (best * len(names) - 1) / (len(names) - 1)
                        if len(names) > 1
                        else 1.0
                    ),
                    qid,
                )
            else:
                require(
                    ans["legend"] == dict(zip(names, criteria)),
                    f"{qid}: score legend differs",
                )
                close(ans["score"], sum(int(i) * p for i, p in probs.items()), qid)
                close(ans["confidence"], best, qid)
        result[qid] = (probs, selection)
    return result


def powered(dist, exponent):
    weights = {key: value**exponent for key, value in dist.items()}
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()}


def distance(a, b):
    keys(a, b, "probabilities")
    return max(abs(a[k] - b[k]) for k in a)


def compare(actual, expected):
    keys(actual, expected, "questions")
    differences = {k: distance(actual[k][0], expected[k][0]) for k in expected}
    mismatches = [k for k in expected if actual[k][1] != expected[k][1]]
    error = max(differences.values())
    return {
        "passed": error <= PARITY_LIMIT and not mismatches,
        "max_abs_error": error,
        "per_question_error": differences,
        "answer_mismatches": mismatches,
        "answer_agreement": (len(expected) - len(mismatches)) / len(expected),
    }


def endpoint(url):
    url = url.rstrip("/")
    if url.endswith("/v1/systemone"):
        return url
    return url.removesuffix("/v1") + "/v1/systemone"


def parse_json(data):
    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    return json.loads(data, object_pairs_hook=unique_keys)


def post(url, payload, timeout):
    request = urllib.request.Request(
        endpoint(url),
        json.dumps(payload, allow_nan=False).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, parse_json(response.read())
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, exc.read(8192).decode(errors="replace")


def fetch(send, request, *, native=True):
    status, body = send(request)
    require(status == 200, f"unexpected HTTP {status}: {str(body)[:500]}")
    return answers(body, request, native=native), body


def pinned_config(args):
    path = args.serve_config or args.receipt_image.with_name("serve_config.json")
    data = path.read_bytes()
    require(
        hashlib.sha256(data).hexdigest() == SERVE_CONFIG_SHA256,
        "serve_config.json differs from pinned v1.4.2",
    )
    return parse_json(data)


def probe_gate(send, cfg):
    two = cfg["two_way"]
    require(
        cfg["noul_floor"] == two["noul_floor"] == 0,
        "probe inversion requires zero noul floors",
    )
    require(two["probe_tolerance"] == 0.05, "wrong release probe tolerance")
    anchors = two["probe_reference"]
    require(len(anchors) == len(TWO_WAY_PROBES), "expected three probe sets")
    details = {}
    for probe, anchor in zip(TWO_WAY_PROBES, anchors):
        keys(anchor, probe["questions"], "anchor questions")
        responses = {
            mode: fetch(send, dict(probe, attention_mode=mode))[0] for mode in MODES
        }
        for key, q in probe["questions"].items():
            kind = q["type"]
            served = responses["bidirectional"][key][0]
            # Release anchors are rounded independently.
            raw = distribution(anchor[key], served, key, tol=1e-4)
            temp = two["temperature"][kind]
            b = powered(served, temp)
            c = powered(responses["causal"][key][0], cfg["temperature"][kind])
            calibrated = powered(raw, 1 / temp)
            details[key] = {
                "raw_anchor": raw,
                "recovered_bidirectional": b,
                "recovered_causal": c,
                "served": served,
                "calibrated_anchor": calibrated,
                "raw_error": distance(b, raw),
                "served_error": distance(served, calibrated),
                "separation": distance(b, c),
            }
    raw = max(v["raw_error"] for v in details.values())
    served = max(v["served_error"] for v in details.values())
    separation = max(v["separation"] for v in details.values())
    return {
        "passed": raw <= two["probe_tolerance"]
        and served <= two["probe_tolerance"]
        and separation >= SEPARATION_MIN,
        "max_raw_error": raw,
        "max_served_error": served,
        "max_raw_separation": separation,
        "questions": details,
    }


def image_url(data):
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def fixed_cases(receipt):
    # Text and receipt questions follow the model card's v1 System One examples.
    first = TWO_WAY_PROBES[0]
    text = dict(
        first,
        questions=dict(
            first["questions"],
            urgency={
                "type": "score",
                "instructions": "How urgent is it?",
                "criteria": ["Low", "Medium", "High"],
            },
        ),
    )
    image = {
        "state": {
            "receipt": image_url(receipt),
            "claim": {
                "employee": "J. Ortiz",
                "category": "office supplies",
                "amount": "444.26",
            },
        },
        "questions": {
            "matches": {
                "type": "noul",
                "instructions": "The receipt total equals claim.amount.",
                "criteria": {"true": "Same amount", "false": "Different amount"},
                "threshold": 0.8,
            },
            "items": {
                "type": "choice",
                "instructions": "How many item lines are on the receipt?",
                "criteria": {"three": "3", "four": "4", "five": "5", "six": "6"},
            },
            "legible": {
                "type": "score",
                "instructions": "How legible is the receipt?",
                "criteria": ["Unreadable", "Partly readable", "Fully readable"],
            },
        },
    }
    return {"text": text, "receipt": image}


def mode_cases(cases):
    return {
        f"{name}/{mode}": dict(cases[name], attention_mode=mode)
        for name, mode in product(cases, MODES)
    }


def fingerprint(payload):
    # Choice order affects the prompt, so never sort request keys here.
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def reference_provenance(args):
    cfg = pinned_config(args)
    base = endpoint(args.reference_url).removesuffix("/v1/systemone")
    request = urllib.request.Request(base + "/health")
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        require(response.status == 200, "reference /health must be ready")
        health = parse_json(response.read())

    def checked_fields(obj, expected):
        require(isinstance(obj, dict), "missing reference /health provenance")
        for key, value in expected.items():
            require(
                key in obj and obj[key] == value,
                f"reference /health: expected {key}={value!r}",
            )
        return {key: obj[key] for key in expected}

    # The v1.4.2 shim reports effective settings rather than a Git SHA or
    # profile name. In particular the DI profile sets a floor and a reread.
    prompt = cfg["prompt"]
    observed = checked_fields(
        health,
        {
            "shim": "h2o-lightning-shim",
            "ok": True,
            "model": cfg["model"],
            "layout": prompt["layout"],
            "prefill": prompt["prefill"],
            "chat_template": prompt["chat_template"],
            "state_compact": prompt["state_compact"],
            "selector": prompt.get("selector", "v2"),
            "state_cap": None,
            "max_state_tokens": prompt["max_state_tokens"],
            "temperature_by_type": cfg["temperature"],
            "attention_mode": cfg["two_way"]["default"],
        },
    )
    observed["noul_floor"] = checked_fields(
        health.get("noul_floor"), {"value": cfg["noul_floor"]}
    )
    observed["images"] = checked_fields(
        health.get("images"),
        {k: cfg["image"][k] for k in ("max_images", "max_pixels", "temperature")},
    )
    modes = health.get("modes")
    require(
        isinstance(modes, list) and set(modes) == set(MODES),
        "reference /health must report both attention modes",
    )
    observed["modes"] = modes
    # A separate pooling engine publishes its own calibration and label rows;
    # the single-engine per-request-attention build only lists the two modes.
    if "two_way" in health:
        two_way = cfg["two_way"]
        observed["two_way"] = checked_fields(
            health["two_way"],
            {
                "temperature_by_type": two_way["temperature"],
                "noul_floor": two_way["noul_floor"],
                "image_temperature": two_way["image_temperature"],
            },
        )
        rows = health["two_way"].get("label_rows", {})
        if any(key in rows for key in LABEL_ROW_HASHES):
            observed["two_way"]["label_rows"] = checked_fields(rows, LABEL_ROW_HASHES)
    require(health.get("reread_below") is None, "reference /health has reread enabled")
    for key, value in (("revision", REVISION), ("profile", "default")):
        if key in health:
            observed.update(checked_fields(health, {key: value}))
    return dict(
        observed,
        reread_below=None,
        serve_config_sha256=SERVE_CONFIG_SHA256,
        revision_source="health" if "revision" in health else "inferred_from_profile",
    )


def parity_gate(served, cases, args):
    requests = mode_cases(cases)
    if args.reference_url:
        require(
            endpoint(args.reference_url) != endpoint(args.url),
            "reference URL must identify an independent server",
        )
        provenance = reference_provenance(args)
        recording = {
            "revision": REVISION,
            "profile": "default",
            "provenance": provenance,
            "responses": {},
        }
        for key, req in requests.items():
            _, body = fetch(
                lambda p: post(args.reference_url, p, args.timeout), req, native=False
            )
            require(
                body.get("model") == provenance["model"]
                and body.get("probability_source") == "native"
                and body.get("usage", {}).get("output_tokens") == len(req["questions"]),
                f"{key}: response lacks the reference shim's readout metadata",
            )
            recording["responses"][key] = {
                "request_sha256": fingerprint(req),
                "response": body,
            }
        if args.save_reference_json:
            args.save_reference_json.write_text(
                json.dumps(recording, indent=2, allow_nan=False) + "\n"
            )
    else:
        require(
            args.reference_json,
            "missing independent --reference-url or --reference-json",
        )
        recording = parse_json(args.reference_json.read_bytes())
    require(
        recording["revision"] == REVISION and recording["profile"] == "default",
        "reference revision/profile mismatch",
    )
    keys(recording["responses"], requests, "reference cases")
    result = {}
    for key, req in requests.items():
        item = recording["responses"][key]
        require(
            item["request_sha256"] == fingerprint(req),
            f"{key}: reference request hash mismatch",
        )
        reference = answers(item["response"], req, native=False)
        result[key] = compare(fetch(served, req)[0], reference)
    return dict(
        comparison_gate(result),
        request_hashes={k: fingerprint(p) for k, p in requests.items()},
    )


def comparison_gate(results):
    return {
        "passed": all(v["passed"] for v in results.values()),
        "max_abs_error": max(v["max_abs_error"] for v in results.values()),
        "cases": results,
    }


def mixed_gate(send, cases, context):
    from PIL import Image

    extra = []
    for size, color in [((128, 256), "red"), ((384, 128), "blue"), ((96, 96), "green")]:
        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, format="PNG")
        extra.append(image_url(buf.getvalue()))
    image = cases["receipt"]
    long = {
        "state": " x",
        "questions": {"outage": TWO_WAY_PROBES[0]["questions"]["outage"]},
    }
    _, short = fetch(send, dict(long, attention_mode="causal"))
    # Qwen's ' x' is a single token. Measure the template overhead and verify
    # the actual worker's input count to detect silent truncation or fitting.
    target = context - 16
    repetitions = target - short["usage"]["input_tokens"] + 1
    require(repetitions > 1, "context too small for long case")
    long["state"] = " x" * repetitions
    reqs = mode_cases(
        dict(
            cases,
            images2=dict(image, images=extra[:1]),
            images4=dict(image, images=extra),
            long=long,
        )
    )
    box = {
        "state": "Locate the receipt.",
        "questions": {"where": {"type": "box", "instructions": "the receipt"}},
        "attention_mode": "bidirectional",
    }

    def call(key):
        if key == "box":
            status, body = send(box)
            require(
                status == 422 and "constrained generation" in str(body).lower(),
                "box: expected constrained generation diagnostic with HTTP 422, "
                f"got {status} {str(body)[:500]}",
            )
            return None
        result, body = fetch(send, reqs[key])
        count = body["usage"]["input_tokens"]
        if key.startswith("long/"):
            require(
                count == target,
                f"{key}: observed {count}, expected {target} expanded tokens",
            )
        return result, count

    job_keys = [*reqs, "box"]
    serial = {k: call(k) for k in job_keys}
    start = time.time_ns()
    barrier = Barrier(len(job_keys))

    def concurrent(key):
        barrier.wait(timeout=60)
        return call(key)

    with ThreadPoolExecutor(max_workers=len(job_keys)) as pool:
        mixed = dict(zip(job_keys, pool.map(concurrent, job_keys)))
    end = time.time_ns()
    results = {}
    for k in reqs:
        baseline, count = serial[k]
        actual, observed = mixed[k]
        require(observed == count, f"{k}: expanded length changed under concurrency")
        results[k] = dict(compare(actual, baseline), input_tokens=count)
    for k in ("text/bidirectional", "receipt/causal"):
        actual, observed = call(k)
        require(
            observed == serial[k][1], f"{k}: expanded length changed after mixed pass"
        )
        results[f"after/{k}"] = compare(actual, serial[k][0])
    return dict(
        comparison_gate(results), box_status=422, concurrent_window_ns=[start, end]
    )


def hardware_gate(args, mixed):
    require(args.worker_evidence, "missing --worker-evidence")
    evidence = parse_json(args.worker_evidence.read_bytes())
    # Never include non-JSON instrumentation data (NaN/Infinity) in a report.
    json.dumps(evidence, allow_nan=False)
    for key in (
        "device",
        "torch_version",
        "cuda_version",
        "launch_command",
        "sdpa_backend",
    ):
        require(
            isinstance(evidence[key], str) and evidence[key].strip(), f"missing {key}"
        )
    expected = {
        "revision": REVISION,
        "reference_revision": REVISION,
        "reference_profile": "default",
        "model_runner": "MRv1",
        "head_dtype": "float32",
        "attention_backend": args.backend,
        "max_model_len": args.max_model_len,
    }
    for k, value in expected.items():
        require(evidence[k] == value, f"{k}: expected {value}, got {evidence[k]}")
    require(
        evidence["sdpa_backend"] in {"FLASH_ATTENTION", "EFFICIENT_ATTENTION"},
        "expected fused SDPA",
    )
    require(evidence["vllm_version"].split("+")[0] == "0.29.0", "expected vLLM 0.29.0")
    device = evidence["device"].strip().upper().removeprefix("NVIDIA ").strip()
    require(device == "H20-3E", "expected H20-3e GPU")
    require(
        evidence["transformers_version"].startswith("5.10."),
        "expected Transformers 5.10.x",
    )
    require(
        type(evidence["peak_gpu_memory_bytes"]) is int
        and evidence["peak_gpu_memory_bytes"] > 0,
        "missing peak GPU memory",
    )
    bindings = evidence["expanded_id_hashes"]
    keys(bindings, ("text", "receipt", "images2", "images4"), "expanded ID evidence")
    for name, hashes in bindings.items():
        digest = hashes["native"]
        require(
            isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
            and digest == hashes["reference"],
            f"{name}: expanded token hash mismatch",
        )
    require("concurrent_window_ns" in mixed, "missing concurrent HTTP timing evidence")
    start, end = mixed["concurrent_window_ns"]
    for step in evidence["worker_steps"]:
        modes, lengths = step["modes"], step["prompt_lengths"]
        if (
            start <= step["unix_time_ns"] <= end
            and set(modes) == set(MODES)
            and len(modes) == len(lengths)
            and len(set(lengths)) >= 2
            and all(type(n) is int and n > 0 for n in lengths)
        ):
            return {
                **{k: v for k, v in evidence.items() if k != "worker_steps"},
                "mixed_step": step,
                "passed": True,
            }
    raise ValueError(
        "no measured mixed-mode unequal-length worker step during concurrent HTTP pass"
    )


def run(args):
    gates = {}

    def gate(name, function):
        try:
            gates[name] = function()
        except Exception as error:
            gates[name] = {"passed": False, "error": f"{type(error).__name__}: {error}"}

    def served(req):
        return post(args.url, req, args.timeout)

    gate("probes", lambda: probe_gate(served, pinned_config(args)))

    def cases():
        return fixed_cases(args.receipt_image.read_bytes())

    gate("reference_parity", lambda: parity_gate(served, cases(), args))
    gate("serial_concurrent", lambda: mixed_gate(served, cases(), args.max_model_len))
    gate("worker", lambda: hardware_gate(args, gates["serial_concurrent"]))
    return {
        "passed": all(g["passed"] for g in gates.values()),
        "revision": REVISION,
        "backend": args.backend,
        "url": args.url,
        "reference": args.reference_url or str(args.reference_json or ""),
        "receipt_image": str(args.receipt_image),
        "max_model_len": args.max_model_len,
        "tolerances": {
            "raw_anchor": 0.05,
            "calibrated_anchor": 0.05,
            "min_mode_separation": SEPARATION_MIN,
            "reference_probability": PARITY_LIMIT,
            "concurrent_drift": PARITY_LIMIT,
            "required_answer_agreement": 1.0,
        },
        "gates": gates,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--reference-url", help="independent v1.4.2 default-profile shim"
    )
    source.add_argument(
        "--reference-json", type=Path, help="recording from --save-reference-json"
    )
    parser.add_argument("--save-reference-json", type=Path)
    parser.add_argument("--serve-config", type=Path)
    parser.add_argument(
        "--receipt-image",
        type=Path,
        default=Path("example_receipt.png"),
    )
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument(
        "--backend", choices=["FLASH_ATTN", "TRITON_ATTN"], default="FLASH_ATTN"
    )
    parser.add_argument("--worker-evidence", type=Path)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--report", type=Path, help="also write the JSON report to this file"
    )
    args = parser.parse_args(argv)
    if args.save_reference_json and not args.reference_url:
        parser.error("--save-reference-json requires --reference-url")
    report = run(args)
    data = json.dumps(report, indent=2, allow_nan=False)
    print(data)
    if args.report:
        args.report.write_text(data + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
