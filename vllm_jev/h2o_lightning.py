"""System One pooling and label readout for H2O-Lightning v1.4.2."""

import asyncio
import json
import math
import time
import uuid
from contextlib import suppress
from functools import partial

import torch

from .h2o_lightning_export import load_label_rows, load_processor
from .h2o_lightning_prompt import H2OLightningCompiler

# Inputs paired with serve_config.two_way.probe_reference. From TWO_WAY_PROBES
# in h2o_lightning_shim.py at 708e93926a034195d908e033fcb796c55398a6f5.
_PROBES = (
    (
        {
            "ticket": "Checkout returns HTTP 500 for every customer since 09:12.",
            "plan": "enterprise",
        },
        {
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
    ),
    (
        "The parcel left the depot on Monday, was scanned in Lyon on Tuesday "
        "and has not moved since.",
        {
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
    ),
    (
        {
            "review": (
                "Battery lasts two days, screen is dim outdoors, support replaced "
                "it once without fuss."
            ),
            "stars": 3,
        },
        {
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
    ),
)


class ReadinessError(RuntimeError):
    """The running engine failed the release's two-way readiness check."""


def _probabilities(rows, group_sizes, hidden, count, temperature):
    # The verifier establishes that the groups flatten to physical row order.
    # CPU double avoids autocast, TF32 and overflow for any finite FP32 inputs.
    sizes = group_sizes[:count]
    logits = rows[: sum(sizes)] @ hidden.to(device="cpu", dtype=torch.float64)
    if all(size == 1 for size in sizes):
        groups = logits
    else:
        groups = torch.stack([g.logsumexp(0) for g in logits.split(sizes)])
    log_p = (groups - logits.logsumexp(0)).clamp_min(math.log(1e-12))
    probabilities = (log_p / temperature).softmax(0)
    if not probabilities.isfinite().all():
        raise RuntimeError("nonfinite H2O-Lightning label probabilities")
    return probabilities.tolist()


def _answer(question, probabilities, floor):
    names = question.names
    if question.kind == "noul":
        p = probabilities[0]
        p = max(floor, p) if p >= 0.5 else min(1 - floor, p)
        result = {"type": "noul", "noul": p}
        if question.threshold is not None:
            result.update(
                threshold=question.threshold, decision=p >= question.threshold
            )
        return result
    named = dict(zip(names, probabilities))
    best = max(probabilities)
    if question.kind == "score":
        return {
            "type": "score",
            "score": sum(i * p for i, p in enumerate(probabilities)),
            "probabilities": named,
            "legend": dict(zip(names, question.descriptions)),
            "confidence": best,
        }
    uniform = 1 / len(names)
    return {
        "type": "choice",
        "choice": names[probabilities.index(best)],
        "probabilities": named,
        "confidence": (best - uniform) / (1 - uniform) if len(names) > 1 else 1.0,
    }


class H2OLightningService:
    def __init__(self, engine_client, path, model_id, max_model_len, max_inflight=128):
        self.engine = engine_client
        self.model_names = [model_id] if isinstance(model_id, str) else model_id
        self.config = json.loads((path / "serve_config.json").read_text())
        rows, groups = load_label_rows(path)
        self.rows = rows.double()
        self.group_sizes = [len(group) for group in groups]
        tokenizer, processor = load_processor(path)
        self.compiler = H2OLightningCompiler(
            tokenizer, processor, self.config, self.config["labels"], max_model_len
        )
        if max_inflight <= 0:
            raise ValueError("VLLM_JEV_MAX_INFLIGHT must be positive")
        self.requests = asyncio.Semaphore(max_inflight)
        self.encodes = asyncio.Semaphore(max_inflight)
        self.processor_lock = asyncio.Lock()
        self.readout_lock = asyncio.Lock()
        self.probe_lock = asyncio.Lock()
        self.ready = False
        self.probe_error = None

    async def _compile(self, state, questions, images=None, assets=None):
        from .endpoint import _compile_serialized

        compile_request = partial(self.compiler.compile, state, questions, images)
        return await _compile_serialized(self.processor_lock, compile_request, assets)

    async def _encode(self, question, mode):
        from vllm import PoolingParams

        from .endpoint import _finish_on_cancel

        options = {"compressed_token_type_ids": 0} if mode == "bidirectional" else {}
        params = PoolingParams(task="embed", use_activation=False, extra_kwargs=options)
        async with self.encodes:
            request_id = f"h2o-{uuid.uuid4().hex}"
            finished = False
            try:
                final = None
                async for output in self.engine.encode(
                    prompt=question.engine_prompt,
                    pooling_params=params,
                    request_id=request_id,
                ):
                    final = output
                if final is None or not final.finished:
                    raise RuntimeError("vLLM returned no finished H2O embedding")
                if (
                    final.prompt_token_ids is None
                    or list(final.prompt_token_ids) != question.expanded_ids
                ):
                    raise RuntimeError("vLLM and H2O expanded prompt IDs differ")
                hidden = getattr(final.outputs, "data", None)
                if (
                    not isinstance(hidden, torch.Tensor)
                    or hidden.dtype != torch.float32
                    or hidden.shape != (2560,)
                    or not hidden.isfinite().all()
                ):
                    raise RuntimeError(
                        "H2O requires a finite FP32 LAST vector of width 2560"
                    )
                finished = True
                return hidden
            except ValueError as error:
                raise RuntimeError("vLLM rejected the compiled H2O prompt") from error
            finally:
                if not finished:
                    with suppress(Exception):
                        await _finish_on_cancel(self.engine.abort(request_id))

    async def _read(self, question, mode, temperature):
        from .endpoint import _compile_serialized

        hidden = await self._encode(question, mode)
        score = partial(
            _probabilities, self.rows, self.group_sizes, hidden, len(question.names)
        )
        p = await _compile_serialized(self.readout_lock, score, temperature)
        return p, hidden

    async def _probe(self):
        two_way = self.config["two_way"]
        anchors = two_way["probe_reference"]
        if len(anchors) != len(_PROBES):
            raise ReadinessError("incomplete H2O release probe anchors")
        error = separation = 0.0
        for i, (state, questions) in enumerate(_PROBES):
            if anchors[i].keys() != questions.keys():
                raise ReadinessError("H2O release probe question mismatch")
            compiled = await self._compile(state, questions)
            if [q.question_id for q in compiled] != list(questions):
                raise ReadinessError("incomplete H2O probe compilation")
            for question in compiled:
                expected = anchors[i][question.question_id]
                if set(question.names) != expected.keys():
                    raise ReadinessError("H2O release probe option mismatch")
                two, hidden = await self._read(question, "bidirectional", 1.0)
                if i == 0 and question.question_id == "outage":
                    if abs(hidden.double().norm().item() - 1) < 1e-3:
                        raise ReadinessError("H2O probe returned a normalized vector")
                one, _ = await self._read(question, "causal", 1.0)
                for name, p2, p1 in zip(question.names, two, one):
                    if not math.isfinite(expected[name]):
                        raise ReadinessError("nonfinite H2O release probe anchor")
                    error = max(error, abs(p2 - expected[name]))
                    separation = max(separation, abs(p2 - p1))
        if error > two_way["probe_tolerance"] or separation < 0.05:
            raise ReadinessError(
                f"H2O two-way probe failed (anchor error {error:.5f}, "
                f"mode separation {separation:.5f})"
            )

    async def _ensure_ready(self):
        async with self.probe_lock:
            if self.probe_error:
                raise ReadinessError(self.probe_error)
            if not self.ready:
                try:
                    await self._probe()
                except Exception as error:
                    self.probe_error = f"H2O-Lightning readiness failed: {error}"
                    raise ReadinessError(self.probe_error) from error
                self.ready = True

    async def systemone(self, payload):
        from .endpoint import _gather_cancel_on_error

        mode = payload.h2o_mode()
        if payload.model not in (None, "vllm-jev", *self.model_names):
            raise ValueError("requested model is not loaded")
        async with self.requests:
            started = time.perf_counter()
            questions = await self._compile(
                payload.state, payload.questions, payload.images, payload.assets
            )
            if mode == "bidirectional" or self.probe_error:
                await self._ensure_ready()
            two_way = mode == "bidirectional"
            settings = self.config["two_way"] if two_way else self.config

            async def answer(question):
                temperature = settings["temperature"][question.kind]
                if question.has_images:
                    temperature = (
                        settings["image_temperature"]
                        if two_way
                        else self.config["image"]["temperature"]
                    )
                probabilities, _ = await self._read(question, mode, temperature)
                return question.question_id, _answer(
                    question, probabilities, settings["noul_floor"]
                )

            answers = await _gather_cancel_on_error(answer(q) for q in questions)
            return {
                "model": self.model_names[0],
                "attention_mode": mode,
                "answers": dict(answers),
                "usage": {
                    "input_tokens": sum(len(q.expanded_ids) for q in questions),
                    "output_tokens": 0,
                },
                "metadata": {"inference_seconds": time.perf_counter() - started},
            }
