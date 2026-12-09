"""Compile v1.4.2 System One questions into complete Qwen3.5 prefills."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from .h2o_lightning_media import bind_images
from .h2o_lightning_runtime import (
    H2O_IMAGE_SIZE,
    H2O_MAX_IMAGE_TOKENS,
    H2O_PROMPT_MARGIN,
)
from .h2o_lightning_selector import (
    EvidenceSelectionUnsupported,
    render_state,
    select_state,
)

_IMAGE = "<|image_pad|>"
_VISION = "<|vision_start|>" + _IMAGE + "<|vision_end|>"
_THINK = "<think>\n\n</think>\n\n"
_DEFAULT_INSTRUCTIONS = "Answer the question below."
MIN_STATE_BUDGET = 64


def _user_turn(record, instructions, names, descriptions, labels):
    options = "\n".join(
        f"{label}) {name}: {desc}"
        for label, name, desc in zip(labels, names, descriptions)
    )
    return f"record: {record}\nquestion: {instructions}\noptions:\n{options}"


def _chat(tokenizer, config, user, image_count):
    prompt = config["prompt"]
    messages = []
    if prompt.get("system"):
        messages.append({"role": "system", "content": prompt["system"].strip()})
    messages.append({"role": "user", "content": _VISION * image_count + user.strip()})
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    text = prefix + prompt["prefill"]
    if not text.endswith(_THINK + "Answer:"):
        raise RuntimeError("unexpected answer prefix from the training chat template")
    return text


def render_prompt(
    tokenizer,
    serve_config,
    record,
    instructions,
    names,
    descriptions,
    labels,
    image_count=0,
):
    """Render the same complete prompt for the tokenizer contract and for serving."""
    user = _user_turn(record, instructions, names, descriptions, labels)
    return _chat(tokenizer, serve_config, user, image_count)


def _desc(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _options(question):
    kind = question.get("type", "choice")
    criteria = question.get("criteria")
    if kind == "box":
        raise ValueError("box requires constrained generation")
    if kind == "noul":
        if criteria is None:
            criteria = {}
        if not isinstance(criteria, dict):
            raise ValueError("noul criteria must be an object")
        yes = criteria.get("true", criteria.get("yes"))
        no = criteria.get("false", criteria.get("no"))
        return (
            ("true", "false"),
            (
                "the statement holds" if yes in (None, "") else _desc(yes),
                "it does not" if no in (None, "") else _desc(no),
            ),
        )
    if kind == "choice":
        if not isinstance(criteria, dict) or not 1 <= len(criteria) <= 255:
            raise ValueError("choice criteria must map 1–255 options to descriptions")
        if any(not isinstance(k, str) or not k.strip() for k in criteria):
            raise ValueError("choice options require nonempty names")
        return tuple(criteria), tuple(
            name if value is None else _desc(value) for name, value in criteria.items()
        )
    if kind == "score":
        if not isinstance(criteria, list) or not 1 <= len(criteria) <= 255:
            raise ValueError("score criteria must be a list of 1 to 255 levels")
        return tuple(map(str, range(len(criteria)))), tuple(map(_desc, criteria))
    raise ValueError("question type must be choice, noul or score")


def _threshold(question):
    if question.get("type") != "noul":
        return None
    value = question.get("threshold", question.get("noul_threshold"))
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("noul threshold must be a number between 0 and 1")
    return float(value)


@dataclass
class CompiledQuestion:
    question_id: str
    kind: str
    names: tuple[str, ...]
    descriptions: tuple[str, ...]
    threshold: float | None
    engine_prompt: dict
    expanded_ids: list[int]
    has_images: bool


class H2OLightningCompiler:
    def __init__(self, tokenizer, processor, serve_config, labels, max_model_len):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = serve_config
        self.labels = labels
        self.limit = max_model_len - H2O_PROMPT_MARGIN
        self.pad = tokenizer.convert_tokens_to_ids(_IMAGE)
        self.forbidden = (
            set(tokenizer.all_special_tokens)
            | {str(t) for t in tokenizer.added_tokens_decoder.values() if t.special}
            | {"<think>", "</think>"}
        )
        self.special_ids = set(tokenizer.all_special_ids)
        self.special_ids.update(
            i for i, t in tokenizer.added_tokens_decoder.items() if t.special
        )

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _text(self, text):
        if not isinstance(text, str):
            raise ValueError("record keys and prompt text must be strings")
        if any(token in text for token in self.forbidden) or (
            self.special_ids.intersection(self.encode(text))
        ):
            raise ValueError("prompt contains a reserved tokenizer control")

    def _expand(self, ids, counts):
        expanded = []
        index = 0
        for token in ids:
            if token == self.pad:
                if index >= len(counts):
                    raise RuntimeError("image slot count exceeds supplied images")
                expanded.extend([token] * counts[index])
                index += 1
            else:
                expanded.append(token)
        if index != len(counts):
            raise RuntimeError("training tokenizer dropped an image slot")
        return expanded

    def _image_counts(self, images):
        if not images:
            return []
        # Run the actual processor once per request. Validate its replacement
        # of adjacent slots with their individual grids before reusing the grids.
        slots = _VISION * len(images)
        data = self.processor(
            images=images,
            text=[slots],
            return_tensors="pt",
            images_kwargs={"size": H2O_IMAGE_SIZE},
            text_kwargs={"add_special_tokens": False},
        )
        merge = self.processor.image_processor.merge_size
        grids = data["image_grid_thw"].tolist()
        if len(grids) != len(images) or merge != 2:
            raise RuntimeError("unexpected number of grids or spatial merge size")
        counts = []
        for t, h, w in grids:
            if t != 1 or min(h, w) <= 0 or h % merge or w % merge:
                raise RuntimeError("invalid inline image grid")
            count = math.prod((t, h, w)) // (merge * merge)
            if count * 32**2 > H2O_IMAGE_SIZE["longest_edge"]:
                raise RuntimeError("inline image exceeded the processor pixel budget")
            counts.append(count)
        if self._expand(self.encode(slots), counts) != data["input_ids"][0].tolist():
            raise RuntimeError("processor and tokenizer disagree on image slots")
        return counts

    def _cut(self, text, cap):
        if cap <= 0:
            return ""
        ids = self.encode(text)
        if len(ids) <= cap:
            return text
        half = max(1, cap // 2)
        decode = self.tokenizer.decode
        return (
            decode(ids[:half], clean_up_tokenization_spaces=False)
            + "\n...\n"
            + decode(ids[-half:], clean_up_tokenization_spaces=False)
        )

    def _fit(self, state, question, counts, names, descriptions):
        instructions = question.get("instructions", "")
        if not isinstance(instructions, str):
            instructions = json.dumps(instructions, indent=1, allow_nan=False)
        query = instructions
        instructions = instructions.lstrip() or self.config["prompt"].get(
            "default_instructions", _DEFAULT_INSTRUCTIONS
        )
        labels = self.labels[: len(names)]
        extra = sum(counts) - len(counts)

        def render(record):
            user = _user_turn(record, instructions, names, descriptions, labels)
            # Fitting and substitution can join two harmless input pieces.
            self._text(user)
            return self.encode(_chat(self.tokenizer, self.config, user, len(counts)))

        def fits(ids):
            return len(ids) + extra <= self.limit

        full = render_state(state)
        ids = render(full)
        if fits(ids):
            return ids

        empty = render("")
        if not fits(empty):
            # Shorten the requested prompt text in training order. Keep every
            # label, ordinal and vision slot; the response keeps original names.
            for minimum in (True, False):
                for field in ("instructions", "descriptions", "names"):
                    overflow = len(empty) + extra - self.limit
                    if field == "instructions":
                        length = len(self.encode(instructions))
                        cap = max(16, length - overflow - 8) if minimum else 0
                        instructions = self._cut(instructions, cap)
                    else:
                        values = descriptions if field == "descriptions" else names
                        total = sum(len(self.encode(v)) for v in values)
                        cap = max(4, (total - overflow - 8) // len(values))
                        cut = tuple(self._cut(v, cap if minimum else 0) for v in values)
                        if field == "descriptions":
                            descriptions = cut
                        else:
                            names = cut
                    empty = render("")
                    if fits(empty):
                        return empty
            raise ValueError("minimum H2O-Lightning prompt exceeds the engine context")

        spare = self.limit - len(empty) - extra
        # The empty prompt contains three structural tokens per image. Only
        # charge the remaining worst-case pads in the initial release estimate.
        worst_pads = H2O_MAX_IMAGE_TOKENS - 1
        budget = min(spare, self.limit - len(empty) - len(counts) * worst_pads)
        if budget < MIN_STATE_BUDGET:
            # Small contexts can have room for useful evidence once the actual
            # image grids are known, even if a maximum-size grid would not fit.
            budget = spare
        for _ in range(3):
            if budget < MIN_STATE_BUDGET:
                return empty
            try:
                record = select_state(
                    state, query, question.get("criteria"), budget, self.encode
                )
            except EvidenceSelectionUnsupported:
                record = self._cut(full, budget)
            ids = render(record)
            if fits(ids):
                return ids
            budget -= len(ids) + extra - self.limit + 8
        return empty

    def compile(self, state, questions, images=None, assets=None):
        if not isinstance(state, (str, dict, list)):
            raise ValueError("H2O-Lightning state must be text, an object or a list")
        if not isinstance(questions, dict) or not 1 <= len(questions) <= 64:
            raise ValueError("System One requires 1 to 64 questions")
        originals = {}
        for key, q in questions.items():
            if not isinstance(key, str) or not key.strip() or not isinstance(q, dict):
                raise ValueError("questions need nonempty names and object values")
            originals[key] = (*_options(q), _threshold(q))
        state, bound, pictures = bind_images(
            state, questions, images, assets, self._text
        )
        counts = self._image_counts(pictures)
        result = []
        for key, q in bound.items():
            names, descs, threshold = originals[key]
            ids = self._fit(state, q, counts, *_options(q))
            engine_prompt = {"prompt_token_ids": ids}
            if pictures:
                engine_prompt["multi_modal_data"] = {"image": pictures}
            result.append(
                CompiledQuestion(
                    key,
                    q.get("type", "choice"),
                    names,
                    descs,
                    threshold,
                    engine_prompt,
                    self._expand(ids, counts),
                    bool(pictures),
                )
            )
        return result
