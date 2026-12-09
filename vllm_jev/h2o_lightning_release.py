"""Trusted H2O v1.4.2 release identity (usable without torch or vLLM).

Source and reference fixtures are from this exact Hub revision. The token
probes are in tokenizer_contract.json, the raw T=1 anchors in serve_config.json
and their question inputs in h2o_lightning_shim.py. Source scripts never enter
an exported checkpoint.
"""

MODEL_ID = "h2oai/h2o-lightning-4b"
REVISION = "708e93926a034195d908e033fcb796c55398a6f5"
RELEASE_VERSION = "v1.4.2"
PROTOCOL = "h2o_lightning_v1"
MANIFEST = "h2o_lightning_manifest.json"
MAX_POSITION_EMBEDDINGS = 262144
FORMAT = "vllm-jev-h2o-lightning-v1"
WEIGHTS = "model.safetensors"
LABEL_ROWS = "label_rows.lightning"

# sha256 of the 738 sorted physical tensor names, each followed by a newline.
# The release retains the key set from Qwen/Qwen3.5-4B at the base revision
# below, including MTP. This authenticates quick index checks independently of
# editable local index, manifest and safetensors header fields.
KEYS_SHA256 = "ab39b40a3c83c1c80dfd606d7585f35956e036d1994a01460fcb02e58026868b"

# The label-row metadata records a hash computed by the release's
# weights_sha256 method. The byte-for-byte model file hash is in FILES.
LABEL_METADATA = {
    "format": "lightning-label-rows-1",
    "hidden": 2560,
    "num_labels": 255,
    "softcap": "none",
    "lm_head_sha256": "c1251ae9a6846d799ba9ecb73f7a7caaf5cbfe8377b483ed739f4c8940e0ad62",
    "model_sha256": "c1918811fb399707c109392de9bb5a414467156a97b617c34e8c9df75ce1de79",
    "model_sha256_method": "weights_sha256",
    "base_model": "Qwen/Qwen3.5-4B",
    "base_model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
}

FILES = {
    "LICENSE": (
        11544,
        "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
    ),
    "config.json": (
        2872,
        "9217764b18e7182502c371c4309ec1757e1ba8d9ef2b9b1efbaf94de2d331bba",
    ),
    "serve_config.json": (
        3710,
        "f4fa2806a0c4d332c7dc271244c292a29ab94bd844bf5e68c3dcf29690e5828e",
    ),
    "label_rows.lightning": (
        2620688,
        "319a8a6be2f05f0a2d1d39f66a41295f6fc97472aff71bdf7cc127fb9d013fe9",
    ),
    "model.safetensors": (
        9319828352,
        "c9b6290d4c0c4338c37ce37425a978027473e4d45b84e038da2369b76ff8a377",
    ),
    "preprocessor_config.json": (
        390,
        "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    ),
    "video_preprocessor_config.json": (
        385,
        "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    ),
    "tokenizer_contract.json": (
        10320,
        "7eb96aaea6b7dbb495f0840b42f18014ca5a697697305f76f39d46cae890ccb2",
    ),
    "tokenizer/chat_template.jinja": (
        7756,
        "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    ),
    "tokenizer/tokenizer.json": (
        12807982,
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ),
    "tokenizer/tokenizer_config.json": (
        16710,
        "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    ),
    "tokenizer/merges.txt": (
        3353259,
        "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    ),
    "tokenizer/vocab.json": (
        6722759,
        "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    ),
}
