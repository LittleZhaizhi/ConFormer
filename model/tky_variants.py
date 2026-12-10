"""Shared Tokyo variant names and checkpoint identity."""

FULL = "full"
ABLATIONS = (
    "no-accident", "no-regulation", "layernorm", "mlp", "no-alpha",
    "no-beta", "no-gamma", "no-time", "no-space",
)
VARIANTS = (FULL, *ABLATIONS)


def add_variant_argument(parser):
    parser.add_argument("--variant", choices=VARIANTS, default=FULL)



def mlp_hidden_width(width, condition_width):
    qkv = width * width + (width + condition_width) * 2 * width
    return max(1, round((qkv - 2 * width) / (2 * (2 * width + condition_width + 1))))


def expected_variant_parameters(config, variant):
    base = config.get("expected_trainable_parameters")
    if base is None or variant == FULL:
        return base
    args = config["model_args"]
    width = sum(args[key] for key in (
        "input_embedding_dim", "acc_embedding_dim", "reg_embedding_dim",
        "dow_embedding_dim", "tod_embedding_dim", "node_embedding_dim",
    ))
    condition = width * (args["graph_order"] + 1)
    layers = args["num_layers"]
    if variant == "layernorm":
        return base + layers * 4 * width
    if variant == "mlp":
        hidden = mlp_hidden_width(width, condition)
        mlp = 2 * ((2 * width + condition + 1) * hidden + width)
        qkv = width * width + (width + condition) * 2 * width
        return base + layers * (mlp - qkv)
    return base
