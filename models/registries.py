def family_registry(generator_name="", tokenizer_name=""):
    if generator_name.startswith("iMF") or tokenizer_name.startswith("iMF"):
        from models.iMF import registry

        return registry
    return None


def resolve_model_paths(args):
    registry = family_registry(args.generator_name, args.tokenizer_name)
    if registry is None:
        return args

    if not args.tokenizer_ckpt_path:
        args.tokenizer_ckpt_path = registry.ckpt_path("tokenizer", args.tokenizer_name)
    if not args.generator_ckpt_path:
        args.generator_ckpt_path = registry.ckpt_path("generator", args.generator_name)
    return args
