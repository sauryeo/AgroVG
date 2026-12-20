from __future__ import annotations

from importlib import import_module
from typing import Any

from config import cfg
from models.mapping import model_path

BAI_CLAUDE_MODELS = [
    "Claude-Sonnet-4.6",
    "Claude-Sonnet4.6",
    "Claude-sonnet-4.6",
    "Claude-sonnet4.6",
    "claude-sonnet-4.6",
    "claude-sonnet4.6",
]


def _load_attr(module_name: str, attr_name: str) -> Any:
    module = import_module(module_name)
    return getattr(module, attr_name)


def get_model(args):
    model_name = getattr(args, "model_path", None) or model_path.get(args.model, None)

    if args.model in ["GPT-4o", "GPT-5", "GPT-5.4", "Gemini-1.5-Flash", "Gemini-1.5-Pro", "Claude-3.5-Sonnet"]:
        OpenAIClient = _load_attr("models.open_model", "OpenAIClient")
        api_key = cfg.OPENAI.KEY.get(args.model)
        if not api_key:
            raise ValueError(
                f"Missing API key for {args.model}. "
                f"Set OPENAI_API_KEY or the AgroVG-specific environment variable for this model."
            )
        return OpenAIClient(
            base_url=cfg.OPENAI.URL,
            api_key=api_key,
            prompt=args.prompt,
            model=model_name,
            temperature=args.temperature,
        )

    if args.model in BAI_CLAUDE_MODELS:
        BAIClaudeClient = _load_attr("models.bai_claude", "BAIClaudeClient")
        if not cfg.BAI.KEY:
            raise ValueError(
                f"Missing API key for {args.model}. "
                "Set AGROVG_BAI_API_KEY or BAI_API_KEY."
            )
        return BAIClaudeClient(
            base_url=cfg.BAI.URL,
            api_key=cfg.BAI.KEY,
            prompt=args.prompt,
            model=model_name,
            temperature=args.temperature,
            max_tokens=getattr(args, "max_new_tokens", 256),
        )

    if args.model in ["TinyLLaVA"]:
        TinyLLaVAClient = _load_attr("models.TinyLLaVA", "TinyLLaVAClient")
        return TinyLLaVAClient(model_name=model_name, prompt=args.prompt)

    if args.model in ["InternVL2-2B", "InternVL2-4B", "InternVL2-8B", "InternVL2-26b"]:
        InternVLClient = _load_attr("models.InternVL", "InternVLClient")
        return InternVLClient(model_name=model_name, prompt=args.prompt)

    if args.model in ["InternVL3.5-8B", "InternVL3.5-38B", "InternVL3_5-8B", "InternVL3_5-38B"]:
        InternVL35Client = _load_attr("models.internvl3_5", "InternVL35Client")
        return InternVL35Client(
            model_name=model_name,
            prompt=args.prompt,
            max_new_tokens=getattr(args, "max_new_tokens", 256),
        )

    if args.model in ["XComposer2-4KHD"]:
        XComposerClient = _load_attr("models.XComposer", "XComposerClient")
        return XComposerClient(model_name=model_name, prompt=args.prompt)

    if args.model in ["LLaVA-NeXT-7B-Mistral", "LLaVA-NeXT-7B-Vicuna", "LLaVA-NeXT-8B", "LLaVA-NeXT-13B", "LLaVA-NeXT-34B"]:
        LLaVANeXTClient = _load_attr("models.LLaVA_NeXT", "LLaVANeXTClient")
        return LLaVANeXTClient(model_name=model_name, prompt=args.prompt)

    if args.model in ["InstructBLIP-Vicuna-7B"]:
        InstructBLIPClient = _load_attr("models.InstructBLIP", "InstructBLIPClient")
        return InstructBLIPClient(model_name=model_name, prompt=args.prompt)

    if args.model in ["LLaVA-NeXT-Interleave-7B"]:
        LLaVANextInterleaveClient = _load_attr("models.LLaVA_NeXT_Interleave", "LLaVANextInterleaveClient")
        return LLaVANextInterleaveClient(model_name=model_name, prompt=args.prompt)

    if args.model in ["Mantis-LLaMA3-SigLIP"]:
        MantisClient = _load_attr("models.Mantis", "MantisClient")
        return MantisClient(model_name=model_name, prompt=args.prompt)

    if args.model in ["Mantis-Idefics2"]:
        MantisIdefics2Client = _load_attr("models.Mantis_Idefics2", "MantisIdefics2Client")
        return MantisIdefics2Client(model_name=model_name, prompt=args.prompt)

    if args.model in ["Idefics-2-8b"]:
        IdeficsClient = _load_attr("models.idefics", "IdeficsClient")
        return IdeficsClient(model_name=model_name, prompt=args.prompt)

    if args.model in ["Qwen3-VL-8B", "Qwen3-VL-32B", "Qwen3-VL-8B-Instruct", "Qwen3-VL-32B-Instruct"]:
        Qwen3VLClient = _load_attr("models.qwen3_vl", "Qwen3VLClient")
        return Qwen3VLClient(
            model_name=model_name,
            prompt=args.prompt,
            max_new_tokens=getattr(args, "max_new_tokens", 256),
        )

    if args.model in ["deepseek-vl2-tiny", "deepseek-vl2"]:
        DeepseekVL2Client = _load_attr("models.deepseek", "DeepseekVL2Client")
        return DeepseekVL2Client(
            model_name=model_name,
            prompt=args.prompt,
            max_new_tokens=getattr(args, "max_new_tokens", 256),
        )

    if args.model in ["deepseek-vl2-small"]:
        DeepseekVL2ClientSmall = _load_attr("models.deepseek_small", "DeepseekVL2ClientSmall")
        return DeepseekVL2ClientSmall(
            model_name=model_name,
            prompt=args.prompt,
            max_new_tokens=getattr(args, "max_new_tokens", 256),
        )

    if args.model in ["GeoLLaVA-8K"]:
        GeoLLaVAClient = _load_attr("models.GeoLLaVA_8K", "GeoLLaVAClient")
        return GeoLLaVAClient(model_name=model_name, prompt=args.prompt)

    if args.model in ["GeoChat"]:
        GeoChatClient = _load_attr("models.GeoChat", "GeoChatClient")
        return GeoChatClient(model_path=model_name, prompt=args.prompt)

    if args.model in ["Random"]:
        RandomClient = _load_attr("models.random_model", "RandomClient")
        return RandomClient()

    raise ValueError(f"Model {args.model} not supported.")
