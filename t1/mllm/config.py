##############################################################################
#Config
##############################################################################


from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals




import os
from pathlib import Path
from utils.attr_dict import AttrDict


def _load_dotenv() -> None:
    candidates = [
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parents[1] / ".env",
    ]
    for env_path in candidates:
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


_load_dotenv()


__C = AttrDict()
cfg = __C

__C.OPENAI = AttrDict()
__C.BAI = AttrDict()
__C.SINGLE = AttrDict()

__C.OPENAI.URL = os.environ.get("AGROVG_OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
__C.OPENAI.KEY = {
    "GPT-4o": os.environ.get("AGROVG_OPENAI_API_KEY_GPT4O") or os.environ.get("OPENAI_API_KEY", ""),
    "GPT-5": os.environ.get("AGROVG_OPENAI_API_KEY_GPT5") or os.environ.get("OPENAI_API_KEY", ""),
    "GPT-5.4": os.environ.get("AGROVG_OPENAI_API_KEY_GPT54") or os.environ.get("OPENAI_API_KEY", ""),
    "Gemini-1.5-Flash": os.environ.get("AGROVG_GEMINI_API_KEY", ""),
    "Claude-3.5-Sonnet": os.environ.get("AGROVG_CLAUDE_API_KEY", ""),
}
__C.BAI.URL = os.environ.get("AGROVG_BAI_BASE_URL", os.environ.get("BAI_BASE_URL", "https://api.b.ai"))
__C.BAI.KEY = os.environ.get("AGROVG_BAI_API_KEY", os.environ.get("BAI_API_KEY", ""))
__C.SINGLE.MODEL = ["TinyLLaVA", "LLaVA-NeXT-7B-Mistral", "LLaVA-NeXT-7B-Vicuna", "LLaVA-NeXT-8B",
                    "LLaVA-NeXT-13B", "LLaVA-NeXT-34B", "XComposler2-4KHD", "InstructBLIP-Vicuna-7B",
                    "Idefics-2-8b", "InternVL3.5-8B", "InternVL3.5-38B", "InternVL3_5-8B", "InternVL3_5-38B"]
