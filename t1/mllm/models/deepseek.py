import sys
import os
from pathlib import Path

import torch

_DEEPSEEK_REPO = os.environ.get("DEEPSEEK_VL2_REPO")
if _DEEPSEEK_REPO:
    repo_path = Path(_DEEPSEEK_REPO).expanduser().resolve()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

try:
    from deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
    from deepseek_vl2.utils.io import load_pil_images
except ImportError as exc:
    raise ImportError(
        "DeepSeek-VL2 runtime is not vendored in this repository. "
        "Clone https://github.com/deepseek-ai/DeepSeek-VL2 and set "
        "DEEPSEEK_VL2_REPO to that clone, or install deepseek_vl2 into the "
        "active Python environment."
    ) from exc


def _resolve_model_name(model_name: str) -> str:
    path = Path(model_name).expanduser()
    if path.exists():
        if path.is_file():
            if path.suffix != ".safetensors":
                raise ValueError(
                    f"DeepSeek-VL2 local checkpoint file must be a .safetensors file, got: {path}"
                )
            return str(path.parent)
        return str(path)
    return model_name


class DeepseekVL2Client:
    def __init__(self, model_name="deepseek-ai/deepseek-vl2-tiny", prompt=None, max_new_tokens=256):
        model_name = _resolve_model_name(model_name)
        self.max_new_tokens = max_new_tokens
        # Load processor
        self.vl_chat_processor = DeepseekVLV2Processor.from_pretrained(model_name)
        self.tokenizer = self.vl_chat_processor.tokenizer
        
        # Load model
        self.vl_gpt = DeepseekVLV2ForCausalLM.from_pretrained(model_name)
        self.vl_gpt = self.vl_gpt.to(torch.bfloat16).cuda().eval()
        
        # Initialize conversation content
        self.contents = ""
        self.image_path = None
        self.prompt = prompt
        self.clear_contents()
        
    def add_image(self, image_path):
        self.image_path = image_path
        
    def add_message(self, message):
        if self.contents == "":
            self.contents = message
        else:
            self.contents = self.contents + " " + message
        
    def clear_contents(self):
        self.image_path = None
        if self.prompt:
            self.contents = self.prompt
        else:
            self.contents = ""
    
    def change_prompt(self, new_prompt):
        self.prompt = new_prompt
        self.clear_contents()
    
    def get_response(self):
        if not self.contents:
            raise ValueError("Prompt text is not set, please use the add_message method to add it.")
            
        if not self.image_path:
            raise ValueError("Image not added, please use the add_image method to add an image.")
        
        # Build conversation format
        conversation = [
            {
                "role": "<|User|>",
                "content": f"<image>\n{self.contents}",
                "images": [self.image_path],
            },
            {"role": "<|Assistant|>", "content": ""},
        ]
        
        with torch.inference_mode():
            # Load image and prepare input
            pil_images = load_pil_images(conversation)
            prepare_inputs = self.vl_chat_processor(
                conversations=conversation,
                images=pil_images,
                force_batchify=True,
                system_prompt=""
            ).to(self.vl_gpt.device)
            
            # Run image encoder to get image embeddings
            inputs_embeds = self.vl_gpt.prepare_inputs_embeds(**prepare_inputs)
            
            # Run model to get the response in the format used by the official examples.
            outputs = self.vl_gpt.language.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=prepare_inputs.attention_mask,
                pad_token_id=self.tokenizer.eos_token_id,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True
            )
            
            # Keep special tokens so <|ref|> / <|det|> survive native grounding mode.
            answer = self.tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=False)
            answer = answer.replace("<｜end▁of▁sentence｜>", "").strip()
        
        # Extract the actual answer part from the model
        if "<|Assistant|>" in answer:
            answer = answer.split("<|Assistant|>")[-1].strip()
        
        return answer
