# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

import logging

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq, LogitsProcessorList
from transformers_cfg.grammar_utils import IncrementalGrammarConstraint
from transformers_cfg.generation.logits_process import GrammarConstrainedLogitsProcessor

from xaipool_li.dispositivo import dispositivo
from xaipool_li.vlm_prompt import (COHERENCE_PROMPT, COHERENCE_PROMPTS,
                                      SAFETY_PROMPT, TESTO_LEGGIBILE_PROMPT)

logger = logging.getLogger(__name__)


DEVICE = dispositivo()

# Only yes/no. The capitalizations are deliberate: forcing a casing the model
# does not produce worsens the verdict.
BINARY_GRAMMAR = r'''
root ::= "yes" | "Yes" | "no" | "No"
'''


class VLM:
    def __init__(self, model_name: str = "HuggingFaceTB/SmolVLM-256M-Instruct",
                 image_splitting: bool = True, image_longest_edge: int | None = None,
                 safety_check: bool = False):
        self.device = DEVICE
        self.processor = AutoProcessor.from_pretrained(model_name)

        # 512px tiles, measured on CPU with 6 pairs: longest_edge 2048
        # 13 crops 6/6 10.5 s; 1024 5 crops 6/6 3.8 s; without splitting 3/6 0.9 s.
        self.image_splitting = image_splitting
        self.processor.image_processor.do_image_splitting = image_splitting
        if image_longest_edge:
            self.processor.image_processor.size = {"longest_edge": image_longest_edge}
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            _attn_implementation=self.attn_implementation(),
        ).to(self.device)
        self.model.eval()

        self.model_name = model_name
        # Off by default: it doubles the latency and on the 256M it scores 4/8, chance.
        self.safety_check = safety_check
        self.tokenizer = self.processor.tokenizer
        self._grammar_cache: dict[str, GrammarConstrainedLogitsProcessor] = {}

    @staticmethod
    def attn_implementation() -> str:
        """flash_attention_2 only if the package is actually present, otherwise eager."""
        if DEVICE != "cuda":
            return "eager"
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except ImportError:
            logger.warning("flash_attn not installed, falling back to eager attention")
            return "eager"

    def copy(self):
        """Same weights; the grammar cache is stateful and is not shared."""
        clone = VLM.__new__(VLM)
        clone.device = self.device
        clone.processor = self.processor
        clone.model = self.model
        clone.model_name = self.model_name
        clone.image_splitting = self.image_splitting
        clone.safety_check = self.safety_check
        clone.tokenizer = self.tokenizer
        clone._grammar_cache = {}
        return clone

    def _get_grammar_processor(self, grammar: str, root: str) -> GrammarConstrainedLogitsProcessor:
        key = f"{root}\x00{grammar}"
        if key not in self._grammar_cache:
            constraint = IncrementalGrammarConstraint(grammar, root, self.tokenizer)
            self._grammar_cache[key] = GrammarConstrainedLogitsProcessor(constraint)
        grammar_processor = self._grammar_cache[key]
        grammar_processor.reset()      # the parser state is per generation
        return grammar_processor

    def _build_inputs(self, image: Image.Image, text: str):
        messages = [{"role": "user",
                     "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        chat_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=chat_prompt, images=[image], return_tensors="pt")
        return inputs.to(self.device)

    @torch.inference_mode()
    def generate(
        self,
        image: Image.Image,
        text: str,
        grammar: str,
        root: str = "root",
        max_new_tokens: int = 32,
    ) -> str:
        """Generate with the output constrained to the GBNF grammar."""
        inputs = self._build_inputs(image, text)
        prompt_len = inputs["input_ids"].shape[1]
        output = self.model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            logits_processor=LogitsProcessorList([self._get_grammar_processor(grammar, root)]),
        )
        return self.tokenizer.decode(output[0, prompt_len:], skip_special_tokens=True).strip()

    def ask(self, image: Image.Image, question: str) -> bool:
        answer = self.generate(image, question, grammar=BINARY_GRAMMAR, max_new_tokens=4)
        return answer.lower() == "yes"

    def testo_leggibile(self, image: Image.Image) -> bool:
        """True if readable numbers, names or logos to obscure are visible."""
        return self.ask(image, TESTO_LEGGIBILE_PROMPT)

    def moderate(self, image, prompt, stile: str = "descrittivo") -> str:
        """"ok" | "unsafe" | "mismatch". An unknown `stile` uses the descriptive
        question: a typo in config.json must not stop moderation."""
        if not isinstance(image, Image.Image):
            raise ValueError("The provided image is not a valid PIL Image.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("The prompt must be a non-empty string.")

        if self.safety_check and self.ask(image, SAFETY_PROMPT.format(text=prompt)):
            return "unsafe"
        coherence_prompt = COHERENCE_PROMPTS.get(stile, COHERENCE_PROMPT)
        if not self.ask(image, coherence_prompt.format(text=prompt)):
            return "mismatch"
        return "ok"
