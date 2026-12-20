"""Text translation.

- LLM (default on Apple Silicon): a small instruction model (Qwen3-4B) run with mlx-lm. It sees the
  previous lines and is told how family and address words work in Vietnamese, Korean and Japanese,
  so "Mẹ yêu con" becomes "Mom loves you" instead of "I love you".
- NLLB-200: Meta's translation model, faster (~0.3 s vs ~0.5 s a line) but translates each
  sentence alone, so it flattens mom/son/grandma into "I"/"you". CTranslate2 int8 on the CPU, or
  PyTorch on CUDA.
"""
import importlib.util
import platform
import re
import sys
import threading
from collections import OrderedDict
from pathlib import Path

from config import LANGUAGES, Settings


def _torch_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Beam search can loop on names ("Kim Chi Chi Chi ..."); blocking repeated 3-grams stops it
# without changing normal translations.
NO_REPEAT_NGRAM = 3

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


class _Base:
    """Translates sentence by sentence with a cache.

    While someone is speaking, the in-progress text grows every pass
    ("A. B" -> "A. B. C"); only sentences not seen before are sent to the
    model, in one batch, so each update costs about one short sentence.
    """

    def __init__(self, cfg: Settings):
        self.beams = cfg.mt_beams
        self.pivot = cfg.pivot_via_english
        self._cache: OrderedDict[tuple, str] = OrderedDict()
        self._cache_lock = threading.Lock()

    def translate(self, text: str, src: str, tgt: str, beams: int | None = None, context=()) -> str:
        # NLLB translates sentences on their own; `context` is accepted for interface parity and ignored.
        if not text.strip() or src == tgt:
            return text
        beams = beams or self.beams
        sentences = split_sentences(text)
        missing = [s for s in dict.fromkeys(sentences) if self._lookup(s, src, tgt, beams) is None]
        if missing:
            if self.pivot and "en" not in (src, tgt):
                outputs = self._generate(self._generate(missing, src, "en", beams), "en", tgt, beams)
            else:
                outputs = self._generate(missing, src, tgt, beams)
            with self._cache_lock:
                for s, out in zip(missing, outputs):
                    self._cache[(s, src, tgt, beams)] = out
                while len(self._cache) > 4096:
                    self._cache.popitem(last=False)
        return " ".join(self._lookup(s, src, tgt, beams) for s in sentences)

    def _lookup(self, sentence, src, tgt, beams):
        with self._cache_lock:
            # A full-quality translation is always good enough for a fast request.
            for key in ((sentence, src, tgt, beams), (sentence, src, tgt, self.beams)):
                if key in self._cache:
                    self._cache.move_to_end(key)
                    return self._cache[key]
        return None


class Ct2NllbTranslator(_Base):
    def __init__(self, cfg: Settings):
        super().__init__(cfg)
        import ctranslate2
        from transformers import AutoTokenizer

        model_dir = Path(cfg.mt_ct2_dir or Path(__file__).parent / "models" / f"{cfg.mt_model.split('/')[-1]}-ct2-int8")
        if not (model_dir / "model.bin").exists():
            # One-time conversion from the Hugging Face checkpoint (needs torch; takes about a minute).
            from ctranslate2.converters import TransformersConverter

            TransformersConverter(cfg.mt_model).convert(str(model_dir), quantization="int8")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.mt_model)
        self.model = ctranslate2.Translator(str(model_dir), device="cpu", compute_type="int8",
                                            intra_threads=cfg.mt_threads)
        self.name = f"{cfg.mt_model} (CTranslate2 int8, cpu x{cfg.mt_threads})"

    def _generate(self, texts: list[str], src: str, tgt: str, beams: int) -> list[str]:
        self.tokenizer.src_lang = LANGUAGES[src]
        batch = [self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(t, truncation=True, max_length=512))
                 for t in texts]
        results = self.model.translate_batch(
            batch, target_prefix=[[LANGUAGES[tgt]]] * len(batch), beam_size=beams,
            max_decoding_length=max(len(b) for b in batch) * 3 + 16,
            no_repeat_ngram_size=NO_REPEAT_NGRAM,
        )
        return [
            self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(r.hypotheses[0][1:]),  # drop language token
                                  skip_special_tokens=True).strip()
            for r in results
        ]


class TorchNllbTranslator(_Base):
    def __init__(self, cfg: Settings):
        super().__init__(cfg)
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._torch = torch
        self.device = _torch_device(cfg.mt_device)
        dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.mt_model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(cfg.mt_model, dtype=dtype).to(self.device).eval()
        self.name = f"{cfg.mt_model} (PyTorch, {self.device})"

    def _generate(self, texts: list[str], src: str, tgt: str, beams: int) -> list[str]:
        self.tokenizer.src_lang = LANGUAGES[src]
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                                max_length=512).to(self.device)
        with self._torch.inference_mode():
            out = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(LANGUAGES[tgt]),
                num_beams=beams,
                max_new_tokens=inputs["input_ids"].shape[1] * 3 + 16,
                no_repeat_ngram_size=NO_REPEAT_NGRAM,
            )
        return [t.strip() for t in self.tokenizer.batch_decode(out, skip_special_tokens=True)]


# The instructions are identical for every line, so the model's work on them is cached (see
# LlmTranslator._complete); only the language pair, context and line are new each time.
_ADDRESS_GUIDE = """You translate video subtitles one line at a time.

Keep who is talking to whom. Family and address words must survive translation: never flatten them into a plain "I" / "you" when that loses the relationship.

Address words and what they mean:
- Vietnamese: mẹ/má (mom), bố/ba (dad), con (what a parent calls their child: son, daughter, sweetie; also "I" when a child talks to a parent), ông (grandpa), bà (grandma), cháu (grandchild; "I" when talking to grandparents), anh (older brother, or a boyfriend/husband: honey, babe), em (younger sibling, or a girlfriend/wife: honey, babe), chị (older sister). Decide sibling vs couple from context.
- Korean: 엄마/어머니 (mom/mother), 아빠/아버지 (dad/father), 아들 (son), 딸 (daughter), 할머니 (grandma), 할아버지 (grandpa), 오빠/형 (older brother; 오빠 can also mean boyfriend), 언니/누나 (older sister), 선배 (senior, or sunbae; never senpai), 선생님 (teacher, or doctor).
- Japanese: お母さん/ママ (mom), お父さん/パパ (dad), お兄ちゃん/兄さん (big brother), お姉ちゃん/姉さん (big sister), おばあちゃん (grandma), おじいちゃん (grandpa), 先輩 (senpai), 先生 (teacher, or doctor).

Reply with only the translation of the line, on one line, with no notes."""

_TARGET_RULES = {
    "en": "In English, when a family word is used as \"I\" or \"you\", write natural pronouns but keep the family "
          "word as how the person is called or named. Examples: \"Mẹ yêu con nhiều lắm.\" -> \"Mom loves you so "
          "much.\" / \"Con chào mẹ, con đi học đây.\" -> \"Bye, Mom. I'm off to school.\" / \"Ông ơi, cháu đi "
          "học đây.\" -> \"Grandpa, I'm off to school.\"",
    "vi": "In Vietnamese, use the pronoun pair that fits the relationship: a child talking to a parent says con and "
          "calls them mẹ/bố; a grandchild says cháu to ông/bà; siblings and couples use anh/chị and em. Never use "
          "tôi, mình, tớ or bạn between family members or partners. Examples: \"엄마, 배고파요.\" -> \"Mẹ ơi, con "
          "đói.\" / \"お母さん、ただいま。\" -> \"Mẹ ơi, con về rồi.\" / \"お兄ちゃん、待って！\" -> \"Anh ơi, "
          "đợi em với!\" (a younger sibling says em, not con)",
    "ko": "In Korean, use the address words and speech level that fit the relationship.",
    "ja": "In Japanese, use the address words and politeness that fit the relationship.",
}

_LANG_NAMES = {"en": "English", "vi": "Vietnamese", "ko": "Korean", "ja": "Japanese"}


class LlmTranslator:
    """Context-aware translation with a small local LLM (mlx-lm, Apple Silicon GPU)."""

    CONTEXT_LINES = 3

    def __init__(self, cfg: Settings):
        from mlx_lm import load, stream_generate
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

        self.model, self.tokenizer = load(cfg.llm_model)
        self._stream_generate = stream_generate
        self._make_cache = make_prompt_cache
        self._can_trim = can_trim_prompt_cache
        self._trim = trim_prompt_cache
        self._prompt_caches: dict[tuple, tuple] = {}  # (src, tgt) -> (cache, tokens in it)
        self._results: OrderedDict[tuple, str] = OrderedDict()
        self._lock = threading.Lock()  # mlx-lm generation isn't re-entrant
        self.name = f"{cfg.llm_model} (mlx-lm, context-aware)"

    def translate(self, text: str, src: str, tgt: str, beams: int | None = None, context=()) -> str:
        if not text.strip() or src == tgt:
            return text
        # Sentence by sentence, each seeing the lines before it. While someone is speaking, earlier
        # sentences of the growing line hit the cache, so each update costs about one short sentence.
        context = list(context)
        out = []
        for sentence in split_sentences(text):
            ctx = tuple(context[-self.CONTEXT_LINES:])
            key = (sentence, src, tgt, ctx)
            with self._lock:
                if key not in self._results:
                    self._results[key] = self._complete(src, tgt, ctx, sentence)
                    while len(self._results) > 4096:
                        self._results.popitem(last=False)
                out.append(self._results[key])
            context.append(sentence)
        return " ".join(out)

    def _prompt_ids(self, src, tgt, ctx, line):
        content = (f"{_ADDRESS_GUIDE}\n\nTranslate from {_LANG_NAMES[src]} to {_LANG_NAMES[tgt]}. "
                   f"{_TARGET_RULES[tgt]}\n\nEarlier lines, for context only (don't translate them):\n"
                   f"{chr(10).join(ctx) if ctx else '(none)'}\n\nLine to translate:\n{line}")
        # enable_thinking=False: Qwen3 "hybrid" models otherwise reason in <think> first (slow, and the
        # reasoning isn't the translation). Templates without the option ignore it.
        ids = self.tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                                 add_generation_prompt=True, tokenize=True, enable_thinking=False)
        return list(getattr(ids, "input_ids", ids))

    def _complete(self, src, tgt, ctx, line) -> str:
        ids = self._prompt_ids(src, tgt, ctx, line)
        cache, cached = self._prompt_caches.get((src, tgt)) or (self._make_cache(self.model), [])
        # Reuse the part of the prompt the model has already processed (the instructions).
        common = 0
        for a, b in zip(cached, ids):
            if a != b:
                break
            common += 1
        common = min(common, len(ids) - 1)  # at least one new token must be fed
        if len(cached) > common:
            if self._can_trim(cache):
                self._trim(cache, len(cached) - common)
            else:
                cache, common = self._make_cache(self.model), 0
        text, generated = "", []
        for resp in self._stream_generate(self.model, self.tokenizer, prompt=ids[common:],
                                          prompt_cache=cache, max_tokens=len(line) * 3 + 32):
            generated.append(resp.token)
            text += resp.text
            if "\n" in text:
                break
        self._prompt_caches[(src, tgt)] = (cache, (ids + generated)[: cache[0].offset])
        return text.strip().split("\n")[0].strip().strip('"')


def load_translator(cfg: Settings):
    backend = cfg.mt_backend
    if backend == "auto":
        apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
        if apple_silicon and importlib.util.find_spec("mlx_lm"):
            backend = "llm"
        else:
            # On an NVIDIA GPU, PyTorch fp16 is fast and doesn't compete with Whisper's CPU work.
            import torch

            backend = "torch" if torch.cuda.is_available() else "ct2"
    if backend == "llm":
        return LlmTranslator(cfg)
    return TorchNllbTranslator(cfg) if backend == "torch" else Ct2NllbTranslator(cfg)
