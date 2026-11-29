# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Catalog build, step 2: one metadata entry per candidate file. Regex and heuristics only.

Run from the project root (-I = isolated mode: the clones are untrusted data):

    uv run --no-project --python 3.12 python -I catalog-build/extract.py --src WORK/src --out WORK/out \
        [--history DIR]

Reads  OUT/candidates.jsonl (from crawl.py), the .ipynb files as JSON and the .py files as text.
Writes OUT/catalog.jsonl    one entry per file (links + metadata only, schema below)
       OUT/fts_text.jsonl   {id, text}: prose for the full-text index. build.py puts it in a
                            contentless FTS5 column: searchable, never stored in catalog.sqlite.
       OUT/export.jsonl     {id, family, markdown, code}: the first characters of each file, only
                            for export_for_enrichment.py. Stays in the work folder.
       OUT/extract_stats.json
Nothing is executed, imported or installed from a clone. No LLM, no network.

last_commit: `git log` on the clone when it has history (blobless clones keep every commit),
else on DIR/<source>.git (optional bare blobless clones, see --history), else the repo head date.

Ids: `<id_prefix>/<path without extension, slugified>`. An id follows the file path, so a rename
upstream gives a new id. build.py --previous OLD.sqlite keeps the old id working as an alias when a
file with the same code hash had it in the previous catalog.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
import time
import tomllib
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- helpers


def cell_source(c: dict) -> str:
    src = c.get("source", c.get("input", ""))
    return "".join(src) if isinstance(src, list) else (src or "")


def output_text(c: dict, limit: int = 20000) -> str:
    """Text of stream / text-plain outputs only. Images and HTML are ignored."""
    parts: list[str] = []
    n = 0
    for o in c.get("outputs") or []:
        t = o.get("text")
        if t is None:
            t = (o.get("data") or {}).get("text/plain")
        if t is None:
            continue
        t = "".join(t) if isinstance(t, list) else str(t)
        parts.append(t[: limit - n])
        n += len(parts[-1])
        if n >= limit:
            break
    return "\n".join(parts)


DEAD_IF_RE = re.compile(r"^(\s*)if\s+(False|0)\s*:")


def strip_comments_and_dead_code(code: str) -> str:
    """Drop full-line comments and the body of `if False:` blocks (unsloth uses them
    for optional push_to_hub / save examples)."""
    out: list[str] = []
    dead_indent: int | None = None
    for line in code.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if dead_indent is not None:
            if stripped and indent <= dead_indent:
                dead_indent = None
            else:
                continue
        m = DEAD_IF_RE.match(line)
        if m:
            if stripped.endswith(":"):
                dead_indent = len(m.group(1))
            continue  # one-line `if False: x` is dropped as well
        if stripped.startswith("#"):
            continue
        out.append(line)
    return "\n".join(out)


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def make_id(short: str, path: str) -> str:
    stem = re.sub(r"\.(ipynb|py)$", "", path)
    return short + "/" + "/".join(slugify(seg) for seg in stem.split("/") if slugify(seg))


# --------------------------------------------------------------------------- scripts as pseudo-notebooks

PEP723_BLOCK_RE = re.compile(r"^# /// script\s*$(?P<body>(?:\n#(?: .*)?$)*?)\n# ///\s*$", re.M)
RST_UNDERLINE = {"=": "#", "-": "##", "~": "###", "^": "###", "*": "#"}


def pep723(text: str) -> dict:
    """The PEP 723 `script` block as a dict ({} when absent or broken)."""
    m = PEP723_BLOCK_RE.search(text)
    if not m:
        return {}
    body = "\n".join(l[2:] if l.startswith("# ") else l[1:] for l in m.group("body").splitlines() if l.startswith("#"))
    try:
        return tomllib.loads(body)
    except tomllib.TOMLDecodeError:
        return {}


def rst_to_md(text: str) -> str:
    """Turn RST titles (a line underlined with === or ---) into markdown headings."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        cur = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if cur.strip() and re.fullmatch(r"([=\-~^*])\1{2,}\s*", nxt) and len(nxt.strip()) >= min(len(cur.strip()), 3):
            out.append(f"{RST_UNDERLINE[nxt.strip()[0]]} {cur.strip()}")
            i += 2
            continue
        if re.fullmatch(r"([=\-~^*])\1{2,}\s*", cur) and nxt.strip() and i + 2 < len(lines) and lines[i + 2].strip() == cur.strip():
            out.append(f"# {nxt.strip()}")  # overlined title
            i += 3
            continue
        out.append(cur)
        i += 1
    return "\n".join(out)


DOCSTRING_RE = re.compile(r"\A(?:\s*#[^\n]*\n|\s*\n)*\s*[rRuU]?(\"\"\"|''')(?P<doc>.*?)\1", re.S)


def script_cells(text: str) -> list[dict]:
    """Split a .py file into notebook-like cells so the notebook rules apply unchanged.
    Markdown = the module docstring + comment blocks of 3 or more prose lines (sphinx-gallery
    `####` / `# %%` blocks). Code = everything else."""
    cells: list[dict] = []
    m = DOCSTRING_RE.match(text)
    rest = text
    if m:
        cells.append({"cell_type": "markdown", "source": rst_to_md(m.group("doc"))})
        rest = text[m.end():]
    code: list[str] = []
    block: list[str] = []

    def flush_block() -> None:
        prose = [l for l in block if re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{2,}", l)]
        legal = re.search(r"copyright|licensed under|license, version|all rights reserved|SPDX-License", " ".join(block), re.I)
        if len(block) >= 3 and len(prose) >= 2 and not legal:
            if code:
                cells.append({"cell_type": "code", "source": "\n".join(code)})
                code.clear()
            cells.append({"cell_type": "markdown", "source": rst_to_md("\n".join(block))})
        else:
            code.extend("# " + l for l in block)
        block.clear()

    for line in rest.splitlines():
        s = line.strip()
        if line.startswith("#") and not line.startswith("#!") and not s.startswith("# ///"):
            if re.fullmatch(r"#+\s*(%%.*)?", s) or re.fullmatch(r"#\s*[#=\-]{4,}", s):
                flush_block()
                continue
            block.append(re.sub(r"^#\s?", "", line))
            continue
        if block:
            flush_block()
        code.append(line)
    if block:
        flush_block()
    if code:
        cells.append({"cell_type": "code", "source": "\n".join(code)})
    return cells


SCRIPT_PIP_RE = re.compile(r"^\s*(?:[$>]\s*)?(?:uv\s+)?(?:python3?\s+-m\s+)?pip3?\s+install\s+(.+)$")


def pick_requirements(script: Path) -> Path | None:
    """The requirements file next to a script: `requirements_<x>.txt` when <x> is a word of the
    script name (diffusers: train_dreambooth_lora_flux.py -> requirements_flux.txt), else requirements.txt."""
    words = set(re.split(r"[_\-]", script.stem.lower()))
    best: tuple[int, Path] | None = None
    for p in script.parent.glob("requirements*.txt"):
        tag = p.stem[len("requirements"):].strip("_-").lower()
        if not tag:
            score = 0
        elif set(re.split(r"[_\-]", tag)) <= words:
            score = len(tag)
        else:
            continue
        if best is None or score > best[0]:
            best = (score, p)
    return best[1] if best else None


def requirements_file(path: Path) -> list[str]:
    names: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return names
    for l in lines:
        l = l.split("#")[0].strip()
        if not l or l.startswith("-"):
            continue
        n = norm_pkg(l)
        if n and n not in names:
            names.append(n)
    return names


# --------------------------------------------------------------------------- title

MD_STRIP_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<[^>]+>")
LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
GENERIC_TITLES = {"untitled", "setup", "installation", "install", "imports", "introduction", "news", "overview"}


def clean_md_inline(s: str) -> str:
    s = MD_STRIP_RE.sub(" ", s)
    s = LINK_RE.sub(r"\1", s)
    s = re.sub(r"[*_`]+", "", s)
    s = re.sub(r"[\U0001F000-\U0001FFFF☀-➿️‍]", "", s)  # emoji
    return re.sub(r"\s+", " ", s).strip(" #:-–")


def title_from_filename(path: str) -> str:
    stem = Path(path).stem
    stem = re.sub(r"[_]+", " ", stem)
    stem = re.sub(r"(?<=[A-Za-z0-9)])-(?=[A-Za-z(])", " - ", stem)
    return re.sub(r"\s+", " ", stem).strip()


def extract_title(cells: list[dict], nb_meta: dict, path: str) -> tuple[str, str, int | None]:
    """Return (title, source, index of the cell that holds the H1)."""
    h1_any: tuple[str, int] | None = None
    for i, c in enumerate(cells):
        if c.get("cell_type") != "markdown":
            continue
        for line in cell_source(c).splitlines():
            m = re.match(r"^\s{0,3}#\s+(.+)$", line) or re.match(r"^\s*<h1[^>]*>(.+?)</h1>", line, re.I)
            if m:
                t = clean_md_inline(m.group(1))
                if len(t) >= 4 and t.lower() not in GENERIC_TITLES:
                    if h1_any is None:
                        h1_any = (t, i)
                    break
        if h1_any:
            break
    fname = title_from_filename(path)
    generic_file = bool(re.fullmatch(r"(section|chapter|unit|part|notebook|sagemaker notebook|untitled)[\s\d\w.-]{0,6}", fname.lower()))
    if h1_any and h1_any[1] < 8:
        return h1_any[0][:160], "h1", h1_any[1]
    colab_name = ((nb_meta.get("colab") or {}).get("name") or "").strip()
    colab_name = re.sub(r"\.ipynb$", "", colab_name)
    if colab_name and not colab_name.lower().startswith(("untitled", "copy of")) and len(colab_name) >= 6:
        return clean_md_inline(colab_name)[:160], "colab_name", None
    if h1_any and generic_file:
        return h1_any[0][:160], "h1_late", h1_any[1]
    if generic_file:
        parent = " ".join(Path(path).parts[-3:-1])
        return f"{title_from_filename(parent)} {fname}"[:160], "path", None
    return fname[:160], "filename", None


def extract_headings_and_prose(cells: list[dict]) -> tuple[list[str], str, str]:
    headings: list[str] = []
    prose: list[str] = []
    summary = ""
    for c in cells:
        if c.get("cell_type") != "markdown":
            continue
        src = cell_source(c)
        in_fence = False
        para: list[str] = []
        for line in src.splitlines() + [""]:
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = re.match(r"^\s{0,3}(#{1,4})\s+(.+)$", line)
            if m:
                h = clean_md_inline(m.group(2))
                if h and h.lower() not in ("news",):
                    headings.append(h[:120])
                continue
            if line.strip():
                para.append(line.strip())
                continue
            if para:
                text = clean_md_inline(" ".join(para))
                para = []
                if len(text) < 25:
                    continue
                prose.append(text)
                boiler = re.search(r"press .{0,12}run all|join discord|star us on|unsloth desktop|open in colab|"
                                   r"this notebook regroups the code sample|install the .{0,60} to run this notebook|to install unsloth|installation instructions|"
                                   r"deprecation notice|supplementary code for the|licensed under the|^copyright|"
                                   r"\bfree colab\b.{0,40}(run all|runtime)|\bclick (on )?.?runtime", text, re.I)
                desc = re.search(r"\bDescription:\s*(.{20,240})", text)
                if desc and not summary:
                    summary = desc.group(1).strip()[:240]
                if text.count("|") >= 3:  # language bars, badge rows, tables
                    boiler = True
                if not summary and len(text) >= 60 and not boiler:
                    summary = text[:240]
    return headings[:60], summary, "\n".join(prose)


# --------------------------------------------------------------------------- tasks / frameworks

# (task, regex on code, regex on title + path + headings + summary)
TASK_RULES: list[tuple[str, str | None, str | None]] = [
    ("fine-tuning", r"trainer\.train\(|\.fit\(|loss\.backward\(|SFTTrainer|GRPOTrainer|Seq2SeqTrainer|\bTrainer\(|accelerator\.backward|"
                    r"SentenceTransformerTrainer|trainer\.fit\(|\.train_step\(|optimizer\.step\(|!\s*accelerate launch|!\s*yolo\b[^\n]*(?:\s|mode=)train(?=\s|$)",
     r"fine[- _]?tun|finetun|\btraining\b|\btrain\b|dreambooth|textual inversion"),
    ("lora", r"LoraConfig|get_peft_model|lora_alpha|load_lora_weights|\bpeft\b|LoRA", r"\bq?lora\b|\bpeft\b|adapters?\b"),
    ("quantization", r"save_pretrained_gguf|quantize_dynamic|ORTQuantizer|INCQuantizer|QuantoConfig|GPTQConfig|AwqConfig",
     r"quanti[sz]|\bgguf\b|\bqat\b|\bgptq\b|\bawq\b|4[- ]?bit|8[- ]?bit|bitsandbytes"),
    ("text-classification", r"ForSequenceClassification|[\"']text-classification[\"']|[\"']sentiment-analysis[\"']|SetFitModel",
     r"text[- _]classification|sentiment|sequence classification|\bglue\b|bert[ _]classification"),
    ("token-classification", r"ForTokenClassification|[\"']token-classification[\"']|[\"']ner[\"']",
     r"token[- _]classification|named[- ]entity|\bNER\b|\bpos tagging"),
    ("question-answering", r"ForQuestionAnswering|[\"']question-answering[\"']", r"question[- _]answering|\bsquad\b"),
    ("document-question-answering", r"ForDocumentQuestionAnswering|[\"']document-question-answering[\"']|docvqa",
     r"docvqa|document (visual )?question[- _]answering|document[- _]question|document vqa"),
    ("document-ai", r"LayoutLM|Donut|Udop|LiLT|Lilt|MarkupLM|Nougat|TrOCR|Pix2Struct|TableTransformer|funsd|cord-v2|rvl[-_]cdip",
     r"layoutlm|layoutxlm|donut|udop|\blilt\b|markuplm|nougat|trocr|pix2struct|\bfunsd\b|\bcord\b|rvl[-_ ]cdip|document (ai|understanding|parsing|image)|"
     r"table (detection|transformer)|\bocr\b|invoice|receipt"),
    ("ocr", r"TrOCR|Nougat|GotOcr|[\"']ocr[\"']", r"\bocr\b|handwrit|trocr|text recognition"),
    ("summarization", r"[\"']summarization[\"']", r"summari[sz]ation|summari[sz]e"),
    ("translation", r"[\"']translation(_\w+)?[\"']|MarianMT", r"\btranslation\b|\btranslate\b"),
    ("language-modeling", r"DataCollatorForLanguageModeling|ForMaskedLM", r"language[- _]model(l)?ing|\bcausal lm\b|\bmasked lm\b|\bclm\b|\bmlm\b|from scratch"),
    ("text-generation", r"AutoModelForCausalLM|FastLanguageModel|[\"']text-generation[\"']|apply_chat_template|SFTTrainer|TextStreamer|FastModel\b",
     r"text[- _]generation|\bllm\b|\bchat\b|conversational|instruct|alpaca|text completion"),
    ("speech-recognition", r"ForCTC|WhisperFor|[\"']automatic-speech-recognition[\"']|Wav2Vec2Processor|SpeechSeq2Seq",
     r"speech[- _]recognition|\basr\b|whisper|speech[- ]to[- ]text|wav2vec"),
    ("text-to-speech", r"[\"']text-to-speech[\"']|[\"']text-to-audio[\"']|SpeechT5ForTextToSpeech|BarkModel|VitsModel|\bsnac\b|CsmFor",
     r"text[- _]to[- _]speech|\btts\b|voice clon|speech synthesis|speecht5"),
    ("audio", r"torchaudio|librosa|soundfile|Audio\(", r"\baudio\b|\bspeech\b|\bvoice\b"),
    ("audio-classification", r"ForAudioClassification|[\"']audio-classification[\"']|ASTFor", r"audio[- _]classification|audio spectrogram|keyword spotting"),
    ("image-classification", r"ForImageClassification|[\"']image-classification[\"']", r"image[- _]classification"),
    ("object-detection", r"ForObjectDetection|[\"'](zero-shot-)?object-detection[\"']|\bYOLO\(|ultralytics|GroundingDino",
     r"object[- _]detection|\byolo|\bdetr\b|rt[- ]?detr|owl[- ]?vi?t|grounding dino|bounding box"),
    ("image-segmentation", r"ForSemanticSegmentation|ForUniversalSegmentation|ForInstanceSegmentation|SamModel|[\"']image-segmentation[\"']|[\"']mask-generation[\"']",
     r"segmentation|segformer|mask2former|maskformer|oneformer|\bsam\b|segment anything|\bmatting\b"),
    ("depth-estimation", r"ForDepthEstimation|[\"']depth-estimation[\"']", r"depth[- _]estimation|depth anything|\bdpt\b|\bglpn\b|zoedepth"),
    ("keypoint-detection", r"VitPose|SuperPoint|ForKeypointDetection", r"keypoint|pose estimation"),
    ("image-captioning", r"[\"']image-to-text[\"']|BlipForConditionalGeneration|GitForCausalLM", r"caption"),
    ("visual-question-answering", r"[\"']visual-question-answering[\"']|ViltForQuestionAnswering", r"\bvqa\b|visual question"),
    ("vision-language", r"FastVisionModel|Llava\w*For|PaliGemma|Idefics|Blip2|InstructBlip|Qwen2VL|[\"']image-text-to-text[\"']|"
                        r"AutoModelForImageTextToText|Kosmos2|AutoModelForVision2Seq|SmolVLM",
     r"vision[- _]language|\bvlm\b|multi[- ]?modal|image[- _]text[- _]to[- _]text|llava|paligemma|idefics|blip|pixtral|kosmos|\bVL\b"),
    ("video", r"VideoMAE|[\"']video-classification[\"']|XCLIP|VideoLlava|Timesformer", r"\bvideo"),
    ("text-to-image", r"StableDiffusion\w*Pipeline|DiffusionPipeline|[\"']text-to-image[\"']|FluxPipeline|UNet2D\w+|DDPMScheduler|AutoPipelineForText2Image",
     r"stable[- _]diffusion|text[- _]to[- _]image|\bdiffusion\b|\bsdxl\b|\bflux\b|\bdiffusers\b"),
    ("dreambooth", r"DreamBoothDataset|train_dreambooth|instance_prompt", r"dream[- ]?booth"),
    ("textual-inversion", r"textual_inversion|TextualInversion", r"textual[- _]inversion"),
    ("controlnet", r"ControlNet", r"control[- ]?net"),
    ("inpainting", r"Inpaint", r"inpaint"),
    ("embeddings", r"SentenceTransformer|sentence_transformers|[\"']sentence-similarity[\"']|[\"']feature-extraction[\"']|SetFit|MultipleNegativesRankingLoss",
     r"embedding|sentence[- _]similarity|sentence[- _]transformers|semantic search|setfit|\bbge\b|minilm|contrastive"),
    ("rag", r"\bfaiss\b|chromadb|VectorStore|RetrievalQA|\bRAFT\b", r"retrieval[- ]augmented|\brag\b|\braft\b"),
    ("agents", r"smolagents|CodeAgent|ToolCallingAgent|langchain\.agents|\bReactCodeAgent\b", r"\bagents?\b|\bagentic\b"),
    ("tool-calling", r"tool_calls|\btools\s*=\s*\[", r"tool[- _]?(call|use)|function[- _]?call"),
    ("reinforcement-learning", r"GRPOTrainer|GRPOConfig|PPOTrainer|\bgymnasium\b|\bimport gym\b", r"\bgrpo\b|\bppo\b|reinforcement[- _]learning|\bRL\b"),
    ("preference-optimization", r"DPOTrainer|ORPOTrainer", r"\bdpo\b|\borpo\b"),
    ("reasoning", None, r"reasoning|thinking|chain[- ]of[- ]thought|\bcot\b"),
    ("tokenizer-training", r"train_new_from_iterator|train_from_iterator|trainers\.(Bpe|WordPiece|Unigram|WordLevel)Trainer|ByteLevelBPETokenizer|tokenizer\.train\(",
     r"train(ing)? (a |your )?(new |own )?tokenizer|tokenizer[- _]training|build(ing)? a (new )?tokenizer|new tokenizer"),
    ("time-series", r"TimeSeriesTransformer|PatchTST|PatchTSMixer|Informer(Config|For)|Autoformer|TimesFm|gluonts", r"time[- _]series|forecast"),
    ("synthetic-data", r"synthetic[-_]data|SyntheticDataKit", r"synthetic[- _]data"),
    ("distillation", r"[Dd]istill(ation)?(Trainer|Loss)", r"distillation"),
    ("continued-pretraining", None, r"\bcpt\b|continued pre[- ]?training|text completion"),
    ("zero-shot", r"[\"']zero-shot-[\w-]+[\"']", r"zero[- ]shot"),
    ("deployment", r"\.deploy\(|HuggingFaceModel\(|create_inference_endpoint", r"\bdeploy|inference endpoints?|\bollama\b|phone|executorch|lm ?studio"),
    ("protein", r"\bEsm\w+|nucleotide", r"protein|nucleotide|\bdna\b"),
    ("robotics", r"\blerobot\b", r"robot"),
]
TASK_RULES_C = [(t, re.compile(c) if c else None, re.compile(x, re.I) if x else None) for t, c, x in TASK_RULES]

TRAIN_CODE_RE = TASK_RULES_C[0][1]
FIT_FRAMEWORKS = {"keras", "tensorflow", "lightning"}
ULTRALYTICS_TRAIN_RE = re.compile(r"\.train\(\s*(?:data|model|epochs)\s*=")


def trains_from_code(code: str, frameworks: list[str]) -> bool:
    """A training call in the code. `.fit(` alone counts only with a deep-learning framework
    (keras, lightning): scikit-learn's KMeans().fit() is not training a model on a GPU."""
    for m in TRAIN_CODE_RE.finditer(code):
        if m.group(0) != ".fit(" or FIT_FRAMEWORKS & set(frameworks):
            return True
    return bool(ULTRALYTICS_TRAIN_RE.search(code) and ("ultralytics" in frameworks or "YOLO(" in code))
INFER_CODE_RE = re.compile(r"\bpipeline\(|\.generate\(|from_pretrained\(|torch\.no_grad|\.predict\(")

FRAMEWORK_MAP = {
    "torch": "pytorch", "tensorflow": "tensorflow", "tf_keras": "keras", "keras": "keras", "jax": "jax", "flax": "jax",
    "transformers": "transformers", "diffusers": "diffusers", "datasets": "datasets", "peft": "peft", "trl": "trl",
    "unsloth": "unsloth", "accelerate": "accelerate", "bitsandbytes": "bitsandbytes", "sentence_transformers": "sentence-transformers",
    "setfit": "setfit", "ultralytics": "ultralytics", "timm": "timm", "pytorch_lightning": "lightning", "lightning": "lightning",
    "optimum": "optimum", "onnxruntime": "onnxruntime", "sagemaker": "sagemaker", "smolagents": "smolagents", "langchain": "langchain",
    "llama_index": "llama-index", "evaluate": "evaluate", "tokenizers": "tokenizers", "torchvision": "torchvision", "torchaudio": "torchaudio",
    "gradio": "gradio", "wandb": "wandb", "vllm": "vllm", "openai": "openai", "huggingface_hub": "huggingface-hub", "safetensors": "safetensors",
    "lerobot": "lerobot", "detectron2": "detectron2", "albumentations": "albumentations", "kornia": "kornia", "sklearn": "scikit-learn",
    "xformers": "xformers", "librosa": "librosa", "supervision": "supervision", "llama_cpp": "llama-cpp", "mlx": "mlx", "open_clip": "open-clip",
    "pytorchvideo": "pytorchvideo", "torchmetrics": "torchmetrics", "anthropic": "anthropic", "litellm": "litellm",
}
IMPORT_RE = re.compile(r"^\s*(?:from\s+([A-Za-z_]\w*)[\w.]*\s+import|import\s+([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*))", re.M)
CORE_DL = {"pytorch", "tensorflow", "keras", "jax", "transformers", "diffusers", "unsloth", "ultralytics", "sentence-transformers",
           "setfit", "timm", "lightning", "peft", "trl", "lerobot", "optimum", "accelerate"}


def extract_frameworks(code: str, deps: list[str]) -> list[str]:
    found: list[str] = []
    for m in IMPORT_RE.finditer(code):
        names = [m.group(1)] if m.group(1) else [n.strip().split(".")[0] for n in m.group(2).split(",")]
        for n in names:
            fw = FRAMEWORK_MAP.get(n)
            if fw and fw not in found:
                found.append(fw)
    known = set(FRAMEWORK_MAP.values())
    for d in deps:  # CLI-only usage, e.g. `!pip install ultralytics` then `!yolo train`
        if d in known and d not in found and d in CORE_DL:
            found.append(d)
    return found


# --------------------------------------------------------------------------- models / datasets

ID_OK_RE = re.compile(r"^[A-Za-z0-9][\w.\-]{0,60}(/[\w.\-]{1,80})?$")
NOSLASH_OK_RE = re.compile(r"^(bert|roberta|distil|gpt2|t5-|xlm|albert|bart|electra|camembert|xlnet|openai-gpt|google|facebook|microsoft|"
                           r"yolo|whisper|clip|vit|flan|mt5|byt5|sshleifer|deberta|longformer|marian|pegasus|layoutlm|wav2vec)", re.I)
PLACEHOLDER_RE = re.compile(r"your|user[-_]?name|my[-_]|path/to|/path|lora_model|outputs?$|^model$|^\.|example/|<|\{|"
                            r"finetuned(?!-(?:sst-2|squad|conll03|mrpc|emotion))|fine-tuned-|"
                            r"^(float|merged|gguf|checkpoint)", re.I)
MODEL_PATTERNS = [
    re.compile(r"from_pretrained\(\s*(?:pretrained_model_name_or_path\s*=\s*|model_name\s*=\s*)?[\"']([^\"'\n]+)[\"']"),
    re.compile(r"\b(?:model_name|model_id|model_name_or_path|pretrained_model_name_or_path|checkpoint|model_checkpoint|model_ckpt|"
               r"base_model|base_model_id|MODEL_NAME|MODEL_ID|MODEL|model_path|ckpt|repo|pretrained_model)\s*=\s*[\"']([^\"'\n]+)[\"']"),
    re.compile(r"pipeline\([^)]{0,200}?model\s*=\s*[\"']([^\"'\n]+)[\"']", re.S),
    re.compile(r"(?:SentenceTransformer|YOLO|CrossEncoder|InferenceClientModel|HfApiModel)\(\s*(?:model_id\s*=\s*)?[\"']([^\"'\n]+)[\"']"),
    # scripts: argparse / dataclass defaults of model arguments
    re.compile(r"[\"']--(?:pretrained_)?model[\w-]*[\"'][^)]{0,300}?default\s*=\s*[\"']([^\"'\n]+)[\"']", re.S),
    re.compile(r"\b(?:model_name_or_path|pretrained_model_name_or_path|model_name|model_id)\s*:\s*\w+[^=\n]{0,40}=\s*(?:field\([^)]{0,80}?default\s*=\s*)?[\"']([^\"'\n]+)[\"']"),
]
DATASET_PATTERNS = [
    re.compile(r"load_dataset\(\s*(?:path\s*=\s*)?[\"']([^\"'\n]+)[\"']"),
    re.compile(r"\b(?:dataset_name|dataset_id|DATASET_NAME|DATASET_ID|dataset_repo)\s*=\s*[\"']([^\"'\n]+/[^\"'\n]+)[\"']"),
]
LOCAL_LOADERS = {"json", "csv", "text", "parquet", "imagefolder", "audiofolder", "arrow", "pandas", "webdataset", "videofolder"}


def valid_hub_id(s: str, allow_noslash: bool) -> bool:
    if not ID_OK_RE.match(s) or PLACEHOLDER_RE.search(s):
        return False
    if s.endswith((".json", ".csv", ".txt", ".py", ".jsonl", ".parquet", ".zip", ".png", ".jpg", ".wav")):
        return False
    if "/" not in s:
        return allow_noslash
    return True


def extract_models(code: str) -> list[str]:
    hits: list[tuple[int, str]] = []
    for pat in MODEL_PATTERNS:
        for m in pat.finditer(code):
            s = m.group(1).strip()
            if valid_hub_id(s, bool(NOSLASH_OK_RE.match(s))):
                hits.append((m.start(), s))
    out: list[str] = []
    for _, s in sorted(hits):
        if s not in out:
            out.append(s)
    return out[:8]


def extract_datasets(code: str) -> tuple[list[str], bool]:
    hits: list[tuple[int, str]] = []
    local = False
    for pat in DATASET_PATTERNS:
        for m in pat.finditer(code):
            s = m.group(1).strip()
            if s.lower() in LOCAL_LOADERS:
                local = True
            elif valid_hub_id(s, True):
                hits.append((m.start(), s))
    out: list[str] = []
    for _, s in sorted(hits):
        if s not in out:
            out.append(s)
    return out[:8], local


# --------------------------------------------------------------------------- pip dependencies

PIP_LINE_RE = re.compile(r"^\s*[!%]\s*(?:uv\s+)?(?:python3?\s+-m\s+)?pip3?\s+install\s+(.+)$")
PIP_FLAGS_WITH_ARG = {"-r", "--requirement", "-i", "--index-url", "--extra-index-url", "-f", "--find-links", "-c", "--constraint",
                      "-t", "--target", "--prefix", "--root", "--python", "--torch-backend"}


def norm_pkg(tok: str) -> str | None:
    tok = tok.strip().strip("\"'")
    if not tok or tok.startswith(("$", "{", "(", ".")):
        return None
    m = re.match(r"^(?:[\w.\-]+\s*@\s*)?git\+https?://[^/]+/[^/]+/([^/@#.]+)", tok)
    if m:
        return m.group(1).lower().replace("_", "-") + "@git"
    if tok.startswith(("http://", "https://")):
        base = tok.rstrip("/").rsplit("/", 1)[-1]
        return re.split(r"[-_]\d", base)[0].lower().replace("_", "-") or None
    name = re.split(r"[<>=!~\[; @]", tok, maxsplit=1)[0]
    if not re.fullmatch(r"[A-Za-z0-9][\w.\-]*", name):
        return None
    return name.lower().replace("_", "-")


def extract_dependencies(code_with_comments: str) -> tuple[list[str], list[str]]:
    names: list[str] = []
    specs: list[str] = []
    text = re.sub(r"\\\n", " ", code_with_comments)
    for line in text.splitlines():
        m = PIP_LINE_RE.match(line)
        if not m:
            continue
        rest = m.group(1)
        try:
            toks = shlex.split(rest, comments=True, posix=True)
        except ValueError:
            toks = rest.split("#")[0].split()
        skip_next = False
        for tok in toks:
            if skip_next:
                skip_next = False
                continue
            if tok in ("&&", ";", "|", ">", "2>&1", "||"):
                break
            if tok.startswith("-"):
                if tok in PIP_FLAGS_WITH_ARG:
                    skip_next = True
                    if tok in ("-r", "--requirement"):
                        if "requirements-file" not in names:
                            names.append("requirements-file")
                continue
            name = norm_pkg(tok)
            if name and name not in names:
                names.append(name)
                if re.search(r"[<>=!~@]|git\+", tok):
                    specs.append(tok)
    return names[:40], specs[:40]


# --------------------------------------------------------------------------- GPU hints / VRAM

GPU_MEM = {"T4": 16, "L4": 24, "A100": 40, "A100-80GB": 80, "V100": 16, "P100": 16, "K80": 12, "H100": 80, "A10G": 24, "RTX 3090": 24, "RTX 4090": 24}
GPU_NAME_RE = re.compile(r"\b(T4|L4|A100|V100|P100|K80|H100|A10G|RTX ?[34]090)\b")
CODE_HINTS = [
    ("load_in_4bit", r"load_in_4bit\s*=\s*True|load_in_4bit=True|[\"']load_in_4bit[\"']\s*:\s*True|bnb-4bit|-4bit\b"),
    ("load_in_8bit", r"load_in_8bit\s*=\s*True"),
    ("bitsandbytes", r"bitsandbytes|BitsAndBytesConfig"),
    ("fp16", r"fp16\s*=\s*True|torch\.float16|\.half\(\)|mixed_precision\s*=\s*[\"']fp16|torch_dtype\s*=\s*[\"']?(torch\.)?float16"),
    ("bf16", r"bf16\s*=\s*True|torch\.bfloat16"),
    ("gradient_checkpointing", r"gradient_checkpointing"),
    ("cuda", r"[\"']cuda(:\d)?[\"']|\.cuda\(\)|torch\.cuda\.|device_map\s*="),
    ("device_map", r"device_map\s*="),
    ("cpu_offload", r"enable_(model|sequential)_cpu_offload|enable_attention_slicing"),
    ("xformers", r"xformers"),
    ("multi_gpu", r"notebook_launcher|accelerate launch|DataParallel|DistributedDataParallel|num_processes\s*=\s*[2-9]"),
    ("tpu", r"TPUStrategy|xla_spawn|TPUClusterResolver"),
    ("flash_attention", r"flash[_-]attn|attn_implementation\s*=\s*[\"']flash"),
]
CODE_HINTS_C = [(n, re.compile(p)) for n, p in CODE_HINTS]
PEAK_RE = re.compile(r"Peak reserved memory = ([0-9.]+) GB")
OUT_GPU_RE = re.compile(r"GPU = ([^.\n]{3,40})\. Max memory = ([0-9.]+) GB")
SMI_RE = re.compile(r"(Tesla [TVPK]\d+|A100[-\w]*|NVIDIA [AL]\d+\w*|RTX \w+).{0,400}?(\d{4,6})MiB\s*\|", re.S)
STATED_GB_RE = re.compile(r"(?:at least |about |around |~|>=? ?|requires? |needs? |with |under |less than |only )(\d{1,3})\s?GB(?: of)?\s+"
                          r"(?:of\s+)?(?:GPU[- ])?(?:V?RAM|GPU memory|GPU RAM|video memory|VRAM)", re.I)
PARAM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:[._]\d{1,2})?)\s?([BM])\b(?![a-zA-Z])")


def param_count_b(*texts: str) -> float | None:
    """Parameter count in billions from a model id or title, e.g. '(8B)', '270M', 'gemma-3-4b-it'."""
    for t in texts:
        if not t:
            continue
        m = re.search(r"(?<![\w.])(\d{1,3}(?:[._]\d{1,2})?)\s?([bBmM])(?![a-zA-Z0-9])", t)
        if m:
            v = float(m.group(1).replace("_", "."))
            if m.group(2).lower() == "m":
                v = v / 1000.0
                if v < 0.02:
                    continue
            if 0.02 <= v <= 500:
                return v
    return None


def estimate_vram(*, peak: float | None, out_gpu: str | None, colab_gpu: str | None, fname: str, md: str, title: str,
                  models: list[str], hints: list[str], trains: bool, api_only: bool, has_dl: bool) -> tuple[float | None, str, str]:
    """Return (min_vram_gb, vram_source, basis). Priority = most direct evidence first."""
    if peak is not None and peak > 0.2:
        return float(math.ceil(peak)), "observed", "peak_reserved_in_output"
    m = STATED_GB_RE.search(md)
    if m and 2 <= int(m.group(1)) <= 96:
        return float(m.group(1)), "inferred", "stated_gb_in_text"
    for label, text in (("gpu_in_output", out_gpu or ""), ("colab_gpuType", colab_gpu or ""), ("gpu_in_filename", fname)):
        g = GPU_NAME_RE.search(text)
        if g:
            name = g.group(1)
            mem = 80 if (name == "A100" and re.search(r"80\s?GB", text)) else GPU_MEM.get(name.replace(" ", " "), GPU_MEM.get(name[:3] + " " + name[-4:], 24))
            return float(mem), "inferred", f"{label}:{name}"
    if re.search(r"free (tesla |google )?(t4|colab)|free[- ]tier (google )?colab|colab'?s free", md, re.I):
        return 16.0, "inferred", "text_free_colab_t4"
    p = param_count_b(*(models[:1] + [title, fname]))
    if p is not None and has_dl:
        if "load_in_4bit" in hints:
            est = 0.75 * p + (3.0 if trains else 1.5)
        elif "load_in_8bit" in hints:
            est = 1.3 * p + (3.0 if trains else 1.5)
        elif "fp16" in hints or "bf16" in hints:
            est = 2.0 * p * (1.6 if trains else 1.15) + 1.0
        else:
            est = 4.0 * p * (1.6 if trains else 1.15) + 1.0
        return float(math.ceil(est)), "inferred", f"param_count:{p:g}B"
    if api_only or not has_dl:
        return 0.0, "inferred", "no_gpu_code"
    return None, "unknown", ""


# --------------------------------------------------------------------------- portability / secrets

SECRET_NAME_RE = re.compile(r"\b(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_TOKEN|HUGGINGFACEHUB_API_TOKEN|HF_API_TOKEN|WANDB_API_KEY|"
                            r"KAGGLE_KEY|KAGGLE_USERNAME|AWS_ACCESS_KEY_ID|AWS_SECRET_ACCESS_KEY|NGROK_AUTH_?TOKEN|REPLICATE_API_TOKEN|"
                            r"[A-Z][A-Z0-9]{1,20}(?:_[A-Z0-9]+)*_API_KEY)\b")
API_CLIENT_RE = re.compile(r"\bimport openai\b|from openai\b|OpenAI\(|\banthropic\b|InferenceClient\(|InferenceClientModel\(|HfApiModel\(|"
                           r"litellm|LiteLLMModel|google\.generativeai|from google import genai|genai\.Client\(|\bcohere\b|ChatOpenAI|api-inference\.huggingface\.co|inference_api|"
                           r"\bmistralai\b|\bMistral\(|MistralClient|ChatMistralAI|\bimport groq\b|from groq\b|\bTogether\(|from together\b|\bfireworks\.client\b|ChatAnthropic|ChatGoogleGenerativeAI")
LOCAL_COMPUTE_RE = re.compile(r"[\"']cuda|\.cuda\(\)|torch\.cuda|device_map|from_pretrained\(|\.fit\(|trainer\.train\(|TransformersModel\(|pipeline\(")
PLATFORM_RE = re.compile(r"\bimport sagemaker\b|from sagemaker\b|sagemaker\.|azureml|google\.cloud\.aiplatform|vertexai")

PENALTIES = {
    "drive_mount": 0.35, "files_upload": 0.35, "colab_userdata": 0.15, "colab_import": 0.15, "colab_import_guarded": 0.05,
    "notebook_login": 0.15, "input_prompt": 0.30, "wandb_login": 0.10, "ipywidgets": 0.10, "gradio_launch": 0.10,
    "content_paths": 0.10, "platform_lock_in": 0.60, "api_key_required": 0.20, "api_only_no_gpu": 0.30, "tpu": 0.30,
    "local_data_files": 0.10,
}
HARD_BLOCKERS = {"drive_mount", "files_upload", "colab_userdata", "notebook_login", "input_prompt", "wandb_login",
                 "platform_lock_in", "api_key_required"}


def portability(code: str, has_dl: bool, local_loader: bool) -> tuple[float, list[str], list[str], dict]:
    reasons: list[str] = []
    colab_lines = [l for l in code.splitlines() if "google.colab" in l or re.search(r"\bfrom google import colab\b", l)]
    drive = bool(re.search(r"drive\.mount\(", code))
    upload = bool(re.search(r"files\.upload\(", code))
    userdata = bool(re.search(r"userdata\.get\(", code))
    if drive:
        reasons.append("drive_mount")
    if upload:
        reasons.append("files_upload")
    if userdata:
        reasons.append("colab_userdata")
    if colab_lines and not (drive or upload or userdata):
        guarded = all(l[:1] in (" ", "\t") for l in colab_lines)
        reasons.append("colab_import_guarded" if guarded else "colab_import")
    if re.search(r"notebook_login\(|interpreter_login\(|(?<![\w.])login\(\s*\)|huggingface-cli login\s*$|hf auth login\s*$", code, re.M):
        reasons.append("notebook_login")
    if re.search(r"\bgetpass\(|getpass\.getpass\(|(?<![\w.])input\(", code):
        reasons.append("input_prompt")
    if re.search(r"wandb\.login\(\s*\)|!\s*wandb login", code):
        reasons.append("wandb_login")
    if re.search(r"\bimport ipywidgets\b|from ipywidgets\b|\bwidgets\.\w+\(|(?<![\w.])interact\(", code):
        reasons.append("ipywidgets")
    if re.search(r"\.launch\(", code) and re.search(r"\bgradio\b|\bgr\.", code):
        reasons.append("gradio_launch")
    if re.search(r"[\"']/content/(?!drive)", code):
        reasons.append("content_paths")
    if PLATFORM_RE.search(code):
        reasons.append("platform_lock_in")
    if re.search(r"TPUStrategy|xla_spawn|TPUClusterResolver", code):
        reasons.append("tpu")
    api_client = bool(API_CLIENT_RE.search(code))
    local_compute = bool(LOCAL_COMPUTE_RE.search(code))
    api_only = api_client and not local_compute
    secrets: list[str] = []
    for m in SECRET_NAME_RE.finditer(code):
        if m.group(1) not in secrets:
            secrets.append(m.group(1))
    for m in re.finditer(r"userdata\.get\(\s*[\"']([\w-]+)[\"']", code):
        if m.group(1) not in secrets:
            secrets.append(m.group(1))
    hf_implied = bool(re.search(r"notebook_login\(|push_to_hub\w*\(|push_to_hub\s*=\s*True|token\s*=\s*[\"']hf_|use_auth_token\s*=\s*True|HfApi\(\)\.(upload|create)", code))
    if hf_implied and not any(s.startswith(("HF_", "HUGGING")) for s in secrets):
        secrets.append("HF_TOKEN")
    if re.search(r"wandb\.init\(|report_to\s*=\s*[\[(]?\s*[\"']wandb|wandb\.login|WandbLogger\(|WandbCallback", code) and "WANDB_API_KEY" not in secrets:
        secrets.append("WANDB_API_KEY")
    if "platform_lock_in" in reasons and re.search(r"sagemaker", code) and "AWS_ACCESS_KEY_ID" not in secrets:
        secrets.append("AWS_CREDENTIALS")
    if re.search(r"kaggle\.json|kaggle (datasets|competitions) download", code) and "KAGGLE_KEY" not in secrets:
        secrets.append("KAGGLE_KEY")
    third_party_key = [s for s in secrets if s.endswith("_API_KEY") and s != "WANDB_API_KEY"]
    if third_party_key:
        reasons.append("api_key_required")
    if api_only:
        reasons.append("api_only_no_gpu")
    if local_loader:
        reasons.append("local_data_files")
    score = 1.0
    for r in reasons:
        score -= PENALTIES[r]
    score = round(max(0.0, min(1.0, score)), 2)
    flags = {
        "uses_google_colab": bool(colab_lines), "drive_mount": drive, "files_upload": upload, "colab_userdata": userdata,
        "interactive_prompt": any(r in reasons for r in ("notebook_login", "input_prompt", "wandb_login")),
        "colab_forms": len(re.findall(r"#\s?@param", code)),
        "api_only": api_only,
        "headless_ok": not any(r in HARD_BLOCKERS for r in reasons),
    }
    return score, reasons, secrets, flags


# --------------------------------------------------------------------------- colab badge

COLAB_URL_RE = re.compile(r"https?://colab\.research\.google\.com/(?:github|drive|gist)/[^\s\"'<>)\]\\]+")


def colab_badge(cells: list[dict], path: str) -> tuple[str | None, str]:
    """Return (colab_url, badge) where badge is self | other | none.
    `other` = the notebook has Colab links, but none points to this file (forks, link lists)."""
    fname = Path(path).name
    urls: list[str] = []
    for c in cells:
        if c.get("cell_type") == "markdown":
            urls += COLAB_URL_RE.findall(cell_source(c))
    if not urls:
        return None, "none"
    for u in urls:
        decoded = urllib.parse.unquote(u).split("#")[0].split("?")[0]
        if decoded.endswith(fname) or decoded.endswith(fname.replace(" ", "_")):
            return u, "self"
    return None, "other"


# --------------------------------------------------------------------------- family (near-duplicate) grouping

STR_RE = re.compile(r"(\"\"\".*?\"\"\"|'''.*?'''|\"[^\"\n]*\"|'[^'\n]*')", re.S)
NUM_RE = re.compile(r"\b\d+(\.\d+)?\b")


def code_shingles(code: str) -> frozenset[int]:
    code = STR_RE.sub("S", code)
    out = set()
    for line in code.splitlines():
        line = line.split("#")[0]
        line = NUM_RE.sub("N", re.sub(r"\s+", "", line))
        if len(line) >= 12 and not line.startswith(("import", "from", "!pip", "%pip")):
            out.add(int.from_bytes(hashlib.blake2b(line.encode(), digest_size=6).digest(), "big"))
    return frozenset(out)


def assign_families(entries: list[dict], shingles: dict[str, frozenset[int]], threshold: float = 0.7) -> None:
    """Union-find on Jaccard >= threshold of normalised code lines (strings and numbers
    masked, so a model-id swap does not change the fingerprint). Same repo only."""
    parent = {e["id"]: e["id"] for e in entries}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_repo: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        by_repo[e["source_repo"]].append(e)
    for group in by_repo.values():
        for i, a in enumerate(group):
            sa = shingles[a["id"]]
            if len(sa) < 8:
                continue
            for b in group[i + 1:]:
                sb = shingles[b["id"]]
                if len(sb) < 8 or not (0.6 <= len(sa) / len(sb) <= 1 / 0.6):
                    continue
                inter = len(sa & sb)
                if inter / (len(sa) + len(sb) - inter) >= threshold:
                    ra, rb = find(a["id"]), find(b["id"])
                    if ra != rb:
                        parent[rb] = ra
    members: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        members[find(e["id"])].append(e)
    for group in members.values():
        rep = sorted(group, key=lambda e: (-e["portability"], len(e["id"]), e["id"]))[0]
        for e in group:
            e["family"] = rep["id"]
            e["family_size"] = len(group)


# --------------------------------------------------------------------------- per-file history


def last_commit_map(repo: Path) -> dict[str, str]:
    """path -> ISO date of the last commit that touched it. One `git log` pass over trees only,
    so it works on blobless clones without downloading file contents."""
    out: dict[str, str] = {}
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "-c", "core.quotepath=off", "log", "--format=@@%cI", "--name-only", "--no-renames", "HEAD"],
            capture_output=True, text=True, timeout=600, check=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"history unavailable for {repo}: {exc}", file=sys.stderr)
        return out
    date = ""
    for line in proc.stdout.splitlines():
        if line.startswith("@@"):
            date = line[2:]
        elif line and line not in out:
            out[line] = date
    return out


def is_shallow(repo: Path) -> bool:
    return (repo / ".git" / "shallow").exists() or (repo / "shallow").exists()


# --------------------------------------------------------------------------- one file -> one entry

BLOCKER_OF_REASON = {
    "notebook_login": "notebook_login", "input_prompt": "input_prompt", "drive_mount": "drive_mount",
    "files_upload": "files_upload", "colab_userdata": "colab_secrets", "wandb_login": "wandb_login",
    "ipywidgets": "widgets", "tpu": "tpu_only", "api_key_required": "api_key",
}


def load_sources(path: Path | None = None) -> dict[str, dict]:
    with open(path or HERE / "sources.toml", "rb") as f:
        return tomllib.load(f)


def github_urls(repo: str, branch: str, commit: str | None, path: str) -> dict:
    q = urllib.parse.quote(path)
    ref = commit or branch
    return {
        "url": f"https://github.com/{repo}/blob/{branch}/{q}",
        "raw_url": f"https://raw.githubusercontent.com/{repo}/{ref}/{q}",
    }


def load_cells(cand: dict, file_path: Path) -> tuple[list[dict], dict, dict]:
    """(cells, notebook metadata, script facts). Notebooks are parsed as JSON, scripts as text."""
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    if cand["kind"] == "notebook":
        nb = json.loads(raw)
        cells = nb.get("cells")
        if cells is None and nb.get("worksheets"):
            cells = nb["worksheets"][0].get("cells", [])
        return [c for c in (cells or []) if isinstance(c, dict)], nb.get("metadata") or {}, {}
    return script_cells(raw), {}, {"pep723": pep723(raw)}


def extract_one(cand: dict, src_root: Path, source_cfg: dict | None = None) -> tuple[dict, str, frozenset[int], dict]:
    """Return (entry, prose for the FTS index, code shingles for family grouping, export record)."""
    source_cfg = source_cfg or {}
    path = cand["path"]
    file_path = src_root / cand["source"] / path
    cells, meta, facts = load_cells(cand, file_path)
    is_script = cand["kind"] == "script"

    code_cells = [cell_source(c) for c in cells if c.get("cell_type") == "code" and cell_source(c).strip()]
    code_raw = "\n\n".join(code_cells)
    code = strip_comments_and_dead_code(code_raw)
    md_raw = "\n\n".join(cell_source(c) for c in cells if c.get("cell_type") == "markdown")
    outputs = "\n".join(output_text(c) for c in cells if c.get("cell_type") == "code")

    title, title_source, _ = extract_title(cells, meta, path)
    headings, summary, prose = extract_headings_and_prose(cells)

    deps, dep_specs = extract_dependencies(code_raw)
    requires_python = None
    if is_script:
        block = facts.get("pep723") or {}
        requires_python = block.get("requires-python")
        for spec in block.get("dependencies") or []:
            n = norm_pkg(str(spec))
            if n and n not in deps:
                deps.append(n)
                if re.search(r"[<>=!~@]", str(spec)):
                    dep_specs.append(str(spec))
        for line in md_raw.splitlines():
            m = SCRIPT_PIP_RE.match(line)
            if m:
                d2, s2 = extract_dependencies("!pip install " + m.group(1))
                deps += [d for d in d2 if d not in deps]
                dep_specs += [s for s in s2 if s not in dep_specs]
        rp = pick_requirements(file_path)
        if rp:
            deps += [d for d in requirements_file(rp) if d not in deps]
    frameworks = extract_frameworks(code, deps)
    for fw in source_cfg.get("frameworks") or []:
        if fw not in frameworks:
            frameworks.append(fw)
    models = extract_models(code)
    datasets, local_loader = extract_datasets(code)
    has_dl = any(f in CORE_DL for f in frameworks)
    if is_script:  # gym / envpool environment ids say what an RL script learns
        envs = list(dict.fromkeys(re.findall(r"\benv_id\s*(?::\s*str)?\s*=\s*[\"']([\w/\-]+-v\d+)[\"']", code)))
        headings += [f"environment {e}" for e in envs[:3]]

    # tasks
    text_scope = " \n ".join([title, path.replace("course/videos/", "").replace("/", " ").replace("_", " "),
                              " | ".join(headings[:25]), summary])
    tasks: list[str] = []
    for task, code_re, text_re in TASK_RULES_C:
        if (code_re and code_re.search(code)) or (text_re and text_re.search(text_scope)):
            tasks.append(task)
    trains = trains_from_code(code, frameworks)
    if "fine-tuning" in tasks and not trains and not re.search(r"fine[- _]?tun|finetun|dreambooth", text_scope, re.I):
        tasks.remove("fine-tuning")  # the word "training" alone in a heading is not enough
    if not trains and INFER_CODE_RE.search(code) and "fine-tuning" not in tasks:
        tasks.append("inference")
    for t in source_cfg.get("tasks") or []:
        if t not in tasks:
            tasks.append(t)

    # GPU hints
    hints: list[str] = []
    accel = meta.get("accelerator")
    colab_meta = meta.get("colab") or {}
    colab_gpu = colab_meta.get("gpuType")
    if accel:
        hints.append(f"accelerator:{accel}")
    if colab_gpu:
        hints.append(f"colab_gpuType:{colab_gpu}")
    if colab_meta.get("machine_shape"):
        hints.append(f"colab_machine_shape:{colab_meta['machine_shape']}")
    if meta.get("gpuClass"):
        hints.append(f"colab_gpuClass:{meta['gpuClass']}")
    for name, rx in CODE_HINTS_C:
        if rx.search(code):
            hints.append(name)
    code_hint_names = list(hints)
    text_gpus = sorted(set(m.group(1) for m in GPU_NAME_RE.finditer(md_raw + "\n" + Path(path).name)))
    hints += [f"text:{g}" for g in text_gpus]
    peak = None
    pm = PEAK_RE.findall(outputs)
    if pm:
        peak = max(float(x) for x in pm)
        hints.append(f"output_peak_gb:{peak:g}")
    out_gpu = None
    gm = OUT_GPU_RE.search(outputs)
    if gm:
        out_gpu = gm.group(1)
        hints.append(f"output_gpu:{out_gpu}")
    else:
        sm = SMI_RE.search(outputs)
        if sm:
            out_gpu = sm.group(1)
            hints.append(f"output_gpu:{out_gpu}")

    score, reasons, secrets, flags = portability(code, has_dl, local_loader)
    min_vram, vram_source, vram_basis = estimate_vram(
        peak=peak, out_gpu=out_gpu, colab_gpu=colab_gpu, fname=Path(path).name, md=md_raw, title=title, models=models,
        hints=code_hint_names, trains=trains, api_only=flags["api_only"], has_dl=has_dl)

    blockers = [BLOCKER_OF_REASON[r] for r in reasons if r in BLOCKER_OF_REASON]
    if "platform_lock_in" in reasons:
        blockers.append("sagemaker" if "sagemaker" in code else "cloud_platform")
    if secrets:
        blockers.append("secrets_needed")
    needs_gpu = bool(has_dl and not flags["api_only"] and min_vram != 0.0)

    urls = github_urls(cand["repo"], cand["branch"], cand.get("commit"), path)
    if is_script:
        colab_url, badge = None, "none"
    else:
        colab_url, badge = colab_badge(cells, path)
        if not colab_url:  # Colab opens any public GitHub notebook by path
            colab_url = f"https://colab.research.google.com/github/{cand['repo']}/blob/{cand['branch']}/{urllib.parse.quote(path)}"
    variants = []
    kaggle_url = None
    for v in cand.get("variants", []):
        vu = github_urls(cand["repo"], cand["branch"], cand.get("commit"), v["path"])
        variants.append({"label": v["label"], "name": v.get("name"), "path": v["path"], **vu})
        if v["label"] == "kaggle" and kaggle_url is None:
            kaggle_url = "https://www.kaggle.com/kernels/welcome?src=" + vu["url"]

    entry = {
        "id": make_id(cand["id_prefix"], path),
        "title": title,
        "title_source": title_source,
        "summary": summary,
        "source": cand["source"],
        "source_repo": cand["repo"],
        "path": path,
        **urls,
        "colab_url": colab_url,
        "colab_badge": badge,
        "kaggle_url": kaggle_url,
        "licence": cand["licence"],
        "link_only": bool(cand.get("link_only")),
        "kind": cand["kind"],
        "tasks": tasks,
        "frameworks": frameworks,
        "models": models,
        "datasets": datasets,
        "dependencies": deps[:40],
        "dependency_pins": dep_specs[:40],
        "requires_python": requires_python,
        "trains": trains,
        "needs_gpu": needs_gpu,
        "min_vram_gb": min_vram,
        "vram_source": vram_source,
        "vram_basis": vram_basis,
        "gpu_hints": hints,
        "portability": score,
        "blockers": blockers,
        "portability_reasons": reasons,
        "needs_secrets": secrets,
        "headless_ok": flags["headless_ok"],
        "api_only": flags["api_only"],
        "last_commit": None,
        "repo_head_date": cand.get("repo_head_date"),
        "n_code_cells": len(code_cells) if not is_script else 0,
        "size_bytes": cand["size_bytes"],
        "code_sha1": cand.get("code_sha1"),
        "headings": headings,
        "family": None,
        "family_size": 1,
        "variants": variants,
        "tested": [],
    }
    export = {"markdown": md_raw[:1500], "code": code[:1500]}
    return entry, prose[:6000], code_shingles(code), export


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=HERE / "_work" / "src", help="folder with one clone per source")
    ap.add_argument("--out", type=Path, default=HERE / "_work" / "out")
    ap.add_argument("--sources", type=Path, default=HERE / "sources.toml")
    ap.add_argument("--history", type=Path, default=None, help="folder with <source>.git bare clones, for shallow clones")
    args = ap.parse_args()
    sources = load_sources(args.sources)

    t0 = time.perf_counter()
    cands = [json.loads(l) for l in open(args.out / "candidates.jsonl", encoding="utf-8")]
    entries: list[dict] = []
    texts: dict[str, str] = {}
    shingles: dict[str, frozenset[int]] = {}
    exports: dict[str, dict] = {}
    errors: list[str] = []
    dropped: Counter = Counter()
    seen_ids: Counter = Counter()
    for cand in cands:
        cfg = sources.get(cand["source"], {})
        try:
            entry, prose, sh, export = extract_one(cand, args.src, cfg)
        except Exception as exc:  # noqa: BLE001 - count and continue
            errors.append(f"{cand['source']}/{cand['path']}: {type(exc).__name__}: {exc}")
            continue
        if entry["api_only"] and cfg.get("api_only", "keep") == "drop":
            dropped[cand["source"]] += 1
            continue
        seen_ids[entry["id"]] += 1
        if seen_ids[entry["id"]] > 1:  # slug collision: add a short path hash
            entry["id"] += "-" + hashlib.sha1(cand["path"].encode()).hexdigest()[:4]
        entries.append(entry)
        texts[entry["id"]] = prose
        shingles[entry["id"]] = sh
        exports[entry["id"]] = export
    t_extract = time.perf_counter() - t0

    t1 = time.perf_counter()
    assign_families(entries, shingles)
    t_family = time.perf_counter() - t1

    t2 = time.perf_counter()
    maps: dict[str, dict[str, str]] = {}
    for e in entries:
        src = e["source"]
        if src not in maps:
            repo = args.src / src
            bare = args.history / f"{src}.git" if args.history else None
            if repo.is_dir() and not is_shallow(repo):
                maps[src] = last_commit_map(repo)
            elif bare and bare.is_dir():
                maps[src] = last_commit_map(bare)
            else:
                maps[src] = {}
        e["last_commit"] = maps[src].get(e["path"]) or e["repo_head_date"]
        e["last_commit_source"] = "file" if maps[src].get(e["path"]) else "repo_head"
    t_hist = time.perf_counter() - t2

    with open(args.out / "catalog.jsonl", "w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(args.out / "fts_text.jsonl", "w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps({"id": e["id"], "text": texts[e["id"]]}, ensure_ascii=False) + "\n")
    with open(args.out / "export.jsonl", "w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps({"id": e["id"], "family": e["family"], **exports[e["id"]]}, ensure_ascii=False) + "\n")
    stats = {
        "entries": len(entries), "errors": errors, "id_collisions": sum(1 for v in seen_ids.values() if v > 1),
        "dropped_api_only": dict(dropped),
        "seconds_extract": round(t_extract, 2), "seconds_family": round(t_family, 2), "seconds_history": round(t_hist, 2),
        "families": len({e["family"] for e in entries}),
    }
    (args.out / "extract_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "errors"}), f"errors={len(errors)}")
    for err in errors[:5]:
        print("  ", err, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
