# Local LLM

Qwen3-14B tuned for a 16 GB laptop GPU (RTX 4090 Laptop) with 32 GB RAM. This is the `ollama` mode, the default.
The other modes (OpenRouter, your Claude or ChatGPT subscription, none) are chosen in *Settings* or with
`clippy llm <mode>` (see the README); any OpenAI-compatible API also works through `CLIPPY_LLM_BACKEND=openai`
(`.env.example`). Anthropic, OpenAI and Google Gemini with your own API key bill every call, so they are never a default
or a preset: they are used only after their key is stored in *Settings* and a chain lists them. A chain step that
names an Ollama model you have removed is skipped and the next step answers; the provider status says so. A step can ask
for an `effort`: for Ollama `low` never reasons, `medium` reasons within about 2000 tokens when the step asks for it,
`high` always reasons.

## Pictures

The edit planner can look at the clip it is editing, as an option that is off by default (`edit_vision`, see
quality.md). It needs a step of the chain whose model reads pictures: for Ollama a model whose `ollama show` lists
`vision` under its capabilities (the catalogue marks it `vision`). The text model above does not, so the option does
nothing until such a model is installed and put into a chain; a step that cannot see answers the same question
without the pictures. A vision model is another model in VRAM: with `OLLAMA_MAX_LOADED_MODELS=1` it replaces the
text model while it answers.

## Settings

| Setting | Value | Why |
|---|---|---|
| Quantisation | **Q6_K** (Qwen's official GGUF, `clippy-qwen3:14b-q6k`) | Near-lossless. Non-English text suffers more from 4-bit quantisation than English. Q8_0 (15.7 GB) would not fit beside the context. |
| Context | 16K tokens | An 8-minute transcript window plus reasoning and the prompt fit comfortably |
| KV cache | q8_0 with flash attention | Half the VRAM of fp16 at no quality cost; measured 13.3 → 12.2 GiB |
| Sampling | thinking: T 0.6 / top_p 0.95 / top_k 20; fast: T 0.7 / top_p 0.8 / top_k 20; min_p 0; presence_penalty 1.5 | Qwen3 model card (presence_penalty 1.5 for quantised models) |
| Thinking mode | on for the re-ranking of the candidates and their post texts, off for reading the transcript windows, chat and hook shortening (`CLIPPY_LLM_THINK`, `CLIPPY_LLM_THINK_BUDGET`) | Reasoning where the decision matters, speed where it does not: on 3 real videos picking took 26% less time than with reasoning in every window, with the same agreement as two runs of the old code |
| Output | JSON schema (structured outputs) | Always valid JSON with the expected fields |
| VRAM scheduling | the model is unloaded before Demucs, Whisper and the aligner | The 14B model takes ~14 GB; they would not fit beside it |

Measured on an RTX 4090 Laptop GPU: Q6_K ≈ 36 tokens/s (Q4_K_M ≈ 44) and prompt processing ≈ 2000 tokens/s; an 8-minute
window takes ≈ 35 s in thinking mode.

Picking settings (environment variables, read at every pick): `CLIPPY_PICK_SPLITS` (1 to 3, default 1) is how many
window splits the picker reads and merges (each further split doubles the window calls, the
slowest step), `CLIPPY_PICK_TOPICS=on` adds the topic borders and `CLIPPY_PICK_COMPARE=on` the tournament of
small groups (both off by default: slower, and no better picks in the measurement in quality.md).

Ollama server settings (user environment variables; `clippy start` also passes them when it starts Ollama):
`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_NUM_PARALLEL=2` (from `CLIPPY_LLM_PARALLEL`), `OLLAMA_MAX_LOADED_MODELS=1`.
Two parallel slots cost one more 16K q8 KV cache (1360 MiB): weights 10946 MiB + 2 × 1360 MiB + compute ≈ 13.8 GiB,
which fits a 16 GB card. The picker reads two transcript windows at once (`CLIPPY_LLM_PARALLEL`, default 2: 19-21 tokens/s per stream against 24-27 for one,
a 30-minute video picked in 288 s instead of 376 s);
with a server that has one slot the second request simply waits.
To create the model: `ollama pull hf.co/Qwen/Qwen3-14B-GGUF:Q6_K`, then
`ollama create clippy-qwen3:14b-q6k -f models/Modelfile.qwen3-14b-q6k`.
