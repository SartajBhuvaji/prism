# NVIDIA recsys-examples

- Link: https://github.com/NVIDIA/recsys-examples
- Checked on: 2026-11-27
- Latest release: v26.10 (2026-11-17). Actively pushed.
- Licence: BSD 3-Clause for the repository; the `examples/sid-gr-inference` README carries an
  Apache-2.0 SPDX header.

## What it provides

`examples/` contains `hstu`, `sid_gr` and `sid-gr-inference`, plus shared `commons`.

`sid-gr-inference` is a serving framework for semantic-ID generative recommendation. Its README
describes the workload as long context, short decode (3 to 5 code levels) and large beam width
(128 or 256), with many beams sharing one request context. It targets Qwen-family models.

What its README says about the general engines, as of this check:

- vLLM has no stable production beam-search serving path; users call it repeatedly from their
  own code.
- TensorRT-LLM does not expose logprobs on this path, and large beam widths cause memory
  pressure.
- SGLang is the most usable open baseline, but large-beam support is in a feature PR that is not
  merged into main.

## What it means for Prism

- Phase 2 and 3 baselines: the decoder-only generator should use Qwen-style blocks so it can run
  on `sid-gr-inference` as well as vLLM and SGLang.
- The vLLM and SGLang beam-search baselines need a check of what each engine supports at the
  version we pin. The upstream PR target (a constrained beam search logits processor) should be
  chosen after that check.

## Open questions

- Which SGLang PR carries large-beam support, and whether it has merged by Phase 3.
- Whether `sid-gr-inference` runs on an L40S or needs Hopper.
