<h1 align="center">
Understanding Counting Mechanisms<br>
in Large Language and Vision-Language Models
</h1>

<p align="center">
  <strong>CVPR 2026 · Official Code Release</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2511.17699">Paper</a> ·
  <a href="https://arxiv.org/abs/2511.17699">arXiv:2511.17699</a> ·
  <a href="LICENSE">MIT License</a>
</p>

<p align="center">
  <strong>Release:</strong> <code>v0.1</code> ·
  <strong>Status:</strong> initial public code release
</p>

---

## Authors

<p align="center">
  Hosein Hasani<sup>*</sup> · Amirmohammad Izadi<sup>*</sup> · Fatemeh Askari<sup>*</sup> · Mobin Bagherian<sup>*</sup> · Sadegh Mohammadian · Mohammad Izadi · Mahdieh Soleymani Baghshah
  <br>
  Sharif University of Technology
  <br>
  <strong><sup>*</sup> Equal contribution</strong>
</p>

> **Equal contribution (<sup>*</sup>)**: Hosein Hasani, Amirmohammad Izadi, Fatemeh Askari, and Mobin Bagherian.

Contact: `mobinbagherian003@gmail.com`

## Overview

Counting in transformer models is not a single final readout. The central finding of our work is the layerwise emergence of counting: latent numerical states form a trajectory across tokens and transformer layers. Lower layers encode early and small counts, higher layers store and make larger latent counter states decodable, and the final answer is read from this progressively refined context representation.

This repository contains the code behind those representational and causal analyses. It supports layerwise probing of emergent numerical structure, activation-patching experiments for tracing where count states are stored, tests of shortcut behavior in text, and structured visual-counting experiments that study how VLMs can distribute counting computation across visual tokens. CountScope is included as the causal decoding tool used to expose these mechanisms.

## Layerwise Mechanism Visualization

<p align="center">
  <img src="assets/countscope_layer_by_layer.gif" alt="Layerwise emergence of latent counting mechanisms" width="900">
</p>

<p align="center">
  <em>Layerwise emergence of counting: small latent counter states appear in lower layers, larger count states become stored and decodable in higher layers, and the final answer is read from this progressively refined trajectory.</em>
</p>

## Highlights

- **Layerwise emergence as the core mechanism:** PCA, cosine-similarity analysis, and causal patching show that counting representations sharpen gradually across layers instead of appearing all at once.
- **Larger latent counters in higher layers:** small counts are decoded from earlier layers, while larger latent count states are represented in later layers, linking counting failures to finite transformer depth.
- **Context-localized mechanisms:** count-relevant signals are stored primarily in the item context, with final tokens or visual regions often carrying the strongest causal cue.
- **Structured internal computation:** activations reveal a latent counter trajectory across items, continued counting, maximum-latent-count behavior, type-specific resets, and approximately linear count shifts in representation space.
- **Structural shortcuts:** separator tokens encode strong positional information and can dominate the model's final count when their signal conflicts with the item tokens.
- **Vision-language effects:** visual count evidence is noisier, layout-dependent, and distributed across foreground and background regions; imposed spatial structure can provide extra computation capacity through visual tokens.

## Repository Layout

```text
camera_ready_code_vlm/
  data/
    create_data.py              # verified synthetic counting dataset generation
    create_shape_data.py        # unverified multi-shape grid dataset generation
  methods/
    countscope_online.py        # online hidden-state patching
    countscope_offline.py       # offline KV-cache sliding-window patching
    countscope_natural.py       # natural-image object-wise patching
    lasttoany.py                # source-to-target count transfer
    extract_qwenvl_embeddings.py # save generated-token hidden states for TP images
  practical/
    structured_visual_counting.py   # structured vs unstructured visual counting
    countscope_partition_analysis.py # CountScope row/partition analysis
  utils/
    predict_correct.py          # filter images where the VLM predicts correctly

camera_ready_code_llm/
  data/
    free_form_apples.py         # free-form text counting dataset/evaluation
  methods/
    countscope_text.py          # text CountScope patching for latent counters
    last_region_transfer.py     # last-to-last / last-to-first text patch sweeps
    shortcut_tokens.py          # separator-token shortcut patching tests

```

## Installation

```bash
conda create -n counting-mechanisms python=3.10 -y
conda activate counting-mechanisms
pip install -r requirements.txt
```

The experiments are intended for GPU execution. The default examples use `Qwen/Qwen2.5-VL-7B-Instruct`, which may require substantial GPU memory.

## Running Experiments

This release provides cleaned scripts for the main paper analyses rather than packaged datasets or processed outputs. The code is organized around the experiment families used in the paper:

- **VLM causal counting analyses:** `camera_ready_code_vlm/methods/`
- **Structured visual counting implication:** `camera_ready_code_vlm/practical/`
- **LLM text-counting analyses:** `camera_ready_code_llm/`

Each script exposes its own command-line interface for local paths, model names, and output directories:

```bash
python camera_ready_code_vlm/methods/countscope_offline.py --help
python camera_ready_code_vlm/methods/countscope_online.py --help
python camera_ready_code_llm/methods/countscope_text.py --help
python camera_ready_code_llm/methods/last_region_transfer.py --help
python camera_ready_code_llm/methods/shortcut_tokens.py --help
```

Generated datasets, model caches, and experimental outputs are intentionally not versioned. We recommend storing them under a local directory such as `outputs/`, `results/`, or `datasets/`.

## Notes

- This is the initial public release of the code. Additional scripts, checkpoints, or processed data may be added as they are cleaned for release.
- If you use the code, please cite the paper below.

## Citation

```bibtex
@inproceedings{hasani2026understanding,
  title={Understanding Counting Mechanisms in Large Language and Vision-Language Models},
  author={Hasani, Hosein and Izadi, Amirmohammad and Askari, Fatemeh and Bagherian, Mobin and Mohammadian, Sadegh and Izadi, Mohammad and Baghshah, Mahdieh Soleymani},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

## License

This repository is released under the MIT License.
