# External Runtime Repositories

Third-party model repositories are not vendored in this code release. Clone
them outside the AgroVG repository, pin a concrete commit for your run, and pass
the local paths through the runner arguments listed below.

Recommended local layout:

```text
<EXTERNAL_REPOS>/
  LISA/
  PixelLM/
  GSVA/
  groundingLMM/
  Grounded-Segment-Anything/
  segment-anything/
  X-Decoder/
  Segment-Everything-Everywhere-All-At-Once/
  PSALM/
  sam3/
```

Record the exact source revision used for every model run:

```bash
cd <EXTERNAL_REPOS>/<repo>
git rev-parse HEAD
```

| Runner | External repository | Suggested pin | Required runner argument |
| --- | --- | --- | --- |
| LISA | https://github.com/dvlab-research/LISA | Pin the commit used with your checkpoint; the upstream README notes `0e26916` for legacy v0 checkpoints. | `--lisa-repo <EXTERNAL_REPOS>/LISA` |
| PixelLM | https://github.com/MaverickRen/PixelLM | Pin the commit used with the PixelLM checkpoint. | `--pixellm-repo <EXTERNAL_REPOS>/PixelLM` |
| GSVA | https://github.com/LeapLabTHU/GSVA | Pin the commit used with the GSVA checkpoint. | `--gsva-repo <EXTERNAL_REPOS>/GSVA` |
| GLaMM | https://github.com/mbzuai-oryx/groundingLMM | Pin the commit used with the GLaMM RefSeg checkpoint. | `--glamm-repo <EXTERNAL_REPOS>/groundingLMM` |
| Grounded-SAM | https://github.com/IDEA-Research/Grounded-Segment-Anything | Pin the commit used with the GroundingDINO and SAM checkpoints. | `--grounded-sam-repo <EXTERNAL_REPOS>/Grounded-Segment-Anything` |
| OWLv2 + SAM | https://github.com/facebookresearch/segment-anything | Pin the commit used with the SAM checkpoint. | `--sam-repo <EXTERNAL_REPOS>/segment-anything` |
| X-Decoder | https://github.com/microsoft/X-Decoder | Prefer the upstream `v2.0` branch/tag when reproducing the released X-Decoder configs; otherwise pin a commit SHA. | `--xdecoder-repo <EXTERNAL_REPOS>/X-Decoder` |
| SEEM | https://github.com/UX-Decoder/Segment-Everything-Everywhere-All-At-Once | Prefer the upstream `v1.0` branch/tag when reproducing released SEEM configs; otherwise pin a commit SHA. | `--seem-repo <EXTERNAL_REPOS>/Segment-Everything-Everywhere-All-At-Once` |
| PSALM | https://github.com/zamling/PSALM | Pin the commit used with the PSALM checkpoint. | `--psalm-repo <EXTERNAL_REPOS>/PSALM` |
| SAM3 | https://github.com/facebookresearch/sam3 | Use the commit or release that matches your SAM3 checkpoint, especially for SAM 3.1 checkpoints. | `--sam3-repo <EXTERNAL_REPOS>/sam3` |

Minimal clone commands:

```bash
mkdir -p <EXTERNAL_REPOS>
cd <EXTERNAL_REPOS>

git clone https://github.com/dvlab-research/LISA.git
git clone https://github.com/MaverickRen/PixelLM.git
git clone https://github.com/LeapLabTHU/GSVA.git
git clone https://github.com/mbzuai-oryx/groundingLMM.git
git clone https://github.com/IDEA-Research/Grounded-Segment-Anything.git
git clone https://github.com/facebookresearch/segment-anything.git
git clone https://github.com/microsoft/X-Decoder.git
git clone https://github.com/UX-Decoder/Segment-Everything-Everywhere-All-At-Once.git
git clone https://github.com/zamling/PSALM.git
git clone https://github.com/facebookresearch/sam3.git
```

Install each runtime in the environment used for that runner. Examples:

```bash
python -m pip install -r <EXTERNAL_REPOS>/LISA/requirements.txt
python -m pip install -r <EXTERNAL_REPOS>/PixelLM/requirements.txt
python -m pip install -e <EXTERNAL_REPOS>/Grounded-Segment-Anything/GroundingDINO
python -m pip install -e <EXTERNAL_REPOS>/segment-anything
python -m pip install -e <EXTERNAL_REPOS>/sam3
```

Some upstream repositories require additional CUDA extensions or pinned
dependency versions. Follow the upstream installation instructions and keep all
downloaded checkpoints outside this repository.
