# Third-party notices

## Plugin code

This is an unofficial combined build maintained in
[Teutonick/krita-ai-diffusion-all-in-one](https://github.com/Teutonick/krita-ai-diffusion-all-in-one).
The combined plugin is distributed under the GNU General Public License, version 3;
see [LICENSE](LICENSE). Modified on 2026-11-03. Original copyright, license and
warranty notices remain applicable. No endorsement by the upstream authors is implied.

| Source | Contribution | License / pinned source |
| --- | --- | --- |
| Acly and the Krita AI Diffusion contributors | Original plugin, managed server installer and upstream 1.53.0 with selected [v2.0.1 changes](https://github.com/Acly/krita-ai-diffusion/tree/261981189a3e1433e21dc9b7e162f184c67b000a) | GPLv3; [0217cd2197fcadbd70d7e63af25e29cc21cb7c8b](https://github.com/Acly/krita-ai-diffusion/tree/0217cd2197fcadbd70d7e63af25e29cc21cb7c8b) |
| FatGuy84 and the Krita AI Reloaded contributors | Visual browsers, prompt/batch tools, history/export changes, Krea custom workflows and other Reloaded additions | GPLv3; [08082efef6f2d4a90a80c32a90895a8c0e3f913d](https://github.com/FatGuy84/krita-ai-reloaded/tree/08082efef6f2d4a90a80c32a90895a8c0e3f913d) |
| Teutonick | Combined integration, installation changes, media retention policy and subsequent fixes | GPLv3; exact modified sources accompany each release |
| Aymeric Augustin and the websockets contributors | Bundled WebSocket library | BSD 3-Clause; its original LICENSE is retained in ai_diffusion/websockets/LICENSE; source revision 624a36cc9c1ea1369971387d7bb23533b2797350 |
| AHEKOT / MiuProject and contributors | Optional VNCCS Pose Studio frontend and rig runtime | MIT; [8e0fe0bd8470ba1c10273a4d37806b5902aa0b39](https://github.com/AHEKOT/ComfyUI_VNCCS_Utils/tree/8e0fe0bd8470ba1c10273a4d37806b5902aa0b39). MakeHuman asset notices are downloaded alongside the rig. |

## Independently downloaded components

These components are not relicensed by the plugin and retain their own notices:

- **ComfyUI-LoRA-Manager** — willmiao and contributors, GPLv3. Managed node revision
  `5f607e5c0fc9db196592de7e58da994eddf1fd2e`.
  [Project and license](https://github.com/willmiao/ComfyUI-Lora-Manager).
- **ComfyUI-Krea2Edit nodes** — Lars Bouaraba and contributors, Apache License 2.0.
  Managed node revision `13ef60f20828949becada815d3cbc371eb5ccaab`.
  [Project and license](https://github.com/lbouaraba/comfyui-krea2edit).
- **Eagle** — a separate proprietary desktop application. Its official installer and
  own license/trial process are used; its executable is not bundled in the plugin ZIP.
  [Eagle](https://eagle.cool/).
- **ComfyUI, other node packs, runtimes and model weights** — downloaded components
  retain their respective licenses and requirements. Their inclusion in setup is not
  a statement that every component or model is licensed under GPLv3.

## Pose Studio components

The plugin ZIP includes the GPLv3 Krita integration and its local editor bridge.
It ships the VNCCS and Three.js license notices, but downloads the editor runtime
and assets separately. It does not contain the FoxFurEssence workflow or require
the original workflow's prompt, splitter, or Pixaroma nodes.

| Component | License and use |
| --- | --- |
| [VNCCS Pose Studio](https://github.com/AHEKOT/ComfyUI_VNCCS_Utils/tree/8e0fe0bd8470ba1c10273a4d37806b5902aa0b39) | MIT. The pinned web editor is downloaded by the optional component installer. |
| [Three.js and controls](ai_diffusion/vnccs_pose_web/THREE-LICENSE) | MIT. Downloaded with the editor; original notice included. |
| [MakeHuman rig assets](https://github.com/AHEKOT/ComfyUI_VNCCS_Utils/blob/8e0fe0bd8470ba1c10273a4d37806b5902aa0b39/web/pose_studio/assets/pose_studio_makehuman.v2.LICENSE.md) | CC0 1.0 for the derived mesh, morph targets, rig and weights. The asset attribution and CC0 text are downloaded alongside the rig. |
| [ComfyUI Krea 2 Edit](https://github.com/lbouaraba/comfyui-krea2edit/blob/13ef60f20828949becada815d3cbc371eb5ccaab/LICENSE) | Apache-2.0. Installed separately on ComfyUI; provides `Krea2EditModelPatch` and `Krea2EditGroundedEncode`. |
| [ComfyUI Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack/blob/429d0159ad429e64d2b3916e6e7be9c22d025c3c/LICENSE.txt) | GPLv3. Installed separately; `LatentPixelScale` is used by the optional second pass. |
| [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF/blob/119679d8d8d26e6db52757e705488abb6399d7d4/LICENSE) | Its license file contains AGPLv3 text and an additional restriction requiring separate permission or licensing for commercial services. Installed separately; `ClownsharKSampler_Beta` is used by the optional second pass. |

No model weights are included in the plugin ZIP. The base models and LoRAs have
their own terms, separate from the editor and server node licenses.

## Krea 2 Edit V2 model documents

Identity Edit V2 and General Edit V2 are distributed by Lars Bouaraba / conradlocke.
The Krea 2 Identity Edit V2 License applies in addition to the Krea 2 Community License.
Free use is non-commercial; commercial use of the models or their outputs requires
separate written permission from Lars Bouaraba, and additional Krea licensing may apply.

The unmodified model license texts are included under
`ai_diffusion/licenses/krea2-v2/` for reference, with pinned source URLs and SHA-256 hashes
in `manifest.json`. These documents do not change the license of the plugin code.
Copies are installed in `models/loras/krea2-edit-v2-licenses/` when a user explicitly
acknowledges the model terms. Acknowledgement is not a commercial license grant.

Model document revision: `f33b26291c640e8ec50b0da420bfee3c9a660daa`.
[Official model repository](https://huggingface.co/conradlocke/krea2-identity-edit).

## Exact corresponding source

The source archive shipped with a release is the authoritative source snapshot for
that release. `SOURCE-MANIFEST.json` is identical in the source and plugin archives
and records the hashes of the included source files. Build scripts and dependency
notices are included. The GPLv3 license and its warranty disclaimer accompany both.

### QuickMT translation into English

Prompt translation uses [the English-target models by QuickMT contributors](https://huggingface.co/quickmt/models)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The exact model
revision is downloaded to the ComfyUI model cache when first used. The original
weights are kept on disk and CTranslate2 runs inference with CPU INT8.

### Accelerate installation hardening (.8)

Hugging Face Accelerate is Apache-2.0 licensed and installed separately. The included
`dependency_security.py` applies a local checkpoint-path safety modification after
dependency installation; the upstream package is not represented as unmodified or
fully fixed by a version bump. See SECURITY-UPDATE.md for the change and its limits.

## Voice dictation components

| Component | License and distribution |
| --- | --- |
| [whisper.cpp v1.8.3](https://github.com/ggml-org/whisper.cpp/tree/v1.8.3) | MIT; see the [runtime license](https://github.com/ggml-org/whisper.cpp/blob/v1.8.3/LICENSE). The plugin downloads the pinned Windows x64 CPU runtime. |
| [OpenAI Whisper Base weights](https://github.com/openai/whisper#license), [GGML Q5_1 conversion](https://huggingface.co/ggerganov/whisper.cpp/blob/main/ggml-base-q5_1.bin) | MIT. The plugin downloads the multilingual quantized weights. |

Both downloads are verified by SHA-256 and are separate from the plugin ZIP.
MIT permits free use and redistribution, including commercial use, provided
the relevant copyright and license notices accompany redistributed copies.
If bundling the runtime or weights separately, keep their upstream notices
and any notices accompanying third-party files in the runtime distribution.
## Make POVs optional component

The component downloads separate runtime dependencies when enabled in Managed Server.

- [Anygles ComfyUI nodes](https://github.com/alexw5702-afk/krea2-anygles) use the MIT License and include SAM inference code under the SAM License. The [upstream NOTICE](https://github.com/alexw5702-afk/krea2-anygles/blob/main/NOTICE) credits Yijun Wang, [RealRebelAI](https://github.com/RealRebelAI/ComfyUI-Rebels-Krea2-Outpaint), [Ostris](https://github.com/ostris/ComfyUI-Krea2-Ostris-Edit), Krea AI, and the Hugging Face team.
- [Krea 2 Anygles weights](https://huggingface.co/yijunwang2/krea2-anygles) by Yijun Wang and [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) by Krea are subject to the [Krea 2 Community License](https://www.krea.ai/krea-2-licensing).
- [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) by Meta provides the human reconstruction. The [SAM 3D Body model bundle](https://huggingface.co/Blendcap/sam-3d-body), including its MHR asset and bundled SAM License, is downloaded from a public mirror.
- [DINOv3](https://github.com/facebookresearch/dinov3) is installed from a pinned revision under the DINOv3 License.
- [MoGe-2 code](https://github.com/microsoft/MoGe) (MIT with Apache-2.0 DINOv2 code) and [MoGe-2 weights](https://huggingface.co/Ruicheng/moge-2-vitl-normal) (MIT) provide camera intrinsics.
- [TorchVision SSDLite](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) provides person detection with its published COCO weights.
- [LoRA Dataset Studio](https://github.com/perfectgf/lora-dataset-studio) provided architectural inspiration for independent camera-view jobs.

The [README illustration](docs/screenshots/make-povs.webp) is an AI-generated
documentation asset created with Krea 2 Turbo and Krea 2 Anygles.
See sections 2 and 5.3 of the [Krea 2 Community License](https://www.krea.ai/krea-2-licensing)
for the model terms and use of generated outputs. Component weights are installed separately.
