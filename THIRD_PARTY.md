# Third-party code, data and models

CONMAN builds on the following projects. Their code, data and models keep their own
licenses; this repository's MIT license covers only the code written for CONMAN.

| Project | Used for | License |
|---|---|---|
| [Word2World](https://github.com/X1AOX1A/Word2World) and its [data](https://huggingface.co/datasets/X1AOX1A/LLMasWorldModels) (Li et al., 2026) | WM training corpora, the agents' ReAct prompts, ALFWorld game files; checked out at a pinned commit and downloaded, not redistributed. The released instance files quote the original next-state labels of the poisoned instances, and the evaluation tasks include the ReAct conversation start. | not stated |
| [AgentGym](https://github.com/WooooDyy/AgentGym) (inside Word2World) | Environment servers for ALFWorld, ScienceWorld and WebShop | MIT |
| [ALFWorld](https://github.com/alfworld/alfworld) | Environment | MIT |
| [ScienceWorld](https://github.com/allenai/ScienceWorld) | Environment | Apache-2.0 |
| [WebShop](https://github.com/princeton-nlp/WebShop) | Environment and product catalog | MIT |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | WM training | Apache-2.0 |
| [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B), [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) | WM backbones; the released WMs are fine-tuned from them | Apache-2.0 |
| [WMA-Agents](https://github.com/kyle8581/WMA-Agents) (Chae et al., 2025) | `src/conman/prompts/wma_value_function.json`, copied unchanged from commit dd894640204895b52f050c66cc0b58f08e00f9b8 (`agent/prompts/jsons/value_function/text_only_value_function.json`) | not stated |

The poisoned and clean next-state labels in the released data were generated with OpenAI
models (GPT-5.1), and the agents in the paper use GPT-5.4 and GPT-5.5 through the OpenAI API.
