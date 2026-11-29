# Third-party notices

The [MIT license](LICENSE) covers the original MAMC software. Benchmark records have their own sources and terms.

## MLVU annotations and media

The benchmark is *MLVU: Benchmarking Multi-task Long Video Understanding* by Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Zhengyang Liang, Shitao Xiao, Minghao Qin, Xi Yang, Yongping Xiong, Bo Zhang, Tiejun Huang and Zheng Liu (CVPR 2025). The maintainers publish the dataset under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International and specify research use. [Published paper](https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_MLVU_Benchmarking_Multi-task_Long_Video_Understanding_CVPR_2025_paper.html) · [Maintainers’ terms](https://github.com/JUNJIE99/MLVU#license) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

The MLVU-derived portions of this release carry those terms. We selected task records, retained public identifiers and numeric options or answers, converted some answers to option indices, and joined them to our predictions and measurements. Keep the benchmark attribution, license link and description of changes when sharing those portions. Copyright in the original footage remains with its respective rightsholders. Obtain videos from the maintainers under their access terms. [Data sources and transformations](docs/data_sources.md) · [Development release](https://huggingface.co/datasets/MLVU/MVLU) · [Test release](https://huggingface.co/datasets/MLVU/MLVU_Test)

## MMBench evaluation records

The MMBench replay uses prediction workbooks that the VLMEvalKit team published in OpenVLMRecords. Its dataset card lists Apache License 2.0. The replay remaps predictions to the original option order, groups the four reports per question and distributes aggregate frequencies for LLaVA-v1.5-7B and InternVL-Chat-V1-5. The study directory records the source revision, checksums and transformations. [OpenVLMRecords dataset card](https://huggingface.co/datasets/VLMEval/OpenVLMRecords) · [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) · [MMBench benchmark](https://github.com/open-compass/MMBench) · [Replay and source files](mmbench_vote/README.md)
