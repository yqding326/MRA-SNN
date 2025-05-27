# [SIGKDD'25] Toward End-to-End Bearing Fault Diagnosis for Industrial Scenarios with Spiking Neural Networks

[Lin Zuo](), [Yongqi Ding](https://scholar.google.com.sg/citations?user=3o7eT-cAAAAJ&hl=zh-CN), [Mengmeng Jing](), [Kunshan Yang](), [Biao Chen](), [Yunqian Yu]()

School of Information and Software Engineering

University of Electronic Science and Technology of China


This repo is the official implementation of [Toward End-to-End Bearing Fault Diagnosis for Industrial Scenarios with Spiking Neural Networks](https://arxiv.org/pdf/2408.11067).


## Abstract
This paper explores the application of spiking neural networks (SNNs), known for their low-power binary spikes, to bearing fault diagnosis, bridging the gap between high-performance AI algorithms and real-world industrial scenarios. In particular, we identify two key limitations of existing SNN fault diagnosis methods: inadequate encoding capacity that necessitates cumbersome data preprocessing, and non-spike-oriented architectures that constrain the performance of SNNs. To alleviate these problems, we propose a **Multi-scale Residual Attention SNN (MRA-SNN)** to simultaneously improve the efficiency, performance, and robustness of SNN methods. By incorporating a lightweight attention mechanism, we have designed a multi-scale attention encoding module to extract multiscale fault features from vibration signals and encode them as spatio-temporal spikes, eliminating the need for complicated preprocessing. Then, the spike residual attention block extracts high-dimensional fault features and enhances the expressiveness of sparse spikes with the attention mechanism for end-to-end diagnosis. In addition, the performance and robustness of MRA-SNN is further enhanced by introducing the lightweight attention mechanism within the spiking neurons to simulate the biological dendritic filtering effect. Extensive experiments on MFPT, JNU, Bearing, and Gearbox benchmark datasets demonstrate that MRA-SNN significantly outperforms existing methods in terms of accuracy, energy consumption, and noise robustness, and is more feasible for deployment in real-world industrial scenarios.

## MRA-SNN
![avatar](./images/overview.png)

## Attention Spiking Neuron

![avatar](./images/asn.png)

## Results

**Lightweight, low power, highly accurate and robust!**

![avatar](./images/result.jpg)

## Run
Before running the following code, download the MFPT dataset.
```
python train.py
```


## Cite

```
@ARTICLE{MRASNN,
  author={Zuo, Lin and Ding, Yongqi and Jing, Mengmeng and Yang, Kunshan and Yu , Yunqian},
  journal={arXiv preprint arXiv:2408.11067}, 
  title={Toward End-to-End Bearing Fault Diagnosis for Industrial Scenarios with Spiking Neural Networks}, 
  year={2024}
}
```
🙋 If this paper is useful to you, please cite it!

For help or issues using this git, please submit a GitHub issue.

For other communications related to this git, please contact 
`linzuo@uestc.edu.cn` and `yqding@std.uestc.edu.cn`.
