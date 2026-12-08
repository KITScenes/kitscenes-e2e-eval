# kitscenes-e2e-eval

Evaluation of the KITScenes Multimodal end-to-end (planning) benchmark: models predict the ego vehicle's
future trajectory from the sensor data, and the predictions are scored against the recorded trajectory and the
Lanelet2 HD map.

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [all KITScenes repositories](https://github.com/KITScenes)

> **Status:** under construction. The first release (`0.1.0`) will contain the evaluation (displacement
> errors, drivable-area and lanelet compliance, centreline distance) and the inference scripts for the
> zero-shot baselines of the paper. Until then, this repository contains no code to run.

## License

The code in this repository is licensed under Apache-2.0. See `LICENSE` and `NOTICE`.

The KITScenes Multimodal **dataset** is not covered by this licence. Access is gated on Hugging Face; by
requesting access you agree to use the data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
together with the additional KITScenes terms on the
[dataset page](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal).

## Citation

If you use this benchmark in research, please cite:

**The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset**
[arXiv:2606.02956](https://arxiv.org/abs/2606.02956)

```bibtex
@misc{schwarzkopf2026kitscenes,
      title={The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset},
      author={Richard Schwarzkopf and Fabian Immel and Alexander Blumberg and Jonas Merkert and Nils Rack and Kaiwen Wang and Fabian Konstantinidis and Julian Truetsch and Carlos Fernandez and Annika Bätz and Kevin Rösch and Marlon Steiner and Willi Poh and Yinzhe Shen and Royden Wagner and Felix Hauser and Dominik Strutz and Jaime Villa and Gleb Stepanov and Holger Caesar and Ömer Şahin Taş and Frank Bieder and Jan-Hendrik Pauls and Christoph Stiller},
      year={2026},
      eprint={2606.02956},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.02956},
}
```
