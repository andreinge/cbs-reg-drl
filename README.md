This repository contains the official code for the paper **Representation Regularization in Distributional Reinforcement Learning** by André Inge, Jonas Nordqvist, Björn Lindenberg, and Karl-Olof Lindahl. 

## Citation
If you find this code or our paper useful in your research, please consider citing us:

```bibtex
@article{inge2026representation,
    title={Representation Regularization in Distributional Reinforcement Learning},
    author={André Inge and Jonas Nordqvist and Björn Lindenberg and Karl-Olof Lindahl},
    journal={Reinforcement Learning Journal},
    volume={7},
    pages={},
    year={2026}
}

```

---

## Control

To replicate our experiments in our modified Lunar Lander simply run `python runner.py` in `src/control`. This will generate log files in `src/control/tmp`, which can be visualized using `plot.py`.

## Evaluation

The numerical example can be generated using `src/evaluate/evaluation_windy.py`, which will generate images similar to Figure 2 in the paper.
