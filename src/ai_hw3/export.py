"""Export helper files for writing the LaTeX report.

This module is not part of training or evaluation. It generates reproducible report
assets, such as BibTeX entries and code-listing snippets, from the same project files
used to run the experiments.
"""

from __future__ import annotations

from pathlib import Path

from .plotting import summarize_evaluations
from .utils import ensure_dir


REFERENCES_BIB = r"""@article{mnih2015dqn,
  title = {Human-level control through deep reinforcement learning},
  author = {Mnih, Volodymyr and others},
  journal = {Nature},
  volume = {518},
  pages = {529--533},
  year = {2015}
}

@article{schulman2017ppo,
  title = {Proximal Policy Optimization Algorithms},
  author = {Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  journal = {arXiv preprint arXiv:1707.06347},
  year = {2017}
}

@article{haarnoja2018sac,
  title = {Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor},
  author = {Haarnoja, Tuomas and Zhou, Aurick and Abbeel, Pieter and Levine, Sergey},
  journal = {arXiv preprint arXiv:1801.01290},
  year = {2018}
}

@article{machado2018ale,
  title = {Revisiting the Arcade Learning Environment: Evaluation Protocols and Open Problems for General Agents},
  author = {Machado, Marlos C. and Bellemare, Marc G. and Talvitie, Erik and Veness, Joel and Hausknecht, Matthew and Bowling, Michael},
  journal = {Journal of Artificial Intelligence Research},
  volume = {61},
  pages = {523--562},
  year = {2018}
}

@misc{brockman2016gym,
  title = {OpenAI Gym},
  author = {Brockman, Greg and Cheung, Vicki and Pettersson, Ludwig and Schneider, Jonas and Schulman, John and Tang, Jie and Zaremba, Wojciech},
  year = {2016},
  eprint = {1606.01540},
  archivePrefix = {arXiv}
}

@misc{gymnasium2026,
  title = {Gymnasium: A Standard Interface for Reinforcement Learning Environments},
  author = {Towers, Mark and Kwiatkowski, Ariel and Terry, Jordan and Balis, John U. and De Cola, Gianluca and Deleu, Tristan and Goul{\~a}o, Manuel and Kallinteris, Andreas and Krimmel, Markus and KG, Arjun and Perez-Vicente, Rodrigo and Pierr{\'e}, Andrea and Schulhoff, Sander and Tai, Jun Jet and Tan, Hannah and Younis, Omar G.},
  howpublished = {Farama Foundation},
  year = {2024},
  note = {Software, \url{https://gymnasium.farama.org/}}
}

@article{raffin2021sb3,
  title = {Stable-Baselines3: Reliable Reinforcement Learning Implementations},
  author = {Raffin, Antonin and Hill, Ashley and Gleave, Adam and Kanervisto, Anssi and Ernestus, Maximilian and Dormann, Noah},
  journal = {Journal of Machine Learning Research},
  volume = {22},
  number = {268},
  pages = {1--8},
  year = {2021},
  note = {\url{https://jmlr.org/papers/v22/20-1364.html}}
}

@inproceedings{paszke2019pytorch,
  title = {PyTorch: An Imperative Style, High-Performance Deep Learning Library},
  author = {Paszke, Adam and Gross, Sam and Massa, Francisco and Lerer, Adam and Bradbury, James and Chanan, Gregory and Killeen, Trevor and Lin, Zeming and Gimelshein, Natalia and Antiga, Luca and Desmaison, Alban and K{\"o}pf, Andreas and Yang, Edward and DeVito, Zachary and Raison, Martin and Tejani, Alykhan and Chilamkurthy, Sasank and Steiner, Benoit and Fang, Lu and Bai, Junjie and Chintala, Soumith},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {32},
  pages = {8024--8035},
  year = {2019}
}

@inproceedings{mckinney2010pandas,
  title = {Data Structures for Statistical Computing in Python},
  author = {McKinney, Wes},
  booktitle = {Proceedings of the 9th Python in Science Conference},
  pages = {56--61},
  year = {2010}
}

@article{hunter2007matplotlib,
  title = {Matplotlib: A 2D Graphics Environment},
  author = {Hunter, John D.},
  journal = {Computing in Science \& Engineering},
  volume = {9},
  number = {3},
  pages = {90--95},
  year = {2007},
  doi = {10.1109/MCSE.2007.55}
}

@article{waskom2021seaborn,
  title = {seaborn: statistical data visualization},
  author = {Waskom, Michael L.},
  journal = {Journal of Open Source Software},
  volume = {6},
  number = {60},
  pages = {3021},
  year = {2021},
  doi = {10.21105/joss.03021}
}

@misc{uv2026,
  title = {{uv}: An extremely fast Python package and project manager},
  author = {{Astral Software}},
  year = {2024},
  howpublished = {Software},
  note = {\url{https://github.com/astral-sh/uv}}
}

@misc{openai_codex2026,
  title = {{OpenAI Codex}: A coding agent for developers},
  author = {{OpenAI}},
  year = {2025},
  howpublished = {AI coding assistant},
  note = {Used for implementation support and report drafting. \url{https://openai.com/codex/}}
}
"""


def export_report_assets(
    *,
    results_dir: str | Path,
    report_dir: str | Path,
    evaluation_csv: str | Path | None = None,
) -> list[Path]:
    """Create Overleaf-friendly report assets from available experiment outputs."""
    report_root = ensure_dir(report_dir)
    written: list[Path] = []

    # Keep generated references in sync with the methods cited in the report.
    references_path = report_root / "references.bib"
    references_path.write_text(REFERENCES_BIB, encoding="utf-8")
    written.append(references_path)

    # The appendix lists source files rather than pasting copied code into the report.
    code_appendix_path = report_root / "code_appendix.tex"
    code_appendix_path.write_text(_code_appendix_tex(), encoding="utf-8")
    written.append(code_appendix_path)

    main_template_path = report_root / "main_template.tex"
    main_template_path.write_text(_main_template_tex(), encoding="utf-8")
    written.append(main_template_path)

    csv_path = Path(evaluation_csv) if evaluation_csv else Path(results_dir) / "evaluations/evaluation_latest.csv"
    if csv_path.exists():
        # A compact LaTeX table is generated from the long-form evaluation CSV.
        summary = summarize_evaluations(csv_path)
        table_path = report_root / "results_summary.tex"
        table_path.write_text(
            summary.to_latex(index=False, float_format=lambda value: f"{value:.2f}"),
            encoding="utf-8",
        )
        written.append(table_path)
    else:
        placeholder_path = report_root / "results_summary.tex"
        placeholder_path.write_text(
            "% Run `uv run ai-hw3 evaluate --all` and `uv run ai-hw3 export-report-assets` "
            "after training to populate this table.\n",
            encoding="utf-8",
        )
        written.append(placeholder_path)

    readme_path = report_root / "README.md"
    readme_path.write_text(_report_readme(), encoding="utf-8")
    written.append(readme_path)
    return written


def _code_appendix_tex() -> str:
    """Return a LaTeX snippet that includes the report's code-listing files."""
    code_files = [
        "pyproject.toml",
        "configs/experiments.yaml",
        "main.py",
        "src/ai_hw3/cli.py",
        "src/ai_hw3/config.py",
        "src/ai_hw3/envs.py",
        "src/ai_hw3/train.py",
        "src/ai_hw3/evaluate.py",
        "src/ai_hw3/plotting.py",
        "src/ai_hw3/export.py",
        "src/ai_hw3/utils.py",
    ]
    lines = [
        r"\clearpage",
        r"\appendix",
        r"\section{Program Code}",
        r"\lstset{basicstyle=\ttfamily\small,breaklines=true,columns=fullflexible}",
        "",
        r"\newcommand{\appendixcodefile}[1]{%",
        r"  \subsection{\texttt{\detokenize{#1}}}%",
        r"  \IfFileExists{../#1}{%",
        r"    \lstinputlisting{../#1}%",
        r"  }{%",
        r"    \lstinputlisting{#1}%",
        r"  }%",
        r"}",
        "",
    ]
    for path in code_files:
        lines.append(rf"\appendixcodefile{{{path}}}")
    return "\n".join(lines) + "\n"


def _main_template_tex() -> str:
    """Return a starter report template kept for Overleaf convenience."""
    return r"""\documentclass[12pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{listings}
\usepackage{natbib}
\usepackage{url}

\title{Reinforcement Learning in Breakout and BipedalWalker}
\author{AI Project 3}
\date{}

\begin{document}
\maketitle

\section{Research Question and Motivation}
This project studies how preprocessing and algorithm choices affect reinforcement
learning in two different settings: pixel-based Atari control in Breakout and
continuous-control locomotion in BipedalWalker.

\section{Methods}
Describe Gymnasium, ALE, Stable-Baselines3, DQN, PPO, SAC, Atari preprocessing,
and VecNormalize here. Cite \citet{mnih2015dqn}, \citet{schulman2017ppo},
\citet{haarnoja2018sac}, \citet{machado2018ale}, and \citet{brockman2016gym}.

\section{Experiments and Results}
\input{results_summary.tex}

\section{Discussion}
Discuss sample efficiency, stability, preprocessing effects, and robustness on
BipedalWalker hardcore terrain.

\bibliographystyle{plainnat}
\bibliography{references}

\input{code_appendix.tex}
\end{document}
"""


def _report_readme() -> str:
    """Return a short README explaining the generated report assets."""
    return """# Report assets

Generated files for Overleaf:

- `main_template.tex`: starter report shell, not the final polished report.
- `results_summary.tex`: generated table from `results/evaluations/evaluation_latest.csv`.
- `references.bib`: BibTeX entries for core methods and environments.
- `code_appendix.tex`: appendix that includes the project code listings.

After long training, rerun:

```bash
uv run ai-hw3 evaluate --all --n-eval-episodes 30 --device cuda
uv run ai-hw3 plot
uv run ai-hw3 export-report-assets
```
"""
