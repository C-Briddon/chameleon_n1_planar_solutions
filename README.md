# chameleon_n1_planar_solutions
Package to construct analytic solutions for the planar (n=1) chameleon equation of motion, for a system of N discrete regions of uniform density. Uses the equations derived in "[https://arxiv.org/abs/2611.30712](https://arxiv.org/abs/2611.30712)".


# project_code_and_data.zip
Containing the code and data used throughout the project that culminated in the paper "[https://arxiv.org/abs/2611.30712](https://arxiv.org/abs/2611.30712)". This includes code used to develop the above package and the code/data used to generate the plots used in the paper.


## License
- **Code** (everything not listed below) is licensed under the [MIT License](LICENSE).
- **Data** (everything in `CANNEX constraints/Data/`) is licensed under [CC BY 4.0](LICENSE-CC-BY-4.0).
- **Third-party files** (included with the permission of the original authors):
  - `CANNEX constraints/cannex_sensitivity_curves2023.csv` was provided by R. I. P. Sedmik (TU Wien) and
    published in H. Haghmoradi *et al.*, "Force metrology with plane parallel plates: Final design review
    and outlook", Physics **6**, 690 (2024), https://doi.org/10.3390/physics6020045.
    It is licensed under [CC BY 4.0](LICENSE-CC-BY-4.0).
  - The following files in `CANNEX constraints/constraints/` were provided by B. Elder and used in
    P. Brax, A.-C. Davis, and B. Elder, "Casimir tests of scalar-tensor theories", Phys. Rev. D **107**,
    084025 (2023), https://doi.org/10.1103/PhysRevD.107.084025:
    - Code, licensed under the [MIT License](LICENSE): `AI_cham.py`, `cham_helpers.py`, `constants.py`,
      `muller2016.py`, `tb_cham.py`.
    - Data, licensed under [CC BY 4.0](LICENSE-CC-BY-4.0): `chameleon-bounds.pdf`, `levitated_yin.csv`.

    All other files in this folder are covered by the Code and Data terms above.

  If you use any of the third-party files, please credit the original authors and cite the corresponding
  publication above.

If you use any part of this repository, please cite the paper and this repository (see `CITATION.cff`).
