Title: Research

I work out when differentiable and learned simulation actually pays off, and build the modular systems that make it pay. I test this in two domains: engineering design at Pasteur Labs, and ocean and climate modeling with collaborators at the Niels Bohr Institute. Most of what I do falls into three threads. For a complete list of publications, see <a href="https://scholar.google.com/citations?user=8jzVkXEAAAAJ" target="_blank">Google Scholar</a> or my [CV](https://github.com/dionhaefner/cv/blob/main/generated/cv.pdf?raw=true).

## Differentiable pipelines

Real-world simulation is a pipeline, not a model. A typical engineering workflow chains CAD, meshing, one or more solvers, and post-processing, often across programming languages and hardware. I created <a href="https://github.com/pasteurlabs/tesseract-core" target="_blank">Tesseract</a>, an open-source ecosystem that packages heterogeneous scientific software into components that expose their derivatives, so that entire pipelines become differentiable end to end. Getting the gradients is the easier half of the problem, though. Whether they pay off depends on how the problem is posed, whether the gradients can be trusted where an optimizer takes them, and how the result holds up in the engineer's own tools.

- A. Rehmann, H. Zimmermann, D. Häfner. *Mosaic: A benchmark suite for differentiable physics solvers.* NeurIPS Evaluations & Datasets Track, 2026. Compares 14 solvers across heat transfer, structural mechanics, and fluid dynamics, and finds that memory, numerical stability, and setup compatibility matter more in practice than gradient accuracy. [arXiv](https://doi.org/10.48550/arXiv.2606.27895) / <a href="https://github.com/pasteurlabs/mosaic" target="_blank">code</a>
- A. Rehmann, D. Häfner, et al. *Pipeline-level differentiable programming for the real world.* Proceedings of the 24th Python in Science Conference (SciPy), 2025. [doi](https://doi.org/10.25080/kvfm5762)
- D. Häfner, A. Lavin. *Tesseract Core: Universal, autodiff-native software components for Simulation Intelligence.* Journal of Open Source Software, 2025. [doi](https://doi.org/10.21105/joss.08385)
- On the Tesseract blog: <a href="https://docs.pasteurlabs.ai/projects/tesseract-core/latest/blog/2025-11-28-rocket-fin-optimization/" target="_blank">optimizing rocket fins across CAD, mesher, and FEA with end-to-end gradients</a> and <a href="https://docs.pasteurlabs.ai/projects/tesseract-core/latest/blog/2026-07-09-enzyme-lfortran-autodiff/" target="_blank">differentiable Fortran with LFortran and Enzyme</a>

## Data-driven simulation

Many physical systems are too expensive to simulate at the resolution we need, or too poorly understood to simulate from first principles. I work on models that learn from simulations and observations while respecting what we know about the underlying physics, from neural surrogates that replace expensive solvers inside optimization loops to empirical models learned directly from measurements. I think surrogates pay off when they learn physics rather than a single problem setup, so that one model can be reused across many problems.

- A. Rehmann, et al. *Surrogate-based differentiable pipeline for shape optimization.* Preprint, 2025. [arXiv](https://doi.org/10.48550/arXiv.2511.10761)
- D. Häfner, J. Gemmrich, M. Jochum. *Machine-guided discovery of a real-world rogue wave model.* PNAS, 2023. An equation for rogue wave risk, learned from billions of measured waves, that predicts rogue waves at unseen buoy stations better than existing wave theory. [doi](https://doi.org/10.1073/pnas.2306275120) / [blog post]({filename}/blog/rogue-waves.md)
- D. Häfner, J. Gemmrich, M. Jochum. *Real-world rogue wave probabilities.* Scientific Reports, 2021. [doi](https://doi.org/10.1038/s41598-021-89359-1)
- D. Häfner, J. Gemmrich, M. Jochum. *FOWD: A Free Ocean Wave Dataset for data mining and machine learning.* Journal of Atmospheric and Oceanic Technology, 2021. [doi](https://doi.org/10.1175/JTECH-D-20-0185.1)

## Differentiable Earth system models

Earth system models are starting to become differentiable, but what we can actually do with their gradients (in the presence of chaos, non-smooth parameterizations, and limited observations) is still largely unexplored. My work here builds on <a href="https://github.com/team-ocean/veros" target="_blank">Veros</a>, a global ocean model in pure Python that I created and that uses JAX to run on CPU and GPU clusters, and on <a href="https://github.com/mpi4jax/mpi4jax" target="_blank">mpi4jax</a>, which I co-created to let JAX programs communicate across many machines without leaving compiled code.

- Q. Wu, D. Häfner, R. Nuterman, G. Vettoretti, M. Jochum. *Data-driven insights into the deterministic and stochastic dynamics of Atlantic Meridional Overturning Circulation transitions.* Geophysical Research Letters, 2026. A neural surrogate, trained on 32,000 years of climate simulations, that reproduces how the Atlantic overturning circulation collapses and recovers. [doi](https://doi.org/10.1029/2026GL124004)
- D. Häfner, R. Nuterman, M. Jochum. *Fast, cheap, and turbulent: Global ocean modeling with GPU acceleration in Python.* Journal of Advances in Modeling Earth Systems, 2021. A high-resolution (0.1°) global ocean simulation on 16 GPUs, faster than 2,000 CPUs running a Fortran model. [doi](https://doi.org/10.1029/2021MS002717) / [blog post]({filename}/blog/veros-jax.md)
- D. Häfner, F. Vicentini. *mpi4jax: Zero-copy MPI communication of JAX arrays.* Journal of Open Source Software, 2021. [doi](https://doi.org/10.21105/joss.03419) / [blog post]({filename}/blog/mpi4jax-claude.md)
- D. Häfner, et al. *Veros v0.1: A fast and versatile ocean simulator in pure Python.* Geoscientific Model Development, 2018. [doi](https://doi.org/10.5194/gmd-11-3299-2018)
- On the Tesseract blog: <a href="https://docs.pasteurlabs.ai/projects/tesseract-core/latest/blog/2026-10-25-gpu-native-interop/" target="_blank">fast, GPU-native differentiable physics and beyond with Tesseract</a>

## Talks, teaching, and service

- **2027.** Invited talk, Lorentz Center workshop *Differentiable Programming: JAX for Science*, Leiden.
- **2026.** Co-organizer, *Physics-Informed AI for Real-World Engineering* workshop at D3A 4.0, Denmark.
- **2025.** Co-organizer, *Differentiable Systems and Scientific Machine Learning* workshop at EurIPS 2025.
- **2025–2028.** Co-PI, MADGOD project at the University of Copenhagen, funded by the Danish Council for Independent Research.
- **2022.** Keynote, *JAX of all trades: GPU-accelerated ocean modelling in Python*, DRAKKAR ocean modelling workshop.
- Teaching assistant for three MSc courses at the Niels Bohr Institute (nominated for the Faculty of Science teaching prize, 2021), and co-advisor to PhD, MSc, and BSc students.
- Reviewer for the Journal of Open Source Software, scientific journals, and machine learning workshops.
