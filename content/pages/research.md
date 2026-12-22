Title: Research

Machine learning is changing how we simulate the physical world. Solvers are becoming differentiable, neural networks stand in for expensive models, and some equations can now be learned straight from data. I want to know when any of this beats the methods scientists and engineers already rely on, and I build the software it takes to find out.

These are the threads I'm working on, roughly from most to least active. For a full list of publications, see <a href="https://scholar.google.com/citations?user=8jzVkXEAAAAJ" target="_blank">Google Scholar</a> or my [academic CV](https://github.com/dionhaefner/cv/blob/main/generated/cv-academic.pdf?raw=true).

## Differentiable systems

<figure>
    <img src="{static}/images/research/mosaic-topology-optimization.jpg" alt="The same topology optimization result from five differentiable solvers, with wall times between 31 seconds and 26 minutes">
    <figcaption>One topology optimization problem, five differentiable finite-element solvers: nearly identical designs, wall times between 31 seconds and 26 minutes. From <a href="https://github.com/pasteurlabs/mosaic" target="_blank">Mosaic</a>.</figcaption>
</figure>

Real engineering workflows chain CAD, meshing, one or more solvers, and post-processing, usually written in different languages and run on different hardware. We call such a chain a differentiable system once gradients can flow through all of it. I created <a href="https://github.com/pasteurlabs/tesseract-core" target="_blank">Tesseract</a> to make that practical. It wraps each tool as a component that exposes its derivatives, no matter how they are computed.

Once the gradients exist, the interesting question is when they are worth having. In Mosaic, our benchmark of 14 differentiable solvers, every solver that produced gradients reached about the same optimum on our tasks. What set them apart was memory use, numerical stability, and how hard they were to set up.

**Selected work**

- A. Rehmann, H. Zimmermann, D. Häfner. *Mosaic: A benchmark suite for differentiable physics solvers.* NeurIPS Evaluations & Datasets Track, 2026. [arXiv](https://doi.org/10.48550/arXiv.2606.27895) / <a href="https://github.com/pasteurlabs/mosaic" target="_blank">code</a>
- A. Rehmann, D. Häfner, et al. *Pipeline-level differentiable programming for the real world.* Proceedings of the 24th Python in Science Conference (SciPy), 2025. [doi](https://doi.org/10.25080/kvfm5762)
- D. Häfner, A. Lavin. *Tesseract Core: Universal, autodiff-native software components for Simulation Intelligence.* Journal of Open Source Software, 2025. [doi](https://doi.org/10.21105/joss.08385)
- On the Tesseract blog: <a href="https://docs.pasteurlabs.ai/projects/tesseract-core/latest/blog/2025-11-28-rocket-fin-optimization/" target="_blank">optimizing rocket fins across CAD, mesher, and FEA with end-to-end gradients</a> and <a href="https://docs.pasteurlabs.ai/projects/tesseract-core/latest/blog/2026-07-09-enzyme-lfortran-autodiff/" target="_blank">differentiable Fortran with LFortran and Enzyme</a>

## Learned simulators

A neural surrogate can be far cheaper to run than the solver it replaces, but it only earns back its training cost if it gets used many times. My bet is that surrogates generalize when they learn physics rather than a particular problem setup, which makes them reusable across problems. Recent work includes a surrogate of ice-age climate simulations that reproduces how the Atlantic overturning circulation collapses and recovers, and a surrogate-based pipeline for shape optimization.

**Selected work**

- Q. Wu, D. Häfner, R. Nuterman, G. Vettoretti, M. Jochum. *Data-driven insights into the deterministic and stochastic dynamics of Atlantic Meridional Overturning Circulation transitions.* Geophysical Research Letters, 2026. [doi](https://doi.org/10.1029/2026GL124004)
- A. Rehmann, et al. *Surrogate-based differentiable pipeline for shape optimization.* Preprint, 2025. [arXiv](https://doi.org/10.48550/arXiv.2511.10761)

## Differentiable Earth system models

<figure>
    <img src="{static}/images/veros-jax/01deg-surface-speed.png" alt="Global map of ocean surface current speed from a high-resolution Veros simulation">
    <figcaption>Surface currents in a 0.1° global ocean simulation with Veros, run on 16 GPUs.</figcaption>
</figure>

I built <a href="https://github.com/team-ocean/veros" target="_blank">Veros</a>, a global ocean model written in Python that runs on GPUs through JAX, and co-created <a href="https://github.com/mpi4jax/mpi4jax" target="_blank">mpi4jax</a> to scale it across many machines. Differentiable climate models are now within reach, but using their gradients for something meaningful runs into chaotic dynamics, non-smooth parameterizations, and sparse observations. Those are the problems I'm working on with collaborators at the Niels Bohr Institute.

**Selected work**

- D. Häfner, R. Nuterman, M. Jochum. *Fast, cheap, and turbulent: Global ocean modeling with GPU acceleration in Python.* Journal of Advances in Modeling Earth Systems, 2021. [doi](https://doi.org/10.1029/2021MS002717) / [blog post]({filename}/blog/veros-jax.md)
- D. Häfner, F. Vicentini. *mpi4jax: Zero-copy MPI communication of JAX arrays.* Journal of Open Source Software, 2021. [doi](https://doi.org/10.21105/joss.03419) / [blog post]({filename}/blog/mpi4jax-claude.md)
- D. Häfner, et al. *Veros v0.1: A fast and versatile ocean simulator in pure Python.* Geoscientific Model Development, 2018. [doi](https://doi.org/10.5194/gmd-11-3299-2018)

## Equation discovery

<figure>
    <img src="{static}/images/research/rogue-wave-discovery.png" alt="Workflow from buoy data through causal analysis, neural networks, and symbolic regression to an equation for rogue wave risk">
    <figcaption>From buoy data to an equation for rogue wave risk. From Häfner et al., <a href="https://doi.org/10.1073/pnas.2306275120" target="_blank">PNAS (2023)</a>.</figcaption>
</figure>

For my PhD, I set out to find what causes rogue waves in the real ocean, using four billion waves measured by buoys. We started from a causal graph of the candidate mechanisms, trained neural networks on the parameters it allowed, picked the model that behaved most consistently across physical regimes, and distilled it into a short equation with symbolic regression. The equation predicts rogue waves at unseen buoy stations better than existing wave theory in almost every regime we tested, and its leading term rediscovers a classic result from linear wave theory.

**Selected work**

- D. Häfner, J. Gemmrich, M. Jochum. *Machine-guided discovery of a real-world rogue wave model.* PNAS, 2023. [doi](https://doi.org/10.1073/pnas.2306275120) / [blog post]({filename}/blog/rogue-waves.md)
- D. Häfner, J. Gemmrich, M. Jochum. *Real-world rogue wave probabilities.* Scientific Reports, 2021. [doi](https://doi.org/10.1038/s41598-021-89359-1)
- D. Häfner, J. Gemmrich, M. Jochum. *FOWD: A Free Ocean Wave Dataset for data mining and machine learning.* Journal of Atmospheric and Oceanic Technology, 2021. [doi](https://doi.org/10.1175/JTECH-D-20-0185.1)

## Talks, teaching, and service

- **2027.** Invited talk, Lorentz Center workshop *Differentiable Programming: JAX for Science*, Leiden.
- **2026.** Co-organizer, *Physics-Informed AI for Real-World Engineering* workshop at D3A 4.0, Denmark.
- **2025.** Co-organizer, *Differentiable Systems and Scientific Machine Learning* workshop at EurIPS 2025.
- **2025–2028.** Co-PI, MADGOD project at the University of Copenhagen, funded by the Danish Council for Independent Research.
- **2022.** Keynote, *JAX of all trades: GPU-accelerated ocean modelling in Python*, DRAKKAR ocean modelling workshop.
- Teaching assistant for three MSc courses at the Niels Bohr Institute (nominated for the Faculty of Science teaching prize, 2021), and co-advisor to PhD, MSc, and BSc students.
- Reviewer for the Journal of Open Source Software, scientific journals, and machine learning workshops.
