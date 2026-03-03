# GENESIS: Information Capacity Scaling Laws in Neural Networks

**Testing whether neural network memorization capacity follows an area law (boundary parameters) rather than a volume law (total parameters).**

## The Problem

Conventional wisdom assumes neural network capacity scales with total parameter count. But the Bekenstein bound in physics establishes that maximum entropy in a physical region is proportional to its surface area, not its volume (Bekenstein, 1973). If an analogous principle holds for neural networks, capacity should scale with boundary parameters (input/output interface dimensions) rather than total parameters.

This has direct implications for architecture design: if the area law holds, adding depth at constant width wastes parameters, while widening the boundary is what actually increases capacity.

## Hypothesis

Neural network information capacity follows an area law proportional to boundary parameters (input/output interface) rather than a volume law proportional to total parameter count. Capacity saturates when depth increases at constant width, supporting the area law interpretation.

## Approach

Following Zhang et al. (2017), we measure memorization capacity: the maximum number of random labels a network can perfectly fit.

1. **Controlled architecture grid:** MLPs with independently varied depth (2-20 layers) and width (16-512 units). This creates networks with the same total parameter count but different boundary vs interior ratios.
2. **Memorization test:** Train each network on random label assignments (uniform random targets for N input samples). Binary search for the maximum N that achieves 100% training accuracy.
3. **Scaling analysis:** Fit power laws on log-log axes: C ~ V^alpha (volume law) vs C ~ A^beta (area law), where V = total params and A = boundary params (input_dim * first_hidden + last_hidden * output_dim).
4. **Decisive test:** Fix width, increase depth. If capacity saturates, area law is supported. If capacity grows linearly with depth, volume law is supported.
5. **Model comparison:** Bayesian Information Criterion (BIC) to determine which scaling relationship is statistically preferred.

## Experiments

### Experiment 1: Depth vs Width at Constant Parameters
Fix total parameter count. Vary depth/width ratio. Measure memorization capacity.

### Experiment 2: Depth Scaling at Constant Width
Fix width at 64, 128, 256. Increase depth from 2 to 20. If capacity plateaus, area law holds.

### Experiment 3: Width Scaling at Constant Depth
Fix depth at 4. Increase width from 16 to 512. If capacity grows with width, boundary matters.

### Experiment 4: Cross-Architecture Validation
Repeat with CNNs and residual networks to test whether the scaling law is architecture-dependent.

## Metrics

- **Memorization capacity (C):** Maximum N for 100% training accuracy on random labels
- **Volume (V):** Total trainable parameters
- **Area (A):** Boundary parameters (input interface + output interface)
- **Scaling exponent:** Power law fit alpha (volume) vs beta (area)
- **BIC ratio:** Statistical preference for area vs volume model

## References

- Bekenstein (1973). Black holes and entropy. *Physical Review D*.
- Zhang et al. (2017). Understanding deep learning requires rethinking generalization. *ICLR*.
- Kaplan et al. (2020). Scaling laws for neural language models. *arXiv*.
- Wheeler (1990). Information, physics, quantum: the search for links.

## Status

Preliminary experiments in progress.

## Team

**Axion Deep Labs, Inc.**

- Joshua Gutierrez, CEO & Founder
- Crystal Gutierrez, Chairperson

## Related Projects

- [PERSIST](https://github.com/Axion-Deep-Labs/persist-topological-forgetting) — Topological signatures of knowledge persistence
- [SDI](https://github.com/Axion-Deep-Labs/structural-divergence-index) — Structural Divergence Index for model governance
- [DRIFT](https://github.com/Axion-Deep-Labs/drift-quantum-degradation) — Quantum circuit stability under iteration
- [PHI](https://github.com/Axion-Deep-Labs/phi-integrated-information) — Integrated information across architectures

## License

MIT

## Contact

labs@axiondeep.com
