# Counterbalanced review audit

The contributor reported two completed revisions in run-akn2edej. Both candidates passed the existing geometry gate and were preferred by the model. Iteration 1 praised distinct silhouettes; iteration 2 favored the consistent cone style over mixed cones and spheres. This is evidence of functioning autonomous execution, not monotonically increasing quality. The exact changed settings and candidate renders have not been independently inspected.

The original review always places the previous scene on the left and labels the new scene CANDIDATE on the right. The audit removes version labels and independently requests the same judgment twice, reversing image order. A consistent preference for the same scene supports the original selection only if that scene matches the original choice. A consistent preference for the same screen side indicates possible position sensitivity, not definitive evidence of systematic bias. A tie or disagreement does not establish improvement. Same-model stochasticity, reduced image resolution, prompt differences and the tiny sample prevent broad conclusions.

Run with the existing llama.cpp server on port 8080:

    python scripts/audit_forest_refinement.py --run outputs/refinement/run-akn2edej

Four model calls for two completed comparisons. No Blender regeneration, no downloads, no overwrite of original artifacts. The audit records raw responses, hashes, specs and results in a fresh outputs/visual_audits directory. The existing refinement selection is unchanged. Local tests and runtime validation pending. Next architecture priority is reusable object-level scene tools rather than expanding planet-specific presets.

## Observed audit and revised acceptance policy

Contributor run run-19z5hrpu: 53 pytest tests passed. Iteration 1 forward tie, reverse previous, inconclusive; iteration 2 previous in both orders, consistent. Neither original candidate selection was supported. Neither pair had the same screen side selected twice. Results do not establish systematic label or side bias; prompt wording, stochasticity and image presentation remain confounds. Preserve prior runs and use run-gsd1xj1m/candidate as a conservative restart point rather than claiming a global best scene.

The refinement loop now uses neutral labels and both presentation orders before accepting a candidate. A candidate must win both; ties, disagreement or preference for the incumbent preserve the incumbent. Both raw responses and comparison images are retained. This is a conservative heuristic, not an independent artistic benchmark. Three model calls per completed iteration (one plan, two reviews). Local runtime testing pending. No additional planet features needed for the next general-purpose scene tool milestone.
