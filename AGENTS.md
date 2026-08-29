# Repository instructions for Codex

## Academic manuscript workflow

When drafting, translating, reviewing, or polishing manuscript text in this repository, use the
`academic-humanizer` skill in `.agents/skills/academic-humanizer/SKILL.md` as the final language-editing
pass.

Apply the workflow in this order:

1. Verify the scientific argument, technical meaning, and consistency with the repository's actual
   methods and results.
2. Audit the prose for formulaic AI-style phrasing, repetition, vague claims, unsupported significance,
   overlong sentences, and claim-evidence mismatch.
3. Rewrite only after the audit, using direct, precise, journal-appropriate academic language.
4. Report any claim that still lacks a citation, number, figure, table, or experimental basis.

Hard constraints:

- Never invent or alter results, datasets, baselines, experimental settings, citations, mathematical
  definitions, equations, symbols, method names, figure/table numbers, or technical conclusions.
- Preserve legitimate uncertainty and evidence-bound hedging.
- Do not weaken or strengthen novelty claims mechanically; calibrate them to the evidence in the
  repository and the cited literature.
- Do not remove citations merely because several appear together. Related-work coverage may require
  grouped citations.
- Do not shorten explanations that are necessary to make the problem, research gap, mechanism,
  algorithm, experiment, applicability, or limitation understandable.
- Use the skill for clarity, scholarly voice, and claim-evidence discipline, not to evade AI-use
  disclosure or conceal provenance.

For a completed revision, provide:

1. the revised text;
2. a concise change log;
3. unresolved evidence or citation issues;
4. confirmation that no number, equation, result, or citation was changed.
