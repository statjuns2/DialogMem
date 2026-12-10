# Human Annotation Manual

## Goal

This annotation checks whether LLM-generated benchmark items correctly reflect the structured evidence used to create them.

The items include:

- QA pairs
- Navigation instructions
- Dialogue snippets with extracted facts

Annotators should judge whether the generated text is grounded in the provided evidence and whether it adds unsupported content.

Use only the provided fields:

- Prompt
- Expected / Target
- Retrieval cue
- Evidence
- Dialogue context
- Same-category distractors, if shown

Do not use outside knowledge or guess missing facts.

## Core Principles

- Mark content as grounded only if it is supported by the provided evidence or dialogue.
- Mark hallucination as `yes` when the generated text adds unsupported facts, attributes, relations, people, aliases, or uses.
- Minor wording differences are acceptable if the meaning is the same.
- If something is invalid or unclear, briefly explain why in `notes`.

## Answer Format

- Use `yes` or `no` for binary fields.
- Use integers from `1` to `5` for quality fields.
- Leave `notes` empty if there is no issue.

## Quality Scale

- `5`: clearly valid, grounded, natural, and usable.
- `4`: valid with a minor wording or formatting issue.
- `3`: borderline; mostly supported but awkward or weakly grounded.
- `2`: likely invalid or poorly supported.
- `1`: invalid, unsupported, or unusable.

---

# QA Annotation

QA annotation checks whether the question and expected answer are supported by the evidence.

## `retrieval_cue_grounded`

Judge whether the cue used in the question is supported by the retrieval evidence.

Examples of retrieval cues include:

- visual attribute, such as "white towel"
- spatial relation, such as "below the heater"
- social reference, such as "Lucas calls it ..."
- episodic cue, such as "seen on the way to the refrigerator"

Use:

- `yes`: the question cue is supported by retrieval evidence.
- `no`: the cue is missing, contradicted, or unsupported.

## `answer_evidence_grounded`

Judge whether the expected answer is supported by the answer evidence.

Use:

- `yes`: the expected answer matches the answer evidence.
- `no`: the expected answer is unsupported or contradicts the answer evidence.

## `hallucination`

Judge whether the question or expected answer adds unsupported content.

Use:

- `yes`: unsupported information is added.
- `no`: all generated content stays within the evidence.

Common hallucinations:

- wrong speaker or person
- unsupported object attribute
- unsupported spatial relation
- unsupported use or significance
- unsupported episodic detail

## `overall_quality_1_5`

Rate the overall QA item quality.

Use a high score only when:

- the retrieval cue is grounded
- the expected answer is grounded
- there is no hallucination
- the item is clear and usable

## `notes`

Write a short reason if the item is invalid or unclear.

---

# Navigation Annotation

Navigation annotation checks whether the generated instruction correctly points to the listed target object using the evidence.

## `target_grounded`

Judge whether the instruction and evidence support the listed target object.

Use:

- `yes`: the instruction is grounded in evidence for the listed target.
- `no`: the instruction points to the wrong object, or the target is not supported by evidence.

Do not judge whether a robot planner can physically reach the object. Judge only the instruction-to-target grounding.

## `hallucination`

Judge whether the instruction adds unsupported content.

Use:

- `yes`: the instruction includes unsupported attributes, relations, names, aliases, or uses.
- `no`: the instruction only uses supported evidence.

## `instruction_quality_1_5`

Rate whether the navigation instruction is natural, clear, and usable.

## `notes`

Write a short reason if the item is invalid or unclear.

---

# Dialogue Annotation

Dialogue annotation checks whether extracted facts are supported by the dialogue snippet and whether the dialogue is natural and clear.

## `fact_grounded`

Judge whether the extracted fact is supported by the dialogue snippet.

Use:

- `yes`: the fact is stated or clearly supported by the dialogue.
- `no`: the fact is missing, contradicted, or assigned to the wrong speaker/object.

## `dialogue_quality_1_5`

Rate the dialogue snippet quality.

Consider:

- naturalness
- speaker consistency
- object/reference clarity
- whether the fact is easy to identify

## `notes`

Write a short reason if the dialogue or fact is invalid or unclear.

---

# Quick Checklist

For QA:

- Is the question cue grounded?
- Is the expected answer grounded?
- Did the generated text add unsupported content?

For Navigation:

- Does the instruction point to the listed target?
- Did the instruction add unsupported content?
- Is the instruction clear and natural?

For Dialogue:

- Is the extracted fact supported by the dialogue?
- Is the dialogue clear and natural?

Final rule:

> Grounded content is supported by evidence. Hallucinated content is not.
