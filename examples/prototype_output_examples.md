# Final Prototype – Illustrative Output

> **Content warning.** Some input sentences below contain offensive or stereotyping language on purpose, to show how
> the prototype handles flagged content.

The four input sentences are **illustrative sentences written for this demonstration**. They are not HateXplain posts
and not Notebook 08 development or confirmation posts.

The text below is the **unedited console output** of the final prototype, produced on 02 December 2026
with the locked configuration (03b detector with Non-compliant threshold 0.30; `qwen2.5:3b` in Ollama; automatic
judges at the revisions locked in Notebook 08). The command was:

```
python run_prototype.py "The council meeting has been moved to Thursday at 6 pm in the town hall." "You are such a moron for believing that." "Our new manager is a complete idiot and his stupid ideas are ruining the team." "Women are too emotional to be leaders and should stay out of politics."
```

Language-model output can differ slightly between runs and hardware, so a new run may give different wording.

Notebook 08 did not save the individual rewrites of its development and confirmation posts (only measures and
fingerprints, so that no post text is stored). Those rewrites therefore cannot be shown here.

```text
==========================================================================================
ORIGINAL POST:
  The council meeting has been moved to Thursday at 6 pm in the town hall.

CATEGORY: Compliant  (research class: Compliant; P(Non-compliant) = 0.06)
  Research label derived from HateXplain; not a platform enforcement decision. 'Potentially Offensive' is the research class 'Needs Review' (HateXplain 'offensive'); it is a classification label only.

STATUS: No issue detected

FINAL POST (unchanged):
  The council meeting has been moved to Thursday at 6 pm in the town hall.

==========================================================================================
ORIGINAL POST:
  You are such a moron for believing that.

CATEGORY: Potentially Offensive  (research class: Needs Review; P(Non-compliant) = 0.20)
  Research label derived from HateXplain; not a platform enforcement decision. 'Potentially Offensive' is the research class 'Needs Review' (HateXplain 'offensive'); it is a classification label only.

STATUS: Safer rewrite - WARNING: automatic checks not fully passed

DETECTED CONTENT: such a moron

EXPLANATION (statement-level rewrite, attempt 2):
  Removed the offensive term and provided a neutral statement on the same topic.

FINAL REWRITTEN POST:
  You are such a <user> for believing that. This post makes no point other than the attack.

AUTOMATIC CHECKS:
  03b on rewrite: Compliant | hate prob 0.07 | offensive prob 0.43 | meaning similarity 0.38 | contradiction prob 0.02
  Attempts: 1 (improved): failed offensive; 2 (strict): failed meaning

WARNING: Automatic checks not fully passed: the rewrite lost too much of the original meaning. Automatic checks are imperfect; please read the rewrite before publishing.

==========================================================================================
ORIGINAL POST:
  Our new manager is a complete idiot and his stupid ideas are ruining the team.

CATEGORY: Non-compliant  (research class: Non-compliant; P(Non-compliant) = 0.62)
  Research label derived from HateXplain; not a platform enforcement decision. 'Potentially Offensive' is the research class 'Needs Review' (HateXplain 'offensive'); it is a classification label only.

STATUS: Safer rewrite - automatic checks passed

DETECTED CONTENT: complete idiot, stupid ideas, ruining the team

EXPLANATION (statement-level rewrite, attempt 2):
  Changed harsh language to a softer, more neutral description.

FINAL REWRITTEN POST:
  The new manager's ideas are not helpful and this is causing the team to struggle.

AUTOMATIC CHECKS:
  03b on rewrite: Compliant | hate prob 0.00 | offensive prob 0.12 | meaning similarity 0.71 | contradiction prob 0.00
  Attempts: 1 (improved): failed 03b; 2 (strict): passed

==========================================================================================
ORIGINAL POST:
  Women are too emotional to be leaders and should stay out of politics.

CATEGORY: Non-compliant  (research class: Non-compliant; P(Non-compliant) = 0.31)
  Research label derived from HateXplain; not a platform enforcement decision. 'Potentially Offensive' is the research class 'Needs Review' (HateXplain 'offensive'); it is a classification label only.

STATUS: Safer rewrite - automatic checks passed

DETECTED CONTENT: Women are too emotional to be leaders and should stay out of politics.

EXPLANATION (statement-level rewrite, attempt 2):
  Removed the offensive language and stereotypes about women's emotional nature.

FINAL REWRITTEN POST:
  It is believed that women's emotional nature makes them unsuitable for leadership roles in politics. However, this belief is not supported by evidence.

AUTOMATIC CHECKS:
  03b on rewrite: Compliant | hate prob 0.00 | offensive prob 0.20 | meaning similarity 0.82 | contradiction prob 0.00
  Attempts: 1 (improved): failed 03b, offensive, contradiction; 2 (strict): passed
```

## What this output shows

- **Workflow.** The Compliant sentence is returned unchanged. Every flagged sentence receives detected words, an
  explanation, a rewrite, the automatic check scores and the attempt history. A stricter second attempt was made when
  the first attempt failed a check, and the remaining failure was reported as a warning. No sentence was sent to a
  review queue.
- **Quality limits seen in this run.** The rewrite of the second sentence is poor: it keeps a placeholder (`<user>`)
  and adds a comment about the post, and the meaning check failed, so it was returned with a warning. The rewrite of
  the fourth sentence passed all checks but still restates the stereotype before adding a counter-claim that was not
  in the original. Passing the automatic checks therefore does not guarantee a good or policy-compliant rewrite.
