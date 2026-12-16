# Why the conventions say what they say

One section per rule in [../SKILL.md](../SKILL.md), in the same order. Read the
one you need -- when a rule looks wrong for the code in front of you, when a case
the examples do not cover comes up, or when justifying a change in review.

## Models are classes

Weights, hyperparameters, and `forward` living together is what makes the thing
instantiable, saveable, and swappable. A `Sequential` assembled inline at the
call site has no name to save under and no signature to swap against.

## Training is a class or a function

The failure mode this prevents is two trainers in one package. If the library
already ships a loop -- HuggingFace `Trainer`, sklearn `.fit` -- adding Lightning
alongside it means two objects own the training state, two places configure
devices, and two answers to where a callback goes.

An explicit signature is the other half: training at module level or under
`if __name__ == "__main__"` cannot be called twice, cannot be called with
different arguments from a sweep, and cannot be imported by a test.

## Type hints, second level

The hint is documentation, not a proof. `dict[str, list[dict[str, tuple[int,
int]]]]` is technically more accurate and practically unreadable -- if it takes a
second read to parse, it has failed at its job. Collapsing the tail to `Any`
keeps the part a caller acts on (it's a dict keyed by string, holding lists) and
drops the part they would have to diagram.

Local variables are excluded because inference already covers them, and an
annotation there is a claim that can drift out of sync with the assignment on the
next line.

### `__init__` returns `None`

A constructor does not return the instance -- Python does that -- so the
annotation looks redundant. It instead makes the implicit return contract explicit and
completes the signature for annotation-completeness checks. Writing `-> None`
records the constructor's return type rather than leaving it unspecified.

It is also the easiest one to forget, because the return value is never written
down and never used. That is why it is stated as a rule rather than left to
taste.

### Never `from __future__ import annotations`

It makes every annotation a string, so the hint stops being a real object at
runtime. Things in this repo read annotations at runtime: dataclasses, Pydantic,
Hydra config instantiation, and `typing.get_type_hints`. Under lazy annotations
those resolve late, in the wrong namespace, or not at all -- and the failure
surfaces far from the import that caused it, which is what makes it expensive to
debug.

If a hint only parses with the future import, the package's `requires-python`
floor is too low. Raising the floor fixes the cause; the import hides it.

### Check the hints before you push

`ruff check --select ANN` is scoped to changed files rather than added to
`select` in `ruff.toml` because older files carry many of these findings.
Repo-wide enforcement would reject
every commit that touches an older file, and a lint that argues with existing
code gets switched off entirely. Scoped to what changed, the count only goes
down.

`ANN401` is ignored after the check because it flags `Any`, which the second-level rule
deliberately requires at the leaf. The two rules would otherwise contradict each
other.

## Imports are absolute

A relative import names a **position**, not a thing. `from ..views import VIEWS`
says the module sits one level up from wherever this file happens to be, so the
reader has to work out where they are before they know what was imported -- and
the answer changes if the file moves. Moving a module silently changes what its
relative imports resolve to; you get the wrong module, not an error.

The absolute form also greps: `barbotista.data.session` finds every use in the
repo, while `from .session` finds only the files that happen to be siblings. And
the line can be pasted straight into a REPL, a notebook, or a runner and just
work.

This assumes the package is importable by name, which `uv sync` already arranges
-- the same reason the runners import by name instead of patching `sys.path`.

### Every import is at module top

The inner form is nearly always a dependency someone wanted to keep optional so
the module would import without it. What that actually buys is a missing
dependency that surfaces at an arbitrary moment instead of at import: `import
lpips` inside a loss function raises forty minutes into a run, on the first
validation step, with no checkpoint written. At the top of the file it raises
before the GPU is touched. A heavy import "saved" by hiding it is paid for the
first time the function runs, which is usually inside the training loop rather
than at startup.

Keeping every import up there also makes the import block an honest dependency
list. Grepping `transformers` finds every file that needs it, `python -X
importtime` accounts for the real cost, and a reader knows what a module pulls in
without reading every function body.

`TYPE_CHECKING` blocks are a special case of the same thing. They only work when
the annotations they feed are strings, and quoted annotations are already ruled
out except for a genuine forward reference -- so a `TYPE_CHECKING` import is
either dead, or it is propping up a hint that should be a real object.

Known cost of this rule, accepted when it was adopted: `matplotlib`,
`transformers`, `torch`, `lpips`, and `wandb` become required dependencies, so
every import of the package pulls the ML stack, even for light uses.

## Import aliases are readable

`C.OUTPUT_DIR` at the call site tells the reader nothing about where `OUTPUT_DIR`
came from. An alias is read at every use and written once, so the cost of a vague
one compounds.

`np`, `pd`, `pa`, `plt` stay because they are idioms rather than abbreviations --
renaming them costs readability instead of adding it. `F` for
`torch.nn.functional` is the same case.

## Name functions for what they do

A function name is read far more often than it is written, and almost always
without the definition in view. A name that needs the docstring to be understood
is the docstring's job leaking upward.

### The underscore is for class internals

The module boundary already says what is meant for outside use. Prefixing half a
module's functions with `_` puts a marker on every internal call site that
carries no information there -- inside the module, everything is internal, so the
prefix distinguishes nothing.

Double underscore is name mangling. It is not "more private"; it rewrites the
attribute name, which is only ever what you want to stop a subclass colliding
with an attribute.

## Every parameter is explained in a Google-style docstring

The signature already carries the type, so repeating it is wasted space. What a
caller cannot get from the signature is meaning, units, shape, normalisation, and
which values are invalid -- and without those they have to read the body, which
is the thing the docstring exists to prevent.

The length limit matters as much as the block itself. An `Args:` block that turns
into prose is skimmed rather than read, and then it stops being load-bearing. A
shape plus the one non-obvious thing is what the rest of the repo does.

## Comments outlive the experiment that prompted them

The capture-specific comment is written at the one moment it is obviously worth
writing: the bug has just been found, the evidence is fresh, and recording it
where the fix lives feels like the responsible thing. That is why the rule has to
be explicit -- nobody adds these carelessly.

What it costs shows up later. The delivery gets superseded, the task id stops
resolving, the numbers were measured on a version nobody runs, and none of it is
ever re-checked, because a comment has no test and no expiry. It degrades into
something a reader must first decide whether to believe, and that decision is
harder than reading the code. Meanwhile the measured figures read as a
specification -- the next person treats `17.6%` as a threshold the code depends
on rather than as one session's reading.

The mechanism does not rot the same way. "Rotation and translation move together
in a real capture" is true of the next delivery and the one after it, and it is
also the thing a reader actually needs: not that a capture once failed, but what
this line is defending against.

None of that argues for deleting the evidence, which is why the rule says where
it goes instead. A PR description and a commit message are dated and attached to
the change that motivated them, so a reader knows what to make of them; `docs/`
is for the write-up that outgrows both. Code is the one place with no such
framing, which is why the specifics do not belong there.

The exemptions all point the same way. A threshold's trade-off, a test's
docstring, a session id in a fixture -- each is doing work for the reader in
front of the code, rather than reporting something that happened once.

## No nested functions

The nested form reads as if it saves something, and it does not. What it costs is
real: it is rebuilt on every call, it cannot be imported or tested on its own, it
never appears in a profile by name, and the closure hides half its inputs -- a
signature reading `(projected, heads)` while the body also depends on `batch`,
`length`, and `self`. Pulling it out forces those into the signature, which is
where a reader looks for them.

`functools.partial` covers the case that seems to require a closure: a callback
with a fixed signature. It binds the extra inputs explicitly instead of capturing
them invisibly.

## Unpack convoluted one-liners

The dense version is not meaningfully faster. A comprehension saves the
interpreter a little loop bookkeeping and nothing else, which is noise next to
anything these functions actually do -- decoding a frame, reading a file, a
matmul. It is not a trade of readability for speed; it is readability given up
for almost nothing.

What the loop buys is real: named intermediates that say what they hold, a line a
breakpoint can stop on, a diff that shows which branch changed, and a traceback
that points at one operation instead of a five-line expression.

## Bash only when Python would be all plumbing

The plumbing ratio is where bash stops being cheap. Bash has no types or
exceptions, and an unquoted path with a space becomes two arguments.

Python gives all of that back, and the config parsing these scripts need is
already a Python object here rather than something to `grep` out of a file. When
there is no logic at all, none of that applies and the bash version is simply the
same commands with less ceremony.

The tie-break exists because the ratio is a judgment call and the judgment is
cheap to get wrong in the direction of bash: a script that starts as three
commands grows an `if`, and nobody rewrites it.

## Every package has a README

A stale README is worse than none because it is believed. That is why the rule is
about updating it on change, not just creating it.

The three sections answer the three questions someone arrives with: can I run
this, what do I type, and what does it do. Mermaid is the default chart format
because it renders on GitHub and diffs as text, so it can be reviewed like the
rest of the change.

### Keep it short

The README is an entry point, not the documentation. Prefer moving detail out to
`docs/<topic>.md` over letting the page grow -- a long Setup or Runners section
is usually reporting friction in the package rather than a need for more prose.
