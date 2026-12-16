---
name: project-conventions
description: >
  House rules for ML code, scripts, and package docs in this repo -- models as
  classes, training in a class or function, second-level type hints, absolute
  imports at module top (heavy ones lazy, never inner), a blank line around every
  if/for/while/try block, a Google-style Args block for every parameter, comments
  that explain the mechanism rather than the delivery or run that prompted them,
  no nested functions, loops instead of dense one-liners, Python orchestrators
  instead of bash, and a README per package. Use when writing or reviewing a
  model, a training loop, or an inference/eval entrypoint; when changing a
  function signature, a docstring, a comment, or an import; when a comment names
  a game, session, task id or experiment; when choosing between a shell script
  and a Python script; before pushing a branch; and when creating a package or
  writing its README.
---

# Project conventions

The rules and their examples are below. They are the code standard of this repo:
every code change is checked against them (the short checklist is in
`CLAUDE.md`, section "Code standard").

## Models are classes

Every model is a class -- an `nn.Module` subclass, never a bag of functions or a
`Sequential` assembled inline at the call site. Weights, hyperparameters, and
`forward` live together. Layer-building helpers are fine; the model itself is the
class.

## Training is a class or a function

Training never lives loose in a script body or under `if __name__ == "__main__"`.
It goes in a training class or a training function with an explicit signature.

Prefer **PyTorch Lightning** (`LightningModule` + `Trainer`) unless the library
in use ships its own trainer -- HuggingFace `Trainer`, sklearn `.fit`, a
framework's built-in loop. Use the trainer that is already there before
introducing Lightning alongside it. Hand-rolled loops only when neither exists,
and then still inside a function or class, not at module level.

## Type hints, second level

Annotate to two levels of nesting and stop:

```python
dict[str, list[Any]]  # yes -- two levels, Any at the leaf
dict[str, list[Tensor]]  # yes, when the leaf type matters
dict[str, list[dict[str, tuple[int, int]]]]  # no -- collapse the tail to Any
```

Go deeper only when the extra level is what makes a convoluted object readable.
Public function signatures and return types get hints. Local variables don't,
unless inference is genuinely ambiguous.

### `__init__` returns `None`

Every `__init__` is annotated `-> None`, without exception:

```python
def __init__(self, config: CodecConfig) -> None: ...  # yes
def __init__(self, config: CodecConfig): ...  # no
```

### Never `from __future__ import annotations`

Do not add it, and delete it where you find it. Set `requires-python` high enough
that the syntax you want works natively -- `X | None` and builtin generics need
3.10. If a hint only parses with the future import, raise the package's floor
instead.

A genuine forward reference is fine as a quoted string on that one annotation:

```python
def open(cls, path) -> "Session": ...  # yes -- one string, where it is needed
```

### Check the hints before you push

Before pushing a branch, run ruff's annotation rules over the files you touched:

```bash
ruff check --select ANN src/barbotista/envs/make.py
```

That catches a parameter with no hint (`ANN001`), a function with no return type
(`ANN201`, `ANN202`), and the `__init__` missing its `-> None` (`ANN204`). Fix
what it reports on your own files. `ANN` is deliberately not in `select` in
`ruff.toml`, so pre-commit does not run it -- scope it to what you changed. If
`ANN401` fires, ignore it: `Any` at the leaf is what the second-level rule asks
for.

The check only proves the annotations exist. Read them too: two levels and no
deeper, and a hint that says something the parameter name does not.

## Imports are absolute

Import by full package path. No relative imports, at any depth:

```python
from barbotista.envs.make import make_env  # yes
from barbotista.eval import evaluate  # yes

from ..envs.make import make_env  # no
from .eval import evaluate  # no
```

If an absolute import fails, the environment is wrong -- `uv sync` is what makes
the package importable by name. Fix that rather than reaching for a relative
import to route around it.

### Every import is at module top; heavy ones are lazy, never inner

Never inside a function, a method, or a class body:

```python
import lpips  # yes
from transformers import AutoModel  # yes


def perceptual_loss(self, pred, target):
    import lpips  # no -- inner import
```

When an import is slow or pulls a large stack the module does not always need
(torch, lerobot, mujoco rendering, wandb), make it **lazy at module top** with the
project helper, instead of hiding it inside a function:

```python
from adamu_pnp.lazy import lazy_import

wandb = lazy_import("wandb")  # yes -- declared at the top, loaded on first use


def log_run(metrics: dict[str, float]) -> None:
    wandb.log(metrics)  # the real import happens here, once
```

The helper wraps the stdlib `importlib.util.LazyLoader` (Python 3.12 has no
`lazy import` statement). Two limits follow from it:

- It loads a **module**, not a name: `wandb = lazy_import("wandb")`, then
  `wandb.log`. `from x import y` cannot be lazy.
- On 3.12 annotations are evaluated when the `def` runs, so a type hint that names
  a lazy module (`def f(x: torch.Tensor)`) triggers the import at once. A module
  used in type hints is imported normally.

**If a top-level import fails, the dependency is not optional** -- move it into
`dependencies` in the package's `pyproject.toml`.

`if TYPE_CHECKING:` blocks go too; they only work with quoted annotations, which
are ruled out above except for a genuine forward reference.

Find inner imports with `ruff check --preview --select PLC0415 <paths>`.

## Import aliases are readable

**No single-letter alias.** The one exception is PyTorch's functional library:

```python
import torch.nn.functional as F  # the only single letter allowed
```

Everything else gets an alias that says what it is. A short abbreviation is fine;
a lone capital is not:

```python
from barbotista.envs import make as env_make  # yes
from barbotista.envs import make as M  # no
```

The established two-letter community aliases stay as they are -- `np`, `pd`,
`pa`, `plt`.

## Name functions for what they do

A function name should say what the thing does or returns, in words that make the
call site legible on its own:

```python
rank_games(task, corpus)              # yes -- the call site explains itself
roll_up_game(task, game, scores)      # yes
evidence_is_missing(facts, obj)       # yes

def _cell(value, seen, blocking)      # no -- a cell of what, doing what?
def _needs(facts, obj)                # no -- needs what, and what comes back?
def proc(x)                           # no
```

Abbreviations that are not universal in the domain get spelled out.

### The underscore marks internals

A leading underscore marks something that is not part of the public surface.
Inside a class it marks an internal method; at module level it marks a helper
that is internal to the module:

```python
class Session:
    def read_depth(self, frames): ...  # the surface
    def _open_reader(self, name): ...  # internal to the class


def roll_up_game(task, game, scores): ...  # yes -- public module-level function
def _roll_up(task, game, scores): ...  # yes -- internal module-level helper
```

Double underscore is name mangling, not "more private". Reach for it only to stop
a subclass colliding with an attribute; never as emphasis.

## Every parameter is explained in a Google-style docstring

Arguments get an `Args:` block, Google style. `Returns:` when the caller has to
interpret what comes back, `Raises:` when it raises deliberately:

```python
def sample_window(session: Session, length: int, stride: int) -> Window:
    """Pick a training window that does not straddle a capture gap.

    Args:
        session: The capture to sample from. Must already be indexed.
        length: Timesteps in the window, at the post-stride rate.
        stride: Frame step on the 30 Hz grid -- 2 gives the 15 Hz latent rate.

    Returns:
        The chosen window, whose `start` is a lead-in row so pose deltas have
        both endpoints.

    Raises:
        ValueError: If the session is shorter than `length * stride`.
    """
```

**Say what the type hint cannot** -- meaning, units, shape, and the constraint a
caller would otherwise read the body to find. Tensors get their shape, plus
normalisation and dtype where those are not obvious; anything with a unit states
it; a parameter whose invalid values matter says what they are:

```python
    Args:
        latents: (B, T, N, d_latent) from the frozen codec, fp16 in the cache.   # yes
        stride: Frame step on the 30 Hz grid -- 2 gives the 15 Hz latent rate.   # yes
        valid: Which rows carry a real camera sample; held poses are False.      # yes

        latents: A tensor of latents.        # no -- the name already said that
        stride: An integer.                  # no -- the hint already said that
        config: The config.                  # no
```

**This does not license a longer docstring than the function deserves.** The
summary stays one line, and the terse form the rest of this repo uses -- a shape,
then the one non-obvious thing -- is still the goal. `Args:` adds per-parameter
facts; it does not turn into prose.

One exemption, and only this one: a function with **no** parameters needs no
`Args:` block. Everything else documents its arguments, `forward` included --
the shape line stays the summary, with the per-argument facts under it:

```python
def forward(self, images: Tensor) -> Tensor:
    """(B, T, C, H, W) -> (B, T, n_tokens, d_model).

    Args:
        images: RGB in [-1, 1], H and W both divisible by `patch`.

    Returns:
        One token per `patch` x `patch` region, plus this stem's type embedding.
    """
```

`*args` and `**kwargs` are documented under the names they carry, and what they
forward to.

## Comments outlive the experiment that prompted them

A comment or docstring explains the **mechanism** -- what the code does, and why
it is the way it is. It does not narrate the delivery, game, session, task id or
training run that prompted it:

```python
# no -- one capture, one run's numbers, and a debugging war story
# Hogwarts Legacy task-1058 decodes cleanly and disagrees by a quarter of the
# scene range once the camera has travelled a metre. I spent a week hunting a
# boom offset before I found it was the pose.
MAX_ROT_DEG = 2.0
```

```python
# yes -- says what the constant is for, and is still true for the next delivery
# Rotation ceiling, in degrees, for every pair used. Rotation and translation
# move together in a real capture, so it has to be held down rather than
# averaged over -- otherwise a response to one is attributed to the other.
MAX_ROT_DEG = 2.0
```

The evidence still belongs somewhere. Put it where it is dated and can be
superseded -- the PR description, the commit message, or `docs/<topic>.md` -- and
leave the code saying the general thing.

**Length is the tell.** A comment that needs a paragraph to justify a line is
usually carrying an experiment write-up. Cut it to the sentence that survives the
next delivery; if what is left is nothing, the comment was the write-up.

Three things this rule is not about:

- **A number that is load-bearing.** A threshold whose value came from a
  measurement keeps the one line saying what it trades off. What goes is the run
  it came from -- `# 0.02 m: below this the pose is noise, not motion`, not
  `# 0.02 m, from the v0.3.0 sweep on task-1058`.
- **A test named for the failure it pins.** `test_a_fixed_offset_is_not_this_failure`
  earns its docstring explaining what the probe must not claim; that is the
  mechanism, not the capture.
- **Fixtures and constants that name real things.** A session id in a test
  fixture, a game in a config, a real ticket in a `# TODO` are data, not
  narration.

## No nested functions

A `def` goes at module level, or it is a method. It does not go inside another
function:

```python
def _heads_first(x, heads, head_dim):  # yes -- module level, arguments explicit
    batch, length, _ = x.shape
    return x.view(batch, length, heads, head_dim).transpose(1, 2)


def _project_qkv(self, x):
    def heads_first(projected, heads):  # no -- nested, and closes over batch/length
        return projected.view(batch, length, heads, self.head_dim).transpose(1, 2)
```

Lift it to module level when it needs nothing from `self`, prefixing with `_` if
it is internal to the module. Make it a method when it does. When a caller demands
a fixed signature -- a callback, a `key=` argument -- bind the extra inputs with
`functools.partial` instead of closing over them:

```python
mask = create_block_mask(partial(_same_or_earlier_timestep, tokens_per_step), ...)
```

A named `lambda` is a nested function with the `def` filed off; the same rule
applies. An inline `lambda` passed straight to `sorted` or `map` is fine.

## Unpack convoluted one-liners

Count the branches in an expression -- every `for`, every `if`, every conditional
expression. **More than two and it becomes a loop.**

```python
# no -- two fors, a filter and a conditional, all in one expression
per_requirement[key] = (
    (
        sum(
            weight * score.measurements[key].score
            for weight, score in zip(weights, scores)
            if score.measurements[key].measured
        )
        / seen
    )
    if seen
    else 0.0
)
```

```python
# yes -- the loop names the pieces, and a debugger can stop on any of them
measured_weight = 0.0
earned = 0.0
for weight, score in zip(weights, scores):
    measurement = score.measurements[key]
    if not measurement.measured:
        continue
    measured_weight += weight
    earned += weight * measurement.score
per_requirement[key] = earned / measured_weight if measured_weight else 0.0
```

A single `for` with one `if`, or a plain ternary, stays a one-liner -- this rule
is about the pile-up, not about comprehensions.

## A blank line around every control block

An `if`, `for`, `while` or `try` statement gets one blank line before it
and one after it, so each block reads as its own paragraph. `elif`, `else`,
`except` and `finally` belong to the same statement: no blank line before them.

```python
# yes
episodes = load_episodes(root)

for episode in episodes:
    check_episode(episode)

if not episodes:
    raise ValueError("empty dataset")

try:
    write_index(root, episodes)
except OSError:
    log_failure(root)

return episodes
```

```python
# no -- blocks glued to the statements around them
episodes = load_episodes(root)
for episode in episodes:
    check_episode(episode)
if not episodes:
    raise ValueError("empty dataset")
return episodes
```

Two exemptions, because the formatter removes these blank lines: a block that
is the **first** statement of its parent body gets no blank line before it, and
one that is the **last** statement gets no blank line after it.

Check and fix with `python3 tools/check_block_spacing.py [--fix] <paths>`, then
run `ruff format`.

## Bash only when Python would be all plumbing

A multi-step task gets a Python orchestrator by default. Bash is the exception,
and it earns its place on one test: **would the Python version be mostly
`subprocess.run` plumbing?** If over half the file is quoting arguments and
shelling out, with no logic between the calls, write the bash script.

```bash
# yes -- three commands in order, nothing to decide
set -euo pipefail
uv sync
torchrun --nproc_per_node=4 -m barbotista.train experiment=a100x4_mira
```

```python
# no -- the same script with ceremony bolted on
subprocess.run(["uv", "sync"], check=True)
subprocess.run(
    ["torchrun", "--nproc_per_node=4", "-m", "barbotista.train", "experiment=a100x4_mira"],
    check=True,
)
```

The ratio flips the moment the script has to decide anything -- branch on whether
a checkpoint exists, read a value out of a YAML config, retry a `gcloud` call,
loop over sessions, parse arguments, or do something different per game. Then it
is a Python file that shells out, and the shell commands are `subprocess.run`
calls inside it.

The test is a judgment call, so use the tie-break: **if you are arguing about
which side a script falls on, it has enough logic to be Python.**

Two things this rule is not about. The `## Runners` block in a README is
copy-pasteable shell by definition -- it is a command, not a script. So are CI
`run:` steps, which the workflow file owns.

## Every package has a README

Every package gets a `README.md`, updated whenever the package changes in a way
that invalidates it -- new runner, changed setup step, changed method. A stale
README is worse than none.

Three required sections:

**`## Setup`** -- how to prepare the environment. `uv` by default:
```bash
uv sync
```
Name any non-obvious system prerequisites (CUDA version, ffmpeg, a dataset that
must be fetched). Skip whatever `uv sync` already handles.

**`## Runners`** -- the exact commands to train, infer, and evaluate.
Copy-pasteable, one line each, with the flags that matter. Not a description of
the commands -- the commands.

**`## What is it`** -- the method in plain language, plus a visual chart of the
model. Mermaid `flowchart` is the default (renders on GitHub, diffs as text):

```mermaid
flowchart LR
  x[input] --> enc[encoder] --> z[latent] --> dec[decoder] --> y[output]
```

Plain means a reader who doesn't know this method understands what it does and
why. No paper-abstract voice.

### Keep it short

The README is an entry point, not the documentation. When a section outgrows the
page, move it to `docs/<topic>.md` and leave a one-line pointer:

```markdown
Ablations and hyperparameter sweeps: [docs/experiments.md](docs/experiments.md)
```

Setup and Runners should stay short by nature -- if either is long, the friction
is in the package, not the doc.
